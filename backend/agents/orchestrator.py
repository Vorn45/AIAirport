"""Main Orchestrator: coordinates Leader planning, parallel conflict-free Staff work, and verification gates."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
import threading
from typing import Callable
import uuid

from backend.agents.leader import LeaderAgent
from backend.agents.recovery import RecoveryCoordinator
from backend.agents.staff import StaffAgent
from backend.control.conflict_guard import (
    BoundaryViolationError,
    ConflictGuard,
    LockConflictError,
)
from backend.control.git_worktree import GitWorktreeManager
from backend.control.memory import ProjectMemory, file_sha
from backend.control.store import StateStore
from backend.control.usage import BudgetExceeded, UsageTracker
from backend.control.verifier import Verifier
from backend.control.workspace import WorkspaceManager
from backend.models import (
    DONE_TASK_STATUSES,
    AgentTask,
    AttachmentRef,
    EventLog,
    GoalRun,
    GoalStatus,
    ReviewDecision,
    TaskStatus,
    TeamConfig,
    utc_now,
)


EventCallback = Callable[[GoalRun, EventLog], None]


class RunCancelled(Exception):
    """Raised inside a Staff task when the human cancelled the run."""


def _format_decision_feedback(decision: ReviewDecision) -> str:
    """Combine Leader's review comment and concrete next_steps into clear Staff instructions."""
    parts = [decision.feedback.strip()] if decision.feedback.strip() else []
    if decision.next_steps:
        numbered = "\n".join(f"{idx}. {step}" for idx, step in enumerate(decision.next_steps, start=1))
        parts.append(f"What you MUST do next:\n{numbered}")
    return "\n\n".join(parts) or "Leader requested revisions."


class Orchestrator:
    """Runs a GoalRun from planning through Staff execution, verification, and Leader approval."""

    def __init__(
        self,
        team: TeamConfig,
        store: StateStore,
        guard: ConflictGuard | None = None,
        max_parallel_staff: int = 3,
    ) -> None:
        self.team = team
        self.store = store
        self.guard = guard or ConflictGuard(store.load_locks())
        self.max_parallel_staff = max(1, max_parallel_staff)
        self._state_lock = threading.RLock()
        self._git_merge_lock = threading.RLock()
        self.cancel_event = threading.Event()
        self.budget_hit = False
        self.usage = UsageTracker(team.max_run_tokens)
        self.memory = ProjectMemory()
        self.catalog_fn = None  # model catalog used when the Leader picks a model for a new Staff role
        self._leaders_by_run: dict[str, LeaderAgent] = {}
        self._files_by_ws: dict[str, list[str]] = {}

    def _new_leader(self, run: GoalRun | None = None) -> LeaderAgent:
        if run is not None and run.id in self._leaders_by_run:
            return self._leaders_by_run[run.id]
        leader = LeaderAgent(self.team)
        leader.bind(self.usage, self.memory)
        if run is not None:
            leader.workspace_dir = run.workspace_dir
            self._leaders_by_run[run.id] = leader
        return leader

    def _get_workspace_files(self, workspace: WorkspaceManager) -> list[str]:
        key = str(workspace.root)
        if key not in self._files_by_ws:
            self._files_by_ws[key] = workspace.list_files(limit=300)
        return self._files_by_ws[key]

    def cancel(self) -> None:
        """Ask the run to stop at the next safe checkpoint (in-flight model calls finish first)."""
        self.cancel_event.set()

    def _check_cancelled(self) -> None:
        if self.cancel_event.is_set():
            raise RunCancelled()

    def _emit(
        self,
        run: GoalRun,
        actor: str,
        event_type: str,
        message: str,
        level: str = "info",
        task_id: str | None = None,
        callback: EventCallback | None = None,
    ) -> None:
        evt = EventLog(
            level=level,
            actor=actor,
            event_type=event_type,
            message=message,
            task_id=task_id,
        )
        with self._state_lock:
            run.events.append(evt)
            run.usage = self.usage.snapshot()
            self.store.save_locks(self.guard.active_locks)
            self.store.save_run(run)
        if callback:
            callback(run, evt)

    def _remember_lessons(self, run: GoalRun, audit_note: str) -> None:
        """Store short, zero-token lessons so future runs on this project start smarter."""
        lessons: list[str] = []
        for task in run.tasks:
            rejected = [d for d in task.review_history if not d.approved and d.feedback]
            if rejected:
                lessons.append(f"{task.assigned_role_id} needed revision on '{task.title}': {rejected[0].feedback}")
            if task.verify_command and task.verification and task.verification.passed:
                lessons.append(f"verify command that works here: {task.verify_command}")
        if audit_note:
            lessons.append(f"past goal '{run.goal[:60]}': {audit_note}")
        try:
            self.memory.add_lessons(run.workspace_dir, lessons[:4])
        except OSError:  # memory is best-effort
            pass

    def _reuse_prior_approval(
        self, run: GoalRun, task: AgentTask, task_ws: WorkspaceManager
    ) -> ReviewDecision | None:
        """Approve without a model call when every changed file is identical to already-approved output."""
        if (
            not self.team.reuse_reviewed_work
            or not task.files_changed
            or not (task.verification and task.verification.passed)
        ):
            return None
        for change in task.files_changed:
            sha = file_sha(task_ws.root / change.path)
            if not self.memory.is_already_approved(run.workspace_dir, run.goal, change.path, sha):
                return None
        return ReviewDecision(
            approved=True,
            feedback="Identical to output already reviewed and approved for this same goal; check passed.",
        )

    def _record_approved(self, run: GoalRun, task: AgentTask, workspace: WorkspaceManager) -> None:
        """Remember approved files (and their hashes) in the workspace's MEMORY.md."""
        if not self.team.reuse_reviewed_work:
            return
        try:
            self.memory.record_approved(
                workspace.root,
                run.id,
                run.goal,
                [c.path for c in task.files_changed],
                date=utc_now().strftime("%Y-%m-%d"),
            )
        except Exception:  # memory is best-effort
            pass

    def create_run(
        self,
        goal: str,
        workspace_dir: str | Path,
        attachments: list[AttachmentRef] | None = None,
        auto_approve: bool = True,
        deep_mode: bool = True,
    ) -> GoalRun:
        """Create and persist a new GoalRun."""
        run_id = f"run-{uuid.uuid4().hex[:8]}"
        resolved_ws = str(Path(workspace_dir).resolve())
        run = GoalRun(
            id=run_id,
            goal=goal,
            workspace_dir=resolved_ws,
            team_name=self.team.team_name,
            status=GoalStatus.CREATED,
            auto_approve=auto_approve,
            deep_mode=deep_mode,
            attachments=list(attachments or []),
        )
        return self.store.save_run(run)

    def _recent_workspace_goals(self, run: GoalRun, limit: int = 4) -> list[dict[str, str]]:
        """Collect recent goal summaries from the same workspace so follow-up prompts keep context."""
        target = str(Path(run.workspace_dir).resolve())
        items: list[dict[str, str]] = []
        try:
            all_runs = self.store.list_runs()
        except Exception:
            return items
        for prev in all_runs:
            if prev.id == run.id or str(Path(prev.workspace_dir).resolve()) != target:
                continue
            summary = (prev.final_summary or prev.plan_summary or prev.goal_understanding or "").strip()
            items.append(
                {
                    "goal": prev.goal[:200],
                    "status": prev.status.value,
                    "outcome": summary[:200],
                }
            )
            if len(items) >= limit:
                break
        return items

    def understand_or_clarify(
        self,
        run: GoalRun,
        clarify_if_unclear: bool = False,
        callback: EventCallback | None = None,
    ) -> bool:
        """Analyze the Project Object and clarify unclear goals with the human. Returns True if ready to proceed."""
        workspace = WorkspaceManager(run.workspace_dir, self.guard)
        leader = self._new_leader(run)
        self._emit(
            run,
            actor=self.team.leader.id,
            event_type="project_analyzed",
            message=f"Reading Project Object in {workspace.root}...",
            callback=callback,
        )
        if not clarify_if_unclear:
            # Skip separate LLM round-trip in fast/auto mode; plan_goal fills purpose & goal_understanding in one call.
            proj = leader._get_project_object(workspace)
            with self._state_lock:
                run.project_summary = {
                    "purpose": "",
                    "stack": proj.get("stack", []),
                    "file_count": proj.get("file_count", 0),
                    "manifests": list(proj.get("manifests", {}).keys()),
                    "symbols": proj.get("symbols", {}),
                }
                self.store.save_run(run)
            return True

        info = leader.understand_goal(
            run.goal,
            workspace,
            attachments=run.attachments,
            recent_goals=self._recent_workspace_goals(run),
        )
        proj = info["project_object"]
        with self._state_lock:
            run.project_summary = {
                "purpose": info["project_purpose"],
                "stack": proj.get("stack", []),
                "file_count": proj.get("file_count", 0),
                "manifests": list(proj.get("manifests", {}).keys()),
                "symbols": proj.get("symbols", {}),
            }
            run.goal_understanding = info["goal_understanding"]
            self.store.save_run(run)

        self._emit(
            run,
            actor=self.team.leader.id,
            event_type="goal_understood",
            message=f"Understood: {run.goal_understanding}",
            callback=callback,
        )

        if not info["is_clear"] and info["questions"]:
            with self._state_lock:
                run.status = GoalStatus.NEEDS_CLARIFICATION
                run.clarification_questions = info["questions"]
                self.store.save_run(run)
            self._emit(
                run,
                actor=self.team.leader.id,
                event_type="clarification_needed",
                message=f"Leader needs human clarification ({len(info['questions'])} question(s)).",
                level="warn",
                callback=callback,
            )
            return False
        return True

    def plan_only(
        self,
        run: GoalRun,
        verify_command: str = "",
        clarify_if_unclear: bool = False,
        callback: EventCallback | None = None,
    ) -> GoalRun:
        """Have the Leader decompose the goal into conflict-free Staff tasks without executing them."""
        if not run.project_summary and not self.understand_or_clarify(
            run, clarify_if_unclear=clarify_if_unclear, callback=callback
        ):
            return run

        workspace = WorkspaceManager(run.workspace_dir, self.guard)
        leader = self._new_leader(run)

        run.status = GoalStatus.PLANNING
        self._emit(
            run,
            actor=self.team.leader.id,
            event_type="planning_started",
            message=f"Leader ({self.team.leader.provider.value}/{self.team.leader.model}) planning goal...",
            callback=callback,
        )

        already_clarified = any(
            e.event_type in {"clarification_needed", "human_clarified"} for e in run.events
        )
        default_cmd = verify_command or self.team.default_verify_command
        plan_summary, tasks = leader.plan_goal(
            goal_id=run.id,
            goal=run.goal,
            workspace_files=self._get_workspace_files(workspace),
            default_verify_command=default_cmd,
            workspace=workspace,
            attachments=run.attachments,
            deep_mode=run.deep_mode,
            recent_goals=self._recent_workspace_goals(run),
            clarify_if_unclear=clarify_if_unclear,
            force_plan=already_clarified,
        )
        if leader.last_project_purpose and isinstance(run.project_summary, dict) and not run.project_summary.get("purpose"):
            run.project_summary["purpose"] = leader.last_project_purpose
        if leader.last_goal_understanding and not run.goal_understanding:
            run.goal_understanding = leader.last_goal_understanding
            self._emit(
                run,
                actor=self.team.leader.id,
                event_type="goal_understood",
                message=f"Understood: {run.goal_understanding}",
                callback=callback,
            )
        if leader.last_added_roles:
            self.store.save_team_config(self.team)
            for added_role in leader.last_added_roles:
                self._emit(
                    run,
                    actor=self.team.leader.id,
                    event_type="role_added",
                    message=(
                        f"Leader added new Staff role '{added_role.name}' ({added_role.id}) "
                        f"owning {added_role.allowed_paths} to help solve this project goal."
                    ),
                    level="info",
                    callback=callback,
                )
        with self._state_lock:
            run.plan_summary = plan_summary
            run.tasks = tasks
            self.store.save_run(run)

        if not tasks and leader.last_questions and not already_clarified:
            with self._state_lock:
                run.status = GoalStatus.NEEDS_CLARIFICATION
                run.clarification_questions = leader.last_questions
                self.store.save_run(run)
            self._emit(
                run,
                actor=self.team.leader.id,
                event_type="clarification_needed",
                message=f"Leader needs human clarification ({len(leader.last_questions)} question(s)).",
                level="warn",
                callback=callback,
            )
            return run

        if not tasks and leader.last_answer:
            # A question/report goal: the Leader already answered it, so no Staff work (saves tokens and time).
            with self._state_lock:
                run.final_summary = leader.last_answer
                run.status = GoalStatus.COMPLETED
            self._emit(
                run,
                actor=self.team.leader.id,
                event_type="goal_answered",
                message="Goal was a question: the Leader answered directly, no Staff tasks needed.",
                level="success",
                callback=callback,
            )
            return run

        self._emit(
            run,
            actor=self.team.leader.id,
            event_type="plan_created",
            message=f"{plan_summary} ({len(tasks)} tasks assigned with non-overlapping locks)",
            level="success",
            callback=callback,
        )
        return run

    def _recover_task(
        self,
        run: GoalRun,
        task: AgentTask,
        leader: LeaderAgent,
        callback: EventCallback | None = None,
    ) -> bool:
        """Staff keeps failing: hold a meeting, split into checkpoints, create Staff if needed.

        Returns True when the task was replaced by checkpoints, False when recovery gave up.
        """
        self._emit(
            run,
            actor=self.team.leader.id,
            event_type="recovery_started",
            message=(
                f"'{task.title}' was rejected {len(task.review_history)} time(s). "
                + ("Leader is calling a Staff meeting, then will split it into checkpoints."
                   if self.team.recovery_meeting else "Leader is splitting it into checkpoints.")
            ),
            level="warn",
            task_id=task.id,
            callback=callback,
        )
        coordinator = RecoveryCoordinator(self.team, leader, self.usage, self.catalog_fn)
        with self._state_lock:
            others = [t for t in run.tasks if t.id != task.id]
        outcome = coordinator.plan_recovery(run.goal, task, others, self.team.recovery_meeting)

        if outcome.meeting:
            gist = "; ".join(f"{m['role']}: {m['offer'] or m['root_cause']}"[:140] for m in outcome.meeting if m["can_help"] or m["offer"])
            self._emit(
                run,
                actor=self.team.leader.id,
                event_type="staff_meeting",
                message=f"Staff meeting ({len(outcome.meeting)} attended). {gist}"[:900],
                task_id=task.id,
                callback=callback,
            )
        if outcome.gave_up:
            task.error = f"Stalled: {outcome.reason} Fix the cause, then click Retry Failed Tasks."
            self._emit(
                run,
                actor=self.team.leader.id,
                event_type="recovery_gave_up",
                message=f"Leader could not recover '{task.title}': {outcome.reason}",
                level="error",
                task_id=task.id,
                callback=callback,
            )
            return False

        with self._state_lock:
            if outcome.new_roles:
                self.team.staff.extend(outcome.new_roles)
                self.store.save_team_config(self.team)  # kept for later runs: never auto-deleted
            existing_ids = {t.id for t in run.tasks}
            fresh = [cp for cp in outcome.checkpoints if cp.id not in existing_ids]
            if not fresh:
                task.error = "Recovery produced no new checkpoints."
                return False
            leaf_ids = [cp.id for cp in fresh]
            for other in run.tasks:
                if task.id in other.depends_on:
                    other.depends_on = [d for d in other.depends_on if d != task.id] + leaf_ids
            run.tasks.extend(fresh)
            task.status = TaskStatus.REPLACED
            task.error = ""
            self.store.save_run(run)

        for role in outcome.new_roles:
            self._emit(
                run,
                actor=self.team.leader.id,
                event_type="role_added",
                message=(
                    f"Leader created new Staff '{role.name}' ({role.id}) on {role.provider.value}/{role.model}, "
                    f"owning {role.allowed_paths}. It is saved for future runs."
                ),
                level="info",
                task_id=task.id,
                callback=callback,
            )
        self._emit(
            run,
            actor=self.team.leader.id,
            event_type="recovery_plan",
            message=(
                f"{outcome.diagnosis} Split '{task.title}' into {len(fresh)} checkpoint(s): "
                + "; ".join(f"{cp.title} -> {cp.assigned_role_id}" for cp in fresh)
            )[:900],
            level="success",
            task_id=task.id,
            callback=callback,
        )
        return True

    def _run_single_task(
        self,
        run: GoalRun,
        task: AgentTask,
        workspace: WorkspaceManager,
        verifier: Verifier,
        leader: LeaderAgent,
        callback: EventCallback | None = None,
    ) -> None:
        role = self.team.get_role(task.assigned_role_id)
        if role is None:
            task.status = TaskStatus.FAILED
            task.error = f"Assigned role '{task.assigned_role_id}' not found."
            return

        staff_agent = StaffAgent(role, usage=self.usage)
        known_good = (
            self.memory.unchanged_reviewed_paths(workspace.root, limit=25)
            if self.team.reuse_reviewed_work
            else []
        )
        feedback = (
            _format_decision_feedback(task.review)
            if task.review and not task.review.approved
            else ""
        )
        wt_mgr = GitWorktreeManager(workspace.root)
        use_wt = self.team.use_git_worktrees and wt_mgr.is_ready_repo()
        wt_path: Path | None = None
        wt_branch = ""
        task_ws = workspace
        task_verifier = verifier

        blocked_streak = 0
        rejections = 0
        try:
            # Acquire exclusive file locks before starting work
            self.guard.acquire_locks(task.id, role, task.owned_paths)
            self._emit(
                run,
                actor=role.id,
                event_type="lock_acquired",
                message=f"Locked {task.owned_paths} for '{task.title}'",
                task_id=task.id,
                callback=callback,
            )

            if use_wt:
                wt_path, wt_branch = wt_mgr.create_worktree(task.id, role.id)
                task.worktree_branch = wt_branch
                task_ws = WorkspaceManager(wt_path, self.guard)
                task_verifier = Verifier(wt_path)
                self._emit(
                    run,
                    actor="git_worktree",
                    event_type="worktree_created",
                    message=f"Isolated branch '{wt_branch}' at {wt_path}",
                    task_id=task.id,
                    callback=callback,
                )

            while task.attempts < task.max_attempts:
                self._check_cancelled()
                task.attempts += 1
                task.status = TaskStatus.IN_PROGRESS
                self._emit(
                    run,
                    actor=role.id,
                    event_type="task_started",
                    message=f"Attempt {task.attempts}/{task.max_attempts}: executing '{task.title}'",
                    task_id=task.id,
                    callback=callback,
                )

                try:
                    def _on_skill(skill_name: str, detail: str) -> None:
                        self._emit(
                            run,
                            actor=role.id,
                            event_type="skill_used",
                            message=f"Skill {detail}",
                            task_id=task.id,
                            callback=callback,
                        )

                    effective_steps = max(self.team.max_skill_steps, 8) if run.deep_mode else min(self.team.max_skill_steps, 5)
                    cached_proj = leader._get_project_object(workspace)
                    cached_files = self._get_workspace_files(workspace)
                    notes, changes = staff_agent.execute_task(
                        goal=run.goal,
                        task=task,
                        workspace=task_ws,
                        previous_feedback=feedback,
                        max_skill_steps=effective_steps,
                        on_skill=_on_skill,
                        attachments=run.attachments,
                        cancel_check=self._check_cancelled,
                        known_good_paths=known_good,
                        project_obj=cached_proj,
                        workspace_files=cached_files,
                    )
                    task.staff_notes = notes
                    task.files_changed = changes
                    task.diff_patch = (
                        wt_mgr.capture_diff(wt_path)
                        if wt_path is not None
                        else task_ws.last_diff
                    )
                    task.status = TaskStatus.SUBMITTED
                    self._emit(
                        run,
                        actor=role.id,
                        event_type="task_submitted",
                        message=f"Submitted {len(changes)} file change(s): {[c.path for c in changes]}",
                        task_id=task.id,
                        callback=callback,
                    )
                except (BoundaryViolationError, LockConflictError) as exc:
                    feedback = f"ROLE/LOCK VIOLATION BLOCKED: {exc}"
                    task.error = feedback
                    task.status = TaskStatus.CHANGES_REQUESTED
                    self._emit(
                        run,
                        actor="conflict_guard",
                        event_type="boundary_violation",
                        message=feedback,
                        level="warn",
                        task_id=task.id,
                        callback=callback,
                    )
                    continue

                # Verification & Leader Check Gate
                task.status = TaskStatus.CHECKING
                if task.verify_command:
                    self._emit(
                        run,
                        actor="verifier",
                        event_type="verify_started",
                        message=f"Running check: {task.verify_command}",
                        task_id=task.id,
                        callback=callback,
                    )
                task.verification = task_verifier.run(task.verify_command)
                if task.verify_command:
                    self._emit(
                        run,
                        actor="verifier",
                        event_type="verify_finished",
                        message=(
                            f"Check {'PASSED' if task.verification.passed else 'FAILED'} "
                            f"(exit {task.verification.exit_code}, {task.verification.duration_ms}ms)"
                        ),
                        level="success" if task.verification.passed else "warn",
                        task_id=task.id,
                        callback=callback,
                    )

                self._check_cancelled()
                decision = self._reuse_prior_approval(run, task, task_ws)
                if decision is not None:
                    self._emit(
                        run,
                        actor="orchestrator",
                        event_type="review_skipped",
                        message=(
                            f"'{task.title}' output is identical to work already reviewed & approved for "
                            "this goal (see .agentctl/MEMORY.md): no review model call, saves tokens."
                        ),
                        task_id=task.id,
                        callback=callback,
                    )
                else:
                    if self.team.skip_leader_review_on_failed_check:
                        decision = leader.quick_reject(task)
                    if decision is not None:
                        self._emit(
                            run,
                            actor="orchestrator",
                            event_type="review_skipped",
                            message=(
                                f"Check failed for '{task.title}': sent output straight back to "
                                f"{role.id} (no review model call, saves tokens)."
                            ),
                            task_id=task.id,
                            callback=callback,
                        )
                    else:
                        decision = leader.review_task(task, task_ws)
                task.review = decision
                task.review_history.append(decision)
                if decision.approved:
                    if wt_path is not None and wt_branch:
                        with self._git_merge_lock:
                            wt_mgr.merge_approved(
                                wt_path,
                                wt_branch,
                                f"agentctl({role.id}): {task.title}",
                            )
                        self._emit(
                            run,
                            actor="git_worktree",
                            event_type="worktree_merged",
                            message=f"Merged approved branch '{wt_branch}' into workspace",
                            level="success",
                            task_id=task.id,
                            callback=callback,
                        )
                    task.status = TaskStatus.APPROVED
                    task.error = ""
                    self._record_approved(run, task, workspace)
                    self._emit(
                        run,
                        actor=self.team.leader.id,
                        event_type="task_approved",
                        message=f"Approved '{task.title}': {decision.feedback}",
                        level="success",
                        task_id=task.id,
                        callback=callback,
                    )
                    return

                task.status = TaskStatus.CHANGES_REQUESTED
                if decision.updated_verify_command is not None:
                    task.verify_command = decision.updated_verify_command
                    self._emit(
                        run,
                        actor=self.team.leader.id,
                        event_type="verify_command_updated",
                        message=(
                            f"Leader updated verify_command for '{task.title}' to: "
                            f"{task.verify_command or '(none)'}"
                        ),
                        level="info",
                        task_id=task.id,
                        callback=callback,
                    )
                feedback = _format_decision_feedback(decision)
                rejections += 1
                trigger = min(max(1, self.team.recovery_after_failures), max(1, task.max_attempts - 1))
                if (
                    self.team.self_recovery
                    and rejections >= trigger
                    and task.recovery_depth < self.team.max_recovery_rounds
                    and self.team.staff
                ):
                    if self._recover_task(run, task, leader, callback):
                        return  # replaced by checkpoints; the scheduler picks them up
                    break  # recovery gave up: stop here (retrying the same task would only burn tokens)
                # Staff says it is BLOCKED (e.g. wrong folder, missing file): repeating the same attempt
                # cannot fix that and only burns tokens, so stop after the second identical block.
                blocked_streak = blocked_streak + 1 if task.staff_notes.strip().upper().startswith("BLOCKED") else 0
                if blocked_streak >= 2:
                    task.error = (
                        "Stalled: Staff reported BLOCKED twice, so more retries would waste tokens. "
                        f"Leader's note: {decision.feedback[:300]} Fix the cause, then click Retry Failed Tasks."
                    )
                    self._emit(
                        run,
                        actor=self.team.leader.id,
                        event_type="changes_requested",
                        message=f"Stopped retrying '{task.title}': {task.error}",
                        level="warn",
                        task_id=task.id,
                        callback=callback,
                    )
                    break
                next_hint = f" | Next: {'; '.join(decision.next_steps)}" if decision.next_steps else ""
                self._emit(
                    run,
                    actor=self.team.leader.id,
                    event_type="changes_requested",
                    message=f"Leader commented for {role.id} on '{task.title}': {decision.feedback}{next_hint}",
                    level="warn",
                    task_id=task.id,
                    callback=callback,
                )

            task.status = TaskStatus.FAILED
            if not task.error:
                task.error = f"Max attempts ({task.max_attempts}) reached without Leader approval."
            self._emit(
                run,
                actor=self.team.leader.id,
                event_type="task_failed",
                message=task.error,
                level="error",
                task_id=task.id,
                callback=callback,
            )
        except BudgetExceeded as exc:
            self.budget_hit = True
            self.cancel_event.set()  # stop every other task too
            task.status = TaskStatus.PENDING  # resumable after raising the budget
            task.error = str(exc)
            self._emit(
                run,
                actor="orchestrator",
                event_type="budget_exceeded",
                message=str(exc),
                level="error",
                task_id=task.id,
                callback=callback,
            )
        except RunCancelled:
            task.status = TaskStatus.PENDING  # resumable: not a failure
            task.error = "Cancelled by user."
            self._emit(
                run,
                actor="orchestrator",
                event_type="task_cancelled",
                message=f"Task '{task.title}' stopped because the run was cancelled.",
                level="warn",
                task_id=task.id,
                callback=callback,
            )
        except Exception as exc:  # pragma: no cover - defensive guard
            task.status = TaskStatus.FAILED
            task.error = str(exc)
            self._emit(
                run,
                actor="orchestrator",
                event_type="task_error",
                message=f"Task '{task.title}' crashed: {exc}",
                level="error",
                task_id=task.id,
                callback=callback,
            )
        finally:
            if wt_path is not None:
                with self._git_merge_lock:
                    wt_mgr.cleanup_worktree(wt_path, wt_branch)
            released = self.guard.release_locks(task.id)
            if released:
                self._emit(
                    run,
                    actor="conflict_guard",
                    event_type="lock_released",
                    message=f"Released {released} lock(s) for '{task.id}'",
                    task_id=task.id,
                    callback=callback,
                )

    def _execute_pending_tasks(
        self,
        run: GoalRun,
        workspace: WorkspaceManager,
        verifier: Verifier,
        leader: LeaderAgent,
        callback: EventCallback | None = None,
    ) -> None:
        """Run all pending tasks concurrently respecting dependencies and exclusive file locks."""
        in_flight: dict[Future[None], AgentTask] = {}
        with ThreadPoolExecutor(max_workers=self.max_parallel_staff) as pool:
            while True:
                status_by_id = {t.id: t.status for t in run.tasks}
                pending = [t for t in run.tasks if t.status == TaskStatus.PENDING]

                newly_blocked = False
                for task in pending:
                    if any(
                        status_by_id.get(dep) in {TaskStatus.FAILED, TaskStatus.BLOCKED}
                        for dep in task.depends_on
                    ):
                        task.status = TaskStatus.BLOCKED
                        task.error = "Blocked because an upstream dependency failed."
                        newly_blocked = True
                        self._emit(
                            run,
                            actor="orchestrator",
                            event_type="task_blocked",
                            message=f"Task '{task.title}' blocked by failed dependency {task.depends_on}",
                            level="error",
                            task_id=task.id,
                            callback=callback,
                        )
                if newly_blocked:
                    status_by_id = {t.id: t.status for t in run.tasks}

                ready = [] if self.cancel_event.is_set() else [
                    t
                    for t in run.tasks
                    if t.status == TaskStatus.PENDING
                    and all(status_by_id.get(dep) == TaskStatus.APPROVED for dep in t.depends_on)
                ]
                for task in ready:
                    if task in in_flight.values():
                        continue
                    fut = pool.submit(
                        self._run_single_task,
                        run,
                        task,
                        workspace,
                        verifier,
                        leader,
                        callback,
                    )
                    in_flight[fut] = task

                if not in_flight:
                    break

                done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                for fut in done:
                    in_flight.pop(fut)
                    fut.result()

    def execute_run(
        self,
        run: GoalRun,
        verify_command: str = "",
        clarify_if_unclear: bool = False,
        callback: EventCallback | None = None,
    ) -> GoalRun:
        """Analyze project, plan (if needed), execute tasks, and loop corrections until verified."""
        try:
            if not run.tasks:
                self.plan_only(
                    run,
                    verify_command=verify_command,
                    clarify_if_unclear=clarify_if_unclear,
                    callback=callback,
                )
                if run.status in {GoalStatus.COMPLETED, GoalStatus.NEEDS_CLARIFICATION}:
                    if run.status == GoalStatus.COMPLETED:
                        self._emit(
                            run,
                            actor="orchestrator",
                            event_type="usage_summary",
                            message=self.usage.summary_line(),
                            callback=callback,
                        )
                    return self.store.save_run(run)
            else:
                resumed = [
                    t
                    for t in run.tasks
                    if t.status
                    in {
                        TaskStatus.FAILED,
                        TaskStatus.BLOCKED,
                        TaskStatus.IN_PROGRESS,
                        TaskStatus.SUBMITTED,
                        TaskStatus.CHECKING,
                    }
                ]
                if resumed:
                    for t in resumed:
                        t.status = TaskStatus.PENDING
                        t.attempts = 0
                        t.error = ""
                        t.review = None
                    self._emit(
                        run,
                        actor="orchestrator",
                        event_type="run_resumed",
                        message=f"Retrying {len(resumed)} unapproved task(s) while keeping approved tasks.",
                        callback=callback,
                    )

            workspace = WorkspaceManager(run.workspace_dir, self.guard)
            verifier = Verifier(run.workspace_dir)
            leader = self._new_leader(run)

            final_cmd = verify_command or self.team.default_verify_command
            max_global_rounds = (
                max(self.team.max_review_rounds, 4) + 1
                if run.deep_mode
                else max(1, self.team.max_review_rounds + 1)
            )
            target_alignment = 99 if run.deep_mode else 80
            all_approved = False
            final_check_ok = True
            final_check_error = ""
            audit_ok = True
            audit_note = ""

            for global_round in range(1, max_global_rounds + 1):
                if self.cancel_event.is_set():
                    break
                run.status = GoalStatus.EXECUTING
                self.store.save_run(run)
                self._execute_pending_tasks(run, workspace, verifier, leader, callback)
                if self.cancel_event.is_set():
                    break

                all_approved = all(t.status in DONE_TASK_STATUSES for t in run.tasks)
                if not all_approved:
                    break

                # Final Goal Verification & Leader Cross-Staff Audit Gate
                run.status = GoalStatus.VERIFYING
                self.store.save_run(run)
                final_check_ok = True
                final_check_error = ""
                if final_cmd:
                    check = verifier.run(final_cmd)
                    final_check_ok = check.passed
                    if not check.passed:
                        err_snippet = (check.stderr or check.stdout).strip()[:300]
                        final_check_error = (
                            f"Final verify command '{final_cmd}' failed (exit {check.exit_code})"
                            + (f": {err_snippet}" if err_snippet else ".")
                        )
                    self._emit(
                        run,
                        actor="verifier",
                        event_type="final_verify",
                        message=(
                            f"Final check '{final_cmd}': PASSED"
                            if check.passed
                            else final_check_error
                        ),
                        level="success" if check.passed else "error",
                        callback=callback,
                    )

                live_tasks = [t for t in run.tasks if t.status != TaskStatus.REPLACED]
                if not run.deep_mode and final_check_ok and len(live_tasks) <= 1:
                    run.alignment_score = 95
                    audit_ok = True
                    audit_note = "Leader approved deliverable and checks (Fast mode)."
                else:
                    audit = leader.audit_goal(
                        run.goal,
                        live_tasks,
                        final_check_error=final_check_error,
                        target_alignment=target_alignment,
                    )
                    run.alignment_score = int(audit.get("alignment_score", 99))
                    audit_ok = bool(audit.get("approved", True)) and final_check_ok
                    audit_note = str(audit.get("summary", ""))
                    self._emit(
                        run,
                        actor=self.team.leader.id,
                        event_type="leader_final_audit",
                        message=(
                            f"Leader final check ({run.alignment_score}% goal alignment): {audit_note}"
                        ),
                        level="success" if audit_ok else "error",
                        callback=callback,
                    )

                if audit_ok and final_check_ok:
                    break

                # Loop back to Staff to correct whatever is still failing or incomplete
                if global_round < max_global_rounds and live_tasks:
                    fix_id = str(audit.get("fix_task_id") or "")
                    target_task = next(
                        (t for t in live_tasks if t.id == fix_id),
                        live_tasks[-1],
                    )
                    fix_msg = (
                        str(audit.get("fix_instructions") or "").strip()
                        or final_check_error
                        or audit_note
                        or "Please fix remaining integration/test issues."
                    )
                    loop_decision = ReviewDecision(
                        approved=False,
                        feedback=audit_note or fix_msg,
                        next_steps=[fix_msg],
                    )
                    target_task.review = loop_decision
                    target_task.review_history.append(loop_decision)
                    target_task.status = TaskStatus.PENDING
                    target_task.max_attempts = max(target_task.max_attempts, target_task.attempts + 1)
                    self._emit(
                        run,
                        actor=self.team.leader.id,
                        event_type="leader_fix_loop",
                        message=(
                            f"Leader sent '{target_task.title}' back to {target_task.assigned_role_id} "
                            f"to fix (Round {global_round}/{max_global_rounds - 1}): {fix_msg}"
                        ),
                        level="warn",
                        task_id=target_task.id,
                        callback=callback,
                    )

            self._emit(
                run,
                actor="orchestrator",
                event_type="usage_summary",
                message=self.usage.summary_line(),
                callback=callback,
            )
            if (
                all_approved
                and final_check_ok
                and audit_ok
                and not self.cancel_event.is_set()
            ):
                self._remember_lessons(run, audit_note)

            if self.cancel_event.is_set():
                run.status = GoalStatus.FAILED
                run.final_summary = (
                    f"Stopped: {self.usage.summary_line()} Raise `max_run_tokens` and execute again to resume."
                    if self.budget_hit
                    else "Run cancelled by user. Execute it again to resume unfinished tasks."
                )
                self._emit(
                    run,
                    actor="orchestrator",
                    event_type="run_cancelled",
                    message=run.final_summary,
                    level="warn",
                    callback=callback,
                )
            elif all_approved and final_check_ok and audit_ok:
                if run.auto_approve:
                    run.status = GoalStatus.COMPLETED
                    run.final_summary = (
                        f"Goal completed (auto-approved after Leader checks): "
                        f"{len(run.tasks)}/{len(run.tasks)} tasks approved by Leader."
                        + (f" {audit_note}" if audit_note else "")
                    )
                    self._emit(
                        run,
                        actor=self.team.leader.id,
                        event_type="goal_completed",
                        message=run.final_summary,
                        level="success",
                        callback=callback,
                    )
                else:
                    run.status = GoalStatus.AWAITING_APPROVAL
                    run.final_summary = (
                        f"Leader checked & approved all {len(run.tasks)}/{len(run.tasks)} tasks. "
                        "Waiting for Boss final approval."
                        + (f" {audit_note}" if audit_note else "")
                    )
                    self._emit(
                        run,
                        actor=self.team.leader.id,
                        event_type="awaiting_boss_approval",
                        message=run.final_summary,
                        level="warn",
                        callback=callback,
                    )
            else:
                run.status = GoalStatus.FAILED
                failed_ids = [t.id for t in run.tasks if t.status not in DONE_TASK_STATUSES]
                if failed_ids:
                    run.final_summary = f"Goal incomplete. Unapproved tasks: {failed_ids}."
                elif not final_check_ok:
                    run.final_summary = final_check_error
                else:
                    run.final_summary = f"Leader final audit rejected completion: {audit_note}"
                self._emit(
                    run,
                    actor=self.team.leader.id,
                    event_type="goal_failed",
                    message=run.final_summary,
                    level="error",
                    callback=callback,
                )
            return self.store.save_run(run)
        except Exception as exc:
            run.status = GoalStatus.FAILED
            run.final_summary = f"Orchestration error: {exc}"
            self._emit(
                run,
                actor="orchestrator",
                event_type="goal_error",
                message=run.final_summary,
                level="error",
                callback=callback,
            )
            return self.store.save_run(run)
