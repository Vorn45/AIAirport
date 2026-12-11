"""Leader Agent: decomposes one goal into conflict-free tasks and reviews staff work."""

from __future__ import annotations

import json
import re
from typing import Any

from backend.control.conflict_guard import (
    BoundaryViolationError,
    ConflictGuard,
    LockConflictError,
    patterns_overlap,
)
from backend.control.metrics import detect_project_stack
from backend.control.skills import build_project_object, run_read_skill
from backend.control.workspace import WorkspaceManager
from backend.models import (
    AgentRole,
    AgentTask,
    AttachmentRef,
    ReviewDecision,
    RoleType,
    TeamConfig,
)
from backend.providers import create_provider


LEADER_UNDERSTAND_SYSTEM = """You are the Leader (Tech Lead) analyzing a Project Object and a human's goal BEFORE planning tasks.
Examine the project's manifests, README, code symbols, and any attached files.

Decide whether the human's goal is clear enough to execute accurately:
- If the goal is clear and actionable (or the human already answered questions), set `is_clear: true` and `questions: []`.
- If the goal is very vague or ambiguous (e.g. "add more", "fix it", "update code" without saying what to change), set `is_clear: false` and ask 1 to 3 concise, concrete questions so you understand the human's exact intent.

Return JSON matching this exact schema:
{
  "project_purpose": "1-2 sentences describing what this project is, its stack, and key components",
  "goal_understanding": "1-2 sentences explaining clearly what the human wants done on this project",
  "is_clear": true,
  "questions": []
}"""


LEADER_PLAN_SYSTEM = """You are the Leader (Tech Lead) of a structured software engineering team.
Your job is to break ONE goal into clear, non-overlapping tasks assigned to your Staff roles.

STRICT RULES TO PREVENT WORK CONFLICTS:
1. Every task MUST be assigned to an existing staff role id.
2. Every task MUST declare explicit `owned_paths` (file paths or globs) that fit INSIDE that role's `allowed_paths` and NEVER touch its `denied_paths`.
3. NO TWO TASKS may have overlapping `owned_paths`. Staff roles must never edit each other's files.
4. Use `depends_on` (list of task ids) when one task needs another task's files first (for example, QA tests depending on Backend code).
5. ALWAYS match the project's EXISTING language & tech stack from `DETECTED PROJECT STACK` and `EXISTING WORKSPACE FILES` (e.g., Java/Spring, JavaScript/TypeScript/Node/Vue/React, Go, C#, PHP, Rust, Python). Do NOT default to Python unless the project is Python or the user asked for Python.
6. For `verify_command`, scope implementation tasks (`backend_dev`, `frontend_dev`) to checking ONLY their own files (e.g., `python -m py_compile app/core.py` or `npx tsc --noEmit`) — NEVER run the full `pytest` / test suite on a `backend_dev` or `frontend_dev` task if `qa_engineer` still needs to update/fix tests in a downstream task! Put `pytest` / `npm test` on the `qa_engineer` task instead.

If you need to inspect existing files first, you may call a read skill:
  {"action": "read_file", "path": "relative/path", "start_line": 1, "end_line": 150}
  {"action": "search_code", "query": "text"}

Otherwise return the task plan JSON matching this exact schema:
{
  "plan_summary": "short summary",
  "tasks": [
    {
      "id": "task-short-slug",
      "title": "short imperative title",
      "description": "detailed instructions for the staff agent",
      "assigned_role_id": "one of the staff role ids",
      "owned_paths": ["src/module.ext"],
      "acceptance_criteria": ["criterion 1"],
      "verify_command": "optional shell command to verify this task",
      "depends_on": []
    }
  ]
}"""

LEADER_REVIEW_SYSTEM = """You are the Leader (Tech Lead) checking a Staff agent's completed task.
Check whether:
1. The changed files satisfy the task description and acceptance criteria.
2. The automated verification command passed (if one ran).
3. There are no defects, edge-case bugs, or missing pieces.

CRITICAL: If the Staff work is NOT yet correct (or verification failed), set `approved: false`, explain clearly what is wrong in `feedback`, AND provide concrete `next_steps` pointing directly to that Staff role on what to fix next.

Return JSON matching this exact schema:
{
  "approved": true,
  "feedback": "clear review comment explaining what passed or exactly what is not yet correct",
  "next_steps": [
    "Specific step 1 telling the Staff member what to do next"
  ]
}"""

LEADER_FINAL_AUDIT_SYSTEM = """You are the Leader (Tech Lead) performing the FINAL end-to-end check across ALL Staff deliverables before approving the entire GoalRun.
Verify that all Staff tasks work together consistently, pass final verification, and satisfy the original human goal with no missing integration pieces.
If ANYTHING is still wrong or incomplete, set `approved: false`, pick the `fix_task_id` of the Staff task that should correct it, and write clear `fix_instructions` for that Staff member so they can fix it in a loop until correct.

Return JSON matching this exact schema:
{
  "approved": true,
  "summary": "concise final audit summary across all staff deliverables",
  "fix_task_id": "",
  "fix_instructions": ""
}"""

LEADER_LEARN_ROLES_SYSTEM = """You are the Leader (Tech Lead) inspecting a newly selected project workspace so you can learn its codebase and design the exact Staff roles needed to work on it without conflicts.

RULES:
1. Study the project manifests, stack, symbols, and file paths carefully.
2. Design 2 to 5 concrete Staff roles tailored to THIS project's real folders and modules (for example: backend_dev, frontend_dev, api_dev, mobile_dev, qa_engineer, docs_writer).
3. Every Staff role's `allowed_paths` MUST use non-overlapping glob patterns matching files/folders in this project (and MUST NOT overlap another Staff role's `allowed_paths` — never use `**` for a Staff role!).
4. Suggest `suggested_verify_command` ONLY if this project has a standalone project-wide test/build runner that works with no filename args (for example: `pytest`, `npm test`, `npm run build`, `mvn test`, `gradle test`, `go test ./...`); otherwise set `suggested_verify_command` to `""`. NEVER return a bare compiler name like `javac`, `python`, `gcc`, or `node`.

Return JSON matching this exact schema:
{
  "project_purpose": "1-2 sentences explaining what this project builds",
  "architecture_notes": "1-2 sentences describing the folder structure and key layers",
  "suggested_verify_command": "",
  "staff": [
    {
      "id": "backend_dev",
      "name": "Backend Engineer",
      "description": "What this role owns in THIS project",
      "allowed_paths": ["app/**", "server/**"],
      "denied_paths": ["tests/**", "frontend/**"],
      "rationale": "Why this role is needed for this project",
      "skills": ["analyze_project", "read_file", "search_code", "patch_file", "write_file", "run_command"]
    }
  ]
}"""


def _validate_plan(tasks: list[AgentTask], team: TeamConfig) -> None:
    """Ensure every task maps to a valid Staff role, obeys role boundaries, and has no overlapping paths."""
    guard = ConflictGuard()
    seen_ids: set[str] = set()
    for task in tasks:
        if task.id in seen_ids:
            raise ValueError(f"Duplicate task id '{task.id}' in plan.")
        seen_ids.add(task.id)

        role = team.get_role(task.assigned_role_id)
        if role is None or role.id == team.leader.id:
            raise BoundaryViolationError(
                f"Task '{task.id}' assigned to unknown or non-staff role '{task.assigned_role_id}'."
            )
        # Check role boundary and non-overlap across all planned tasks
        guard.acquire_locks(task.id, role, task.owned_paths)

    # Also verify dependency references exist and contain no self-dependency
    for task in tasks:
        for dep in task.depends_on:
            if dep == task.id:
                raise ValueError(f"Task '{task.id}' cannot depend on itself.")
            if dep not in seen_ids:
                raise ValueError(f"Task '{task.id}' depends on unknown task '{dep}'.")

    # Detect pair overlaps explicitly for clearer error messages
    for i, t1 in enumerate(tasks):
        for t2 in tasks[i + 1 :]:
            for p1 in t1.owned_paths:
                for p2 in t2.owned_paths:
                    if patterns_overlap(p1, p2):
                        raise LockConflictError(
                            f"Conflict in plan: '{t1.id}' ({p1}) overlaps '{t2.id}' ({p2})."
                        )


class LeaderAgent:
    """Plans goals into scoped Staff tasks and runs the final review gate."""

    def __init__(self, team: TeamConfig) -> None:
        self.team = team
        self.provider = create_provider(team.leader)

    def understand_goal(
        self,
        goal: str,
        workspace: WorkspaceManager,
        attachments: list[AttachmentRef] | None = None,
    ) -> dict[str, Any]:
        """Inspect the Project Object and clarify the human's goal before task planning."""
        project_obj = build_project_object(workspace)
        attached_block = ""
        if attachments:
            items = [
                {
                    "filename": a.filename,
                    "content_type": a.content_type,
                    "text_preview": a.text_preview[:3000] if a.text_preview else "<binary/file>",
                }
                for a in attachments
            ]
            attached_block = f"\nATTACHED USER FILES:\n{json.dumps(items, indent=2)}\n"

        prompt = (
            f"HUMAN GOAL:\n{goal}\n\n"
            f"PROJECT OBJECT (manifests, stack, symbols, files):\n"
            f"{json.dumps(project_obj, indent=2)[:14000]}\n"
            f"{attached_block}"
        )
        ctx: dict[str, Any] = {
            "phase": "leader_understand",
            "goal": goal,
            "project_object": project_obj,
        }
        raw = self.provider.complete_json(LEADER_UNDERSTAND_SYSTEM, prompt, context=ctx)
        raw_questions = raw.get("questions", [])
        questions = [str(q).strip() for q in raw_questions if str(q).strip()] if isinstance(raw_questions, list) else []
        return {
            "project_purpose": str(raw.get("project_purpose", "")),
            "goal_understanding": str(raw.get("goal_understanding", goal)),
            "is_clear": bool(raw.get("is_clear", True)),
            "questions": questions[:3],
            "project_object": project_obj,
        }

    def plan_goal(
        self,
        goal_id: str,
        goal: str,
        workspace_files: list[str],
        default_verify_command: str = "",
        workspace: WorkspaceManager | None = None,
        attachments: list[AttachmentRef] | None = None,
    ) -> tuple[str, list[AgentTask]]:
        """Ask the Leader model to produce a conflict-free task plan, retrying once if invalid."""
        staff_summary = [
            {
                "id": s.id,
                "name": s.name,
                "description": s.description,
                "allowed_paths": s.allowed_paths,
                "denied_paths": s.denied_paths,
            }
            for s in self.team.staff
        ]

        attached_block = ""
        if attachments:
            summary_items = [
                {
                    "filename": a.filename,
                    "content_type": a.content_type,
                    "size_bytes": a.size_bytes,
                    "text_preview": a.text_preview[:4000] if a.text_preview else "<binary/file>",
                }
                for a in attachments
            ]
            attached_block = f"\nATTACHED USER FILES:\n{json.dumps(summary_items, indent=2)}\n"

        detected_stack = (
            detect_project_stack(workspace.root, workspace_files)
            if workspace is not None
            else []
        )
        project_obj = build_project_object(workspace) if workspace is not None else {}

        base_prompt = (
            f"GOAL:\n{goal}\n\n"
            f"DETECTED PROJECT STACK: {json.dumps(detected_stack or ['New/Unspecified — follow language requested in GOAL'])}\n\n"
            f"PROJECT OBJECT SUMMARY:\n{json.dumps({'manifests': list(project_obj.get('manifests', {}).keys()), 'symbols': project_obj.get('symbols', {})}, indent=2)[:6000]}\n\n"
            f"STAFF ROLES:\n{json.dumps(staff_summary, indent=2)}\n\n"
            f"EXISTING WORKSPACE FILES ({len(workspace_files)} total):\n"
            f"{json.dumps(workspace_files[:150], indent=2)}\n"
            f"{attached_block}"
        )
        ctx: dict[str, Any] = {
            "phase": "leader_plan",
            "goal": goal,
            "staff": staff_summary,
            "workspace_files": workspace_files,
        }

        skill_history: list[dict[str, Any]] = []
        if workspace is not None:
            for _ in range(min(3, self.team.max_skill_steps)):
                plan_prompt = base_prompt
                if skill_history:
                    plan_prompt += f"\nFILES INSPECTED:\n{json.dumps(skill_history, indent=2)}\n"
                probe = self.provider.complete_json(LEADER_PLAN_SYSTEM, plan_prompt, context=ctx)
                action = str(probe.get("action", "")).lower()
                if action in {"read_file", "search_code", "list_files"} and "tasks" not in probe:
                    obs = run_read_skill(self.team.leader, workspace, probe)
                    skill_history.append({"call": probe, "result": obs})
                    continue
                # Store already-computed plan on first pass if no read skill was requested
                first_probe = probe
                break
            else:
                first_probe = None
        else:
            first_probe = None

        last_error = ""
        for attempt in range(2):
            if attempt == 0 and first_probe is not None:
                raw = first_probe
            else:
                prompt = base_prompt
                if skill_history:
                    prompt += f"\nFILES INSPECTED:\n{json.dumps(skill_history, indent=2)}\n"
                if last_error:
                    prompt += (
                        f"\nPREVIOUS PLAN FAILED VALIDATION WITH ERROR:\n{last_error}\n"
                        "Fix the role assignments or owned_paths so there are ZERO overlaps or boundary violations."
                    )
                raw = self.provider.complete_json(LEADER_PLAN_SYSTEM, prompt, context=ctx)
            plan_summary = str(raw.get("plan_summary", "Leader plan created."))
            raw_tasks = raw.get("tasks", [])
            if not isinstance(raw_tasks, list) or not raw_tasks:
                last_error = "Plan must include a non-empty 'tasks' list."
                continue

            tasks: list[AgentTask] = []
            for idx, item in enumerate(raw_tasks, start=1):
                tasks.append(
                    AgentTask(
                        id=str(item.get("id") or f"task-{idx}"),
                        goal_id=goal_id,
                        title=str(item.get("title") or f"Task {idx}"),
                        description=str(item.get("description") or goal),
                        assigned_role_id=str(item.get("assigned_role_id") or ""),
                        owned_paths=[str(p) for p in item.get("owned_paths", [])],
                        acceptance_criteria=[str(c) for c in item.get("acceptance_criteria", [])],
                        verify_command=str(item.get("verify_command") or default_verify_command),
                        depends_on=[str(d) for d in item.get("depends_on", [])],
                        max_attempts=self.team.max_review_rounds + 1,
                    )
                )
            try:
                _validate_plan(tasks, self.team)
                return plan_summary, tasks
            except (BoundaryViolationError, LockConflictError, ValueError) as exc:
                last_error = str(exc)

        raise ValueError(f"Leader failed to produce a valid conflict-free plan: {last_error}")

    def review_task(self, task: AgentTask, workspace: WorkspaceManager) -> ReviewDecision:
        """Review a Staff agent's deliverables, recommend fixes, and point Staff to next steps."""
        verify_failed = bool(task.verification and not task.verification.passed)
        verify_err = ""
        if verify_failed and task.verification:
            err_detail = (task.verification.stderr or task.verification.stdout).strip()
            verify_err = (
                f"Automated check '{task.verification.command}' FAILED "
                f"(exit {task.verification.exit_code}): {err_detail[:600]}"
            )

        previews: dict[str, str] = {}
        for change in task.files_changed:
            if change.action == "write":
                try:
                    previews[change.path] = workspace.read_file(change.path, max_chars=2500)
                except FileNotFoundError:
                    previews[change.path] = "<missing on disk>"

        prompt = (
            f"TASK: {task.title} ({task.id})\n"
            f"ASSIGNED STAFF ROLE: {task.assigned_role_id}\n"
            f"ATTEMPT: {task.attempts}/{task.max_attempts}\n"
            f"DESCRIPTION: {task.description}\n"
            f"ACCEPTANCE CRITERIA: {json.dumps(task.acceptance_criteria)}\n"
            f"STAFF NOTES: {task.staff_notes}\n"
            f"FILES CHANGED: {json.dumps([c.model_dump() for c in task.files_changed], indent=2)}\n"
            f"VERIFICATION: {task.verification.model_dump_json(indent=2) if task.verification else 'None'}\n"
            + (f"VERIFICATION FAILURE ALERT: {verify_err}\n" if verify_err else "")
            + f"FILE PREVIEWS:\n{json.dumps(previews, indent=2)}\n"
        )
        ctx: dict[str, Any] = {
            "phase": "leader_review",
            "task": task.model_dump(mode="json"),
            "verification": task.verification.model_dump(mode="json") if task.verification else None,
            "files_changed": [c.model_dump(mode="json") for c in task.files_changed],
        }
        try:
            raw = self.provider.complete_json(LEADER_REVIEW_SYSTEM, prompt, context=ctx)
        except Exception as exc:
            if verify_failed:
                return ReviewDecision(
                    approved=False,
                    feedback=verify_err,
                    next_steps=[
                        f"Inspect the failure in '{task.verification.command}'",
                        f"Update files in {task.owned_paths} and re-verify before submitting",
                    ],
                )
            raise exc

        raw_steps = raw.get("next_steps", [])
        next_steps = (
            [str(s).strip() for s in raw_steps if str(s).strip()]
            if isinstance(raw_steps, list)
            else []
        )
        approved = bool(raw.get("approved", False)) and not verify_failed
        feedback = str(raw.get("feedback", "")).strip()
        if verify_failed and verify_err not in feedback:
            feedback = f"{verify_err} — {feedback}".strip(" —")
        if not approved and not next_steps:
            next_steps = [
                f"Review Leader comment for '{task.title}' and fix issues inside {task.owned_paths}.",
            ]
        return ReviewDecision(
            approved=approved,
            feedback=feedback,
            next_steps=next_steps,
        )

    def audit_goal(
        self,
        goal: str,
        tasks: list[AgentTask],
        final_check_error: str = "",
    ) -> dict[str, Any]:
        """Run a final Leader audit checking all Staff deliverables together against the goal."""
        summary_rows = [
            {
                "id": t.id,
                "title": t.title,
                "assigned_role_id": t.assigned_role_id,
                "status": t.status.value,
                "files_changed": [c.path for c in t.files_changed],
                "verification_passed": t.verification.passed if t.verification else None,
                "staff_notes": t.staff_notes[:500],
            }
            for t in tasks
        ]
        prompt = (
            f"ORIGINAL GOAL:\n{goal}\n\n"
            + (f"FINAL VERIFICATION FAILURE:\n{final_check_error}\n\n" if final_check_error else "")
            + f"ALL STAFF DELIVERABLES ({len(tasks)} tasks):\n"
            + f"{json.dumps(summary_rows, indent=2)}\n"
        )
        ctx: dict[str, Any] = {
            "phase": "leader_final_audit",
            "goal": goal,
            "tasks": summary_rows,
            "final_check_error": final_check_error,
        }
        raw = self.provider.complete_json(LEADER_FINAL_AUDIT_SYSTEM, prompt, context=ctx)
        approved = bool(raw.get("approved", True)) and not bool(final_check_error)
        return {
            "approved": approved,
            "summary": str(raw.get("summary") or final_check_error or "Leader completed cross-staff audit."),
            "fix_task_id": str(raw.get("fix_task_id") or ""),
            "fix_instructions": str(raw.get("fix_instructions") or final_check_error or ""),
        }

    def learn_and_design_roles(self, workspace: WorkspaceManager) -> dict[str, Any]:
        """Inspect a selected project and design conflict-free Staff roles tailored to its structure."""
        project_obj = build_project_object(workspace)
        prompt = (
            f"SELECTED PROJECT FOLDER: {workspace.root}\n\n"
            f"PROJECT OBJECT (stack, manifests, symbols, existing files):\n"
            f"{json.dumps(project_obj, indent=2)[:15000]}\n"
        )
        ctx: dict[str, Any] = {
            "phase": "leader_learn_roles",
            "project_object": project_obj,
            "current_staff": [s.model_dump(mode="json") for s in self.team.staff],
        }
        raw = self.provider.complete_json(LEADER_LEARN_ROLES_SYSTEM, prompt, context=ctx)

        fallback_template = self.team.staff[0] if self.team.staff else self.team.leader
        default_skills = [
            "analyze_project",
            "read_file",
            "search_code",
            "patch_file",
            "write_file",
            "run_command",
        ]
        valid_skills = set(default_skills)

        raw_staff = raw.get("staff", [])
        if not isinstance(raw_staff, list) or not raw_staff:
            raw_staff = []

        designed_roles: list[AgentRole] = []
        rationales: dict[str, str] = {}
        claimed_patterns: list[str] = []
        seen_ids: set[str] = {self.team.leader.id}

        for idx, item in enumerate(raw_staff[:6], start=1):
            if not isinstance(item, dict):
                continue
            rid = re.sub(r"[^a-z0-9_]", "_", str(item.get("id", f"staff_{idx}")).strip().lower()).strip("_")
            if not rid or rid in seen_ids:
                rid = f"role_{idx}"
            if rid in seen_ids:
                continue
            seen_ids.add(rid)

            existing = self.team.get_role(rid)
            base_role = existing if existing and existing.role_type == RoleType.STAFF else fallback_template

            raw_allowed = [
                str(p).strip()
                for p in item.get("allowed_paths", [])
                if str(p).strip() and str(p).strip() != "**"
            ]
            # Filter patterns that overlap previously claimed Staff lanes
            safe_allowed: list[str] = []
            for pat in raw_allowed:
                if not any(patterns_overlap(pat, prev) for prev in claimed_patterns):
                    safe_allowed.append(pat)
                    claimed_patterns.append(pat)
            if not safe_allowed:
                fallback_pat = f"{rid}/**"
                safe_allowed = [fallback_pat]
                claimed_patterns.append(fallback_pat)

            raw_denied = [str(p).strip() for p in item.get("denied_paths", []) if str(p).strip()]
            raw_skills = [
                str(s).strip()
                for s in item.get("skills", default_skills)
                if str(s).strip() in valid_skills
            ]
            skills = raw_skills or default_skills

            role = AgentRole(
                id=rid,
                name=str(item.get("name") or rid.replace("_", " ").title()),
                role_type=RoleType.STAFF,
                provider=base_role.provider,
                model=base_role.model,
                cli_command=base_role.cli_command,
                description=str(item.get("description") or f"Project role owning {', '.join(safe_allowed)}"),
                allowed_paths=safe_allowed,
                denied_paths=raw_denied,
                skills=skills,
                can_write_files=True,
            )
            designed_roles.append(role)
            rationales[rid] = str(item.get("rationale") or role.description)

        if not designed_roles:
            designed_roles = list(self.team.staff)
            for s in designed_roles:
                rationales[s.id] = s.description

        suggested_cmd = str(raw.get("suggested_verify_command") or "").strip()
        if suggested_cmd.lower() in {"javac", "java", "python", "python3", "node", "gcc", "g++", "go"}:
            suggested_cmd = ""

        return {
            "path": str(workspace.root),
            "project_purpose": str(raw.get("project_purpose") or "Project inspected by Tech Lead."),
            "architecture_notes": str(raw.get("architecture_notes") or ""),
            "stack": project_obj.get("stack", []),
            "file_count": int(project_obj.get("file_count", 0)),
            "suggested_verify_command": suggested_cmd,
            "suggested_staff": designed_roles,
            "role_rationales": rationales,
        }
