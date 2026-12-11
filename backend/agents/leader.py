"""Leader Agent: decomposes one goal into conflict-free tasks and reviews staff work."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from backend.control.conflict_guard import (
    BoundaryViolationError,
    ConflictGuard,
    LockConflictError,
    patterns_overlap,
)
from backend.control.memory import ProjectMemory
from backend.control.metrics import detect_project_stack
from backend.control.usage import BudgetExceeded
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
from backend.providers.base import ResilientProvider


LEADER_UNDERSTAND_SYSTEM = """You are the Leader (Tech Lead) analyzing a Project Object, any attached files/screenshots, recent goals on this workspace, and a human's goal BEFORE planning tasks.
Examine the project's manifests, README, code symbols, recent workspace goals, and attached files (and visually inspect any attached screenshots/images to see what element, UI, or error the human is pointing at).
IMPORTANT: Attached image/screenshot files are VISUAL REFERENCES explaining what the human sees or wants changed inside the project — do NOT interpret deleting/editing the uploaded screenshot itself as the goal unless the human explicitly names that file path inside the workspace.

Decide whether the human's goal is clear enough to execute accurately:
- If the goal is clear and actionable (or clarified by recent workspace goals / human answers), set `is_clear: true` and `questions: []`.
- If the goal is very vague or ambiguous (e.g. "add more", "fix it", "change language in project" without specifying which language or whether spoken UI text vs programming language), set `is_clear: false` and ask 1 to 3 concise, concrete questions so you understand the human's exact intent.

Return JSON matching this exact schema:
{
  "project_purpose": "1-2 sentences describing what this project is, its stack, and key components",
  "goal_understanding": "1-2 sentences explaining clearly what the human wants done on this project",
  "is_clear": true,
  "questions": []
}"""


LEADER_PLAN_SYSTEM = """You are the Leader (Tech Lead) of a structured software engineering team handling potentially large codebases and complex bugs or features.
Inspect `PROJECT OBJECT SUMMARY`, `PROJECT MEMORY`, `RECENT GOALS ON THIS WORKSPACE`, and `EXISTING WORKSPACE FILES` first. If they already identify the relevant files or question answer clearly, return your JSON plan directly on turn 1 (do NOT waste turns calling `analyze_project` or `list_files`). Only call `read_files` / `search_code` / `read_file` when you genuinely need exact lines or code you haven't seen yet.

STRICT RULES TO PREVENT WORK CONFLICTS:
1. Assign tasks to existing `STAFF ROLES`, OR if existing roles do not cover part of this big project / error or need extra specialist help, define new non-overlapping roles in `"new_roles"` and assign tasks to them!
2. Every task MUST declare explicit `owned_paths` (file paths or globs) that fit INSIDE that role's `allowed_paths` and NEVER touch its `denied_paths`.
3. NO TWO TASKS (and no two `new_roles`) may have overlapping paths. Staff roles must never edit each other's files.
4. Use `depends_on` (list of task ids) when one task needs another task's files first (for example, QA tests depending on Backend code).
5. ALWAYS match the project's EXISTING language & tech stack from `DETECTED PROJECT STACK` and `EXISTING WORKSPACE FILES` (e.g., Java/Spring, JavaScript/TypeScript/Node/Vue/React, Go, C#, PHP, Rust, Python). Do NOT default to Python unless the project is Python or the user asked for Python.
6. For `verify_command`, scope implementation tasks to checking ONLY their own files (e.g., `python -m py_compile app/core.py` or `npx tsc --noEmit`) — NEVER run the full `pytest` / test suite on an implementation task if `qa_engineer` still needs to update/fix tests downstream! Put full test runs on the QA/test task.
7. Respect `HOST_OS`: on Windows (`cmd.exe`), NEVER use POSIX/bash commands like `test -f`, `test ! -f`, `rm -rf`, `grep`, or `cat` in `verify_command` (use `python -c ...`, `node -e ...`, `pytest`, `npm test`, etc., or `""`).
8. If `ATTACHED USER FILES` contains screenshots/images (`image/*`), inspect what UI component, text, or error is SHOWN inside the screenshot, use `search_code` / `read_file` to locate the real workspace source file(s), and assign tasks on those workspace files — NEVER plan a task to delete an uploaded screenshot attachment!
9. If the goal is ONLY a question or a read-only report (nothing must be created, edited or deleted — e.g. "what is the state of my project?"), do NOT create Staff tasks: return `"tasks": []` and put the complete answer in `"answer"`. However, do NOT mistake a project-modification request (e.g. "use Khmer language", "change language in project") for a chat-language preference unless the workspace has no editable source code. If the goal is too ambiguous or the workspace lacks editable files for what the human asked, return `"tasks": []`, explain clearly in `"plan_summary"`, and put 1-2 short clarifying questions in `"questions": [...]`.

If you need to inspect existing files or trace errors first, call a read skill before finalizing your plan:
  {"action": "analyze_project"}
  {"action": "read_file", "path": "relative/path", "start_line": 1, "end_line": 150}
  {"action": "read_files", "paths": ["a/one", "b/two"]}   (up to 5 files in ONE turn: preferred, much faster)
  {"action": "search_code", "query": "text"}

Otherwise return the task plan JSON matching this exact schema:
{
  "project_purpose": "1 short sentence describing what this project builds",
  "goal_understanding": "1 clear sentence stating what the human wants done",
  "plan_summary": "root-cause analysis + high-accuracy plan summary",
  "answer": "ONLY for question/report goals with no file changes: the full answer (otherwise omit)",
  "questions": [],
  "new_roles": [
    {
      "id": "optional_new_role_id",
      "name": "Optional Specialist Name",
      "description": "What this added Staff role owns",
      "allowed_paths": ["uncovered_dir/**"],
      "denied_paths": ["tests/**"]
    }
  ],
  "tasks": [
    {
      "id": "task-short-slug",
      "title": "short imperative title",
      "description": "detailed root-cause fix / feature instructions for the staff agent",
      "assigned_role_id": "staff role id (existing or from new_roles)",
      "owned_paths": ["src/module.ext"],
      "acceptance_criteria": ["specific human-intent criterion 1"],
      "verify_command": "optional shell command to verify this task",
      "depends_on": []
    }
  ]
}"""

LEADER_REVIEW_SYSTEM = """You are the Leader (Tech Lead) checking a Staff agent's completed task.
Check whether:
1. The changed files satisfy the task description and acceptance criteria.
2. The automated verification command passed (if one ran).
3. If the task intended to edit or delete files in the workspace, `FILES CHANGED` is non-empty and modified real existing workspace files (NEVER approve a task that "deleted" a non-existent file or made zero actual changes when work was requested).
4. There are no defects, edge-case bugs, or missing pieces.

CRITICAL: If the Staff work is NOT yet correct (or verification failed), set `approved: false`, explain clearly what is wrong in `feedback`, AND provide concrete `next_steps` pointing directly to that Staff role on what to fix next.
Also: if `verify_command` failed ONLY because the command itself used a missing/invalid OS syntax (like `'test'` on Windows) rather than a code bug, set `"updated_verify_command"` to a valid cross-platform replacement command (or `""` if none is needed) so the next attempt can verify cleanly!

Return JSON matching this exact schema:
{
  "approved": true,
  "feedback": "clear review comment explaining what passed or exactly what is not yet correct",
  "next_steps": [
    "Specific step 1 telling the Staff member what to do next"
  ],
  "updated_verify_command": null
}"""

LEADER_FINAL_AUDIT_SYSTEM = """You are the Leader (Tech Lead) performing the FINAL end-to-end check across ALL Staff deliverables before approving the entire GoalRun.
Deeply analyze EVERY requirement in ORIGINAL GOAL against all Staff deliverables, changed files, and verification results.
Score how accurately the team solved what the human actually wants (`alignment_score`: 0 to 100).
If ANYTHING is still wrong, incomplete, untested, or `alignment_score` is below the required target (e.g. 99%), set `approved: false`, list `missing_requirements`, pick the `fix_task_id` of the Staff task that should correct it, and write clear `fix_instructions` so they loop until ~99-100% accurate.

Return JSON matching this exact schema:
{
  "approved": true,
  "alignment_score": 99,
  "missing_requirements": [],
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


DEFAULT_STAFF_SKILLS = [
    "analyze_project",
    "read_file",
    "search_code",
    "patch_file",
    "write_file",
    "run_command",
]


def _sanitize_staff_role(
    item: dict[str, Any],
    fallback_id: str,
    team: TeamConfig,
    claimed_patterns: list[str],
    seen_ids: set[str],
) -> AgentRole | None:
    """Build a conflict-free Staff AgentRole from model output, inheriting team AI link."""
    rid = re.sub(r"[^a-z0-9_]", "_", str(item.get("id", fallback_id)).strip().lower()).strip("_")
    if not rid or rid in seen_ids:
        rid = fallback_id
    if rid in seen_ids:
        return None
    seen_ids.add(rid)

    fallback_template = team.staff[0] if team.staff else team.leader
    existing = team.get_role(rid)
    base_role = existing if existing and existing.role_type == RoleType.STAFF else fallback_template

    raw_allowed = [
        str(p).strip()
        for p in item.get("allowed_paths", [])
        if str(p).strip() and str(p).strip() != "**"
    ]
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
    valid_skills = set(DEFAULT_STAFF_SKILLS)
    raw_skills = [
        str(s).strip()
        for s in item.get("skills", DEFAULT_STAFF_SKILLS)
        if str(s).strip() in valid_skills
    ]
    return AgentRole(
        id=rid,
        name=str(item.get("name") or rid.replace("_", " ").title()),
        role_type=RoleType.STAFF,
        provider=base_role.provider,
        model=base_role.model,
        cli_command=base_role.cli_command,
        description=str(item.get("description") or f"Project role owning {', '.join(safe_allowed)}"),
        allowed_paths=safe_allowed,
        denied_paths=raw_denied,
        skills=raw_skills or list(DEFAULT_STAFF_SKILLS),
        can_write_files=True,
    )


class LeaderAgent:
    """Plans goals into scoped Staff tasks and runs the final review gate."""

    def __init__(
        self,
        team: TeamConfig,
        usage: Any = None,
        memory: ProjectMemory | None = None,
    ) -> None:
        self.team = team
        self.usage = usage
        self.memory = memory
        self.provider = create_provider(team.leader, usage)
        # Per-task review can run on a cheaper model than planning/auditing.
        self.review_provider = (
            create_provider(team.reviewer, usage) if team.reviewer is not None else self.provider
        )
        self.last_added_roles: list[AgentRole] = []
        self._digest_cache: dict[str, str] = {}
        self._project_obj_cache: dict[str, dict[str, Any]] = {}
        self.workspace_dir = ""  # set by the orchestrator so CLI agents run inside the project folder
        self.last_answer = ""  # direct answer when the goal is a question (no Staff tasks needed)
        self.last_questions: list[str] = []  # clarifying questions if plan_goal cannot safely act yet
        self.last_project_purpose = ""
        self.last_goal_understanding = ""
        self.memory_was_fresh = False  # True if MEMORY.md already matched the project's structure

    def _get_project_object(self, workspace: WorkspaceManager) -> dict[str, Any]:
        """Cache build_project_object per workspace root within this LeaderAgent."""
        key = str(workspace.root)
        if key not in self._project_obj_cache:
            self._project_obj_cache[key] = build_project_object(workspace)
        return self._project_obj_cache[key]

    def bind(self, usage: Any, memory: ProjectMemory | None) -> None:
        """Attach the run's token tracker and project memory after construction."""
        self.usage = usage
        self.memory = memory
        for prov in {id(self.provider): self.provider, id(self.review_provider): self.review_provider}.values():
            if isinstance(prov, ResilientProvider):
                prov.usage = usage

    def _memory_digest(self, workspace: WorkspaceManager | None, project_obj: dict[str, Any]) -> str:
        """Compact project digest (+ lessons) from memory; empty string when memory is disabled."""
        if self.memory is None or workspace is None:
            return ""
        key = str(workspace.root)
        if key not in self._digest_cache:
            self.memory_was_fresh = self.memory.is_fresh(workspace.root, project_obj)
            self._digest_cache[key] = self.memory.get_digest(
                workspace.root, project_obj, self.team, self.usage
            )
        return self._digest_cache[key]

    def understand_goal(
        self,
        goal: str,
        workspace: WorkspaceManager,
        attachments: list[AttachmentRef] | None = None,
        recent_goals: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Inspect the Project Object and clarify the human's goal before task planning."""
        project_obj = self._get_project_object(workspace)
        attached_block = ""
        if attachments:
            items = [
                {
                    "filename": a.filename,
                    "content_type": a.content_type,
                    "text_preview": a.text_preview[:3000] if a.text_preview else "<attached image/file — inspect visually if image/*>",
                }
                for a in attachments
            ]
            attached_block = f"\nATTACHED USER FILES:\n{json.dumps(items, indent=2)}\n"

        digest = self._memory_digest(workspace, project_obj)
        if digest:
            project_block = (
                "PROJECT MEMORY (compact digest of manifests, stack, structure and past lessons):\n"
                f"{digest}\n"
                f"STACK: {json.dumps(project_obj.get('stack', []))}\n"
            )
        else:
            project_block = (
                "PROJECT OBJECT (manifests, stack, symbols, files):\n"
                f"{json.dumps(project_obj, indent=2)[:14000]}\n"
            )
        recent_block = (
            f"\nRECENT GOALS ON THIS WORKSPACE (for follow-up context):\n{json.dumps(recent_goals, indent=2)}\n"
            if recent_goals
            else ""
        )
        prompt = f"HUMAN GOAL:\n{goal}\n{recent_block}\n{project_block}{attached_block}"
        ctx: dict[str, Any] = {
            "phase": "leader_understand",
            "workspace_dir": self.workspace_dir or str(workspace.root),
            "goal": goal,
            "project_object": project_obj,
            "attachments": [a.model_dump(mode="json") for a in (attachments or [])],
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
        deep_mode: bool = True,
        recent_goals: list[dict[str, str]] | None = None,
        clarify_if_unclear: bool = True,
        force_plan: bool = False,
    ) -> tuple[str, list[AgentTask]]:
        """Ask the Leader model to analyze files, expand roles if needed, and build a conflict-free plan."""
        self.last_added_roles = []
        self.last_answer = ""
        self.last_questions = []
        self.last_project_purpose = ""
        self.last_goal_understanding = ""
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
                    "text_preview": a.text_preview[:4000] if a.text_preview else "<attached image/file — inspect visually if image/*>",
                }
                for a in attachments
            ]
            attached_block = f"\nATTACHED USER FILES:\n{json.dumps(summary_items, indent=2)}\n"

        project_obj = self._get_project_object(workspace) if workspace is not None else {}
        detected_stack = (
            list(project_obj.get("stack") or [])
            if project_obj
            else (
                detect_project_stack(workspace.root, workspace_files)
                if workspace is not None
                else []
            )
        )

        host_os = "Windows (cmd.exe — NEVER use POSIX commands like 'test -f', 'rm', or 'grep')" if os.name == "nt" else os.name
        digest = self._memory_digest(workspace, project_obj) if project_obj else ""
        memory_block = f"PROJECT MEMORY:\n{digest}\n\n" if digest else ""
        symbols_cap = 3000 if digest else 6000
        reviewed = (
            self.memory.unchanged_reviewed_paths(workspace.root)
            if digest and self.memory is not None and workspace is not None
            else []
        )
        if reviewed:
            memory_block += (
                "ALREADY REVIEWED & APPROVED, UNCHANGED SINCE (do not re-read or re-inspect these unless the "
                f"goal needs them):\n{json.dumps(reviewed)}\n\n"
            )
        recent_block = (
            f"RECENT GOALS ON THIS WORKSPACE (for follow-up context):\n{json.dumps(recent_goals, indent=2)}\n\n"
            if recent_goals
            else ""
        )
        mode_note = ""
        if force_plan:
            mode_note = (
                "CRITICAL EXECUTION INSTRUCTION: The human ALREADY replied or clicked 'Proceed Anyway'. "
                "Do NOT ask clarifying questions or return empty tasks. Pick concrete sensible changes inside the existing "
                "project files and return a valid non-empty 'tasks' plan now.\n\n"
            )
        elif not clarify_if_unclear:
            mode_note = (
                "AUTONOMOUS MODE (`Ask Clarify` is OFF): For open-ended goals (like 'change ui', 'improve design', "
                "'refactor', or 'optimize'), do NOT stop to ask questions — pick the highest-value sensible improvements "
                "across the existing workspace files and return concrete Staff 'tasks' right away!\n\n"
            )
        base_prompt = (
            f"GOAL:\n{goal}\n\n"
            f"{mode_note}"
            f"{recent_block}"
            f"HOST_OS: {host_os}\n"
            f"DETECTED PROJECT STACK: {json.dumps(detected_stack or ['New/Unspecified — follow language requested in GOAL'])}\n\n"
            f"{memory_block}"
            f"PROJECT OBJECT SUMMARY:\n{json.dumps({'manifests': list(project_obj.get('manifests', {}).keys()), 'symbols': project_obj.get('symbols', {})}, indent=2)[:symbols_cap]}\n\n"
            f"STAFF ROLES:\n{json.dumps(staff_summary, indent=2)}\n\n"
            f"EXISTING WORKSPACE FILES ({len(workspace_files)} total):\n"
            f"{json.dumps(workspace_files[:150], indent=2)}\n"
            f"{attached_block}"
        )
        ctx: dict[str, Any] = {
            "phase": "leader_plan",
            "workspace_dir": self.workspace_dir or (str(workspace.root) if workspace is not None else ""),
            "goal": goal,
            "staff": staff_summary,
            "workspace_files": workspace_files,
            "attachments": [a.model_dump(mode="json") for a in (attachments or [])],
        }

        skill_history: list[dict[str, Any]] = []
        if workspace is not None:
            pre_read_budget = max(4, min(6, self.team.max_skill_steps)) if deep_mode else min(2, self.team.max_skill_steps)
            if digest and self.memory_was_fresh:
                # Project already understood (MEMORY.md matches its structure): far fewer inspection calls.
                pre_read_budget = min(pre_read_budget, 2)
            for _ in range(pre_read_budget):
                plan_prompt = base_prompt
                if skill_history:
                    plan_prompt += f"\nFILES INSPECTED:\n{json.dumps(skill_history, indent=2)}\n"
                probe = self.provider.complete_json(LEADER_PLAN_SYSTEM, plan_prompt, context=ctx)
                action = str(probe.get("action", "")).lower()
                if action in {"analyze_project", "read_file", "read_files", "search_code", "list_files"} and "tasks" not in probe:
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

            # Register any dynamic specialist Staff roles Leader added to help on big projects
            raw_new_roles = raw.get("new_roles", [])
            if isinstance(raw_new_roles, list) and raw_new_roles:
                claimed = [p for s in self.team.staff for p in s.allowed_paths]
                seen = {self.team.leader.id, *(s.id for s in self.team.staff)}
                for idx, nr in enumerate(raw_new_roles[:4], start=1):
                    if not isinstance(nr, dict):
                        continue
                    added = _sanitize_staff_role(nr, f"helper_{idx}", self.team, claimed, seen)
                    if added is not None:
                        self.team.staff.append(added)
                        self.last_added_roles.append(added)

            plan_summary = str(raw.get("plan_summary", "Leader plan created."))
            if raw.get("project_purpose"):
                self.last_project_purpose = str(raw.get("project_purpose", "")).strip()
            if raw.get("goal_understanding"):
                self.last_goal_understanding = str(raw.get("goal_understanding", "")).strip()
            raw_tasks = raw.get("tasks", [])
            answer = str(raw.get("answer") or "").strip()
            raw_questions = raw.get("questions") or raw.get("clarify_questions") or []
            questions = (
                [str(q).strip() for q in raw_questions if str(q).strip()][:3]
                if isinstance(raw_questions, list)
                else []
            )
            if isinstance(raw_tasks, list) and not raw_tasks:
                if force_plan:
                    if answer and "question" not in answer.lower() and "?" not in answer:
                        self.last_answer = answer
                        return plan_summary, []
                    last_error = (
                        "Human clicked Proceed Anyway — do NOT ask questions or return empty tasks. "
                        "Choose concrete improvements on existing workspace files and return non-empty 'tasks'."
                    )
                    continue
                if questions:
                    self.last_questions = questions
                    return plan_summary, []
                if answer:
                    self.last_answer = answer  # question/report goal: no Staff work needed
                    return plan_summary, []
                if attempt == 1 and plan_summary.strip() and plan_summary.strip() != "Leader plan created.":
                    self.last_questions = [
                        f"{plan_summary.strip()} Please clarify the exact change, language, or target files you want."
                    ]
                    return plan_summary, []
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

    def quick_reject(self, task: AgentTask) -> ReviewDecision | None:
        """Reject without a model call when the automated check failed for a real code reason.

        Returns None (=> ask the reviewer model) when the check passed, or when it failed because
        the verify command itself is broken for this OS (so the reviewer can repair it) or timed out.
        """
        check = task.verification
        if check is None or check.passed:
            return None
        output = (check.stderr or check.stdout).strip()
        lowered = output.lower()
        broken_command = (
            check.exit_code in {127, 9009, -1}
            or "is not recognized as an internal or external command" in lowered
            or "command not found" in lowered
            or "timed out" in lowered
        )
        if broken_command:
            return None
        tail = output[-1200:]
        return ReviewDecision(
            approved=False,
            feedback=(
                f"Automated check '{check.command}' FAILED (exit {check.exit_code}). "
                f"Output:\n{tail}"
            ),
            next_steps=[
                "Read the failure output above and find the root cause.",
                f"Fix the code inside {task.owned_paths}, run the check yourself, then re-submit.",
            ],
        )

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

        host_os = "Windows (cmd.exe)" if os.name == "nt" else os.name
        prompt = (
            f"TASK: {task.title} ({task.id})\n"
            f"HOST_OS: {host_os}\n"
            f"ASSIGNED STAFF ROLE: {task.assigned_role_id}\n"
            f"CURRENT verify_command: {task.verify_command or '(none)'}\n"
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
            "workspace_dir": self.workspace_dir or str(workspace.root),
            "task": task.model_dump(mode="json"),
            "verification": task.verification.model_dump(mode="json") if task.verification else None,
            "files_changed": [c.model_dump(mode="json") for c in task.files_changed],
        }
        try:
            raw = self.review_provider.complete_json(LEADER_REVIEW_SYSTEM, prompt, context=ctx)
        except BudgetExceeded:
            raise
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
        raw_updated_cmd = raw.get("updated_verify_command")
        updated_cmd = str(raw_updated_cmd).strip() if raw_updated_cmd is not None else None
        if not approved and not next_steps:
            next_steps = [
                f"Review Leader comment for '{task.title}' and fix issues inside {task.owned_paths}.",
            ]
        return ReviewDecision(
            approved=approved,
            feedback=feedback,
            next_steps=next_steps,
            updated_verify_command=updated_cmd,
        )

    def audit_goal(
        self,
        goal: str,
        tasks: list[AgentTask],
        final_check_error: str = "",
        target_alignment: int = 99,
    ) -> dict[str, Any]:
        """Run a final Leader audit checking all Staff deliverables against human goal alignment."""
        summary_rows = [
            {
                "id": t.id,
                "title": t.title,
                "assigned_role_id": t.assigned_role_id,
                "status": t.status.value,
                "files_changed": [c.path for c in t.files_changed],
                "verification_passed": t.verification.passed if t.verification else None,
                # Read-only tasks (no files changed) deliver their result in the notes: show all of it.
                "staff_notes": t.staff_notes[: (600 if t.files_changed else 4000)],
            }
            for t in tasks
        ]
        prompt = (
            f"ORIGINAL GOAL:\n{goal}\n\n"
            f"REQUIRED ALIGNMENT SCORE: {target_alignment}%\n"
            + (f"FINAL VERIFICATION FAILURE:\n{final_check_error}\n\n" if final_check_error else "")
            + f"ALL STAFF DELIVERABLES ({len(tasks)} tasks):\n"
            + f"{json.dumps(summary_rows, indent=2)}\n"
        )
        ctx: dict[str, Any] = {
            "phase": "leader_final_audit",
            "workspace_dir": self.workspace_dir,
            "goal": goal,
            "tasks": summary_rows,
            "final_check_error": final_check_error,
            "target_alignment": target_alignment,
        }
        raw = self.provider.complete_json(LEADER_FINAL_AUDIT_SYSTEM, prompt, context=ctx)
        raw_score = raw.get("alignment_score")
        try:
            score = int(raw_score) if raw_score is not None else (40 if final_check_error else 99)
        except (TypeError, ValueError):
            score = 40 if final_check_error else 99
        score = max(0, min(100, score))

        raw_missing = raw.get("missing_requirements", [])
        missing = (
            [str(m).strip() for m in raw_missing if str(m).strip()]
            if isinstance(raw_missing, list)
            else []
        )
        approved = (
            bool(raw.get("approved", True))
            and not bool(final_check_error)
            and score >= target_alignment
            and len(missing) == 0
        )
        fix_instructions = str(raw.get("fix_instructions") or "").strip()
        if not approved and not fix_instructions:
            if missing:
                fix_instructions = "Complete missing requirements: " + "; ".join(missing)
            elif final_check_error:
                fix_instructions = final_check_error
            else:
                fix_instructions = f"Raise implementation quality & test accuracy from {score}% to {target_alignment}%+."

        return {
            "approved": approved,
            "alignment_score": score,
            "missing_requirements": missing,
            "summary": str(raw.get("summary") or final_check_error or "Leader completed cross-staff audit."),
            "fix_task_id": str(raw.get("fix_task_id") or ""),
            "fix_instructions": fix_instructions,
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
            "workspace_dir": str(workspace.root),
            "project_object": project_obj,
            "current_staff": [s.model_dump(mode="json") for s in self.team.staff],
        }
        raw = self.provider.complete_json(LEADER_LEARN_ROLES_SYSTEM, prompt, context=ctx)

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
            role = _sanitize_staff_role(item, f"staff_{idx}", self.team, claimed_patterns, seen_ids)
            if role is None:
                continue
            designed_roles.append(role)
            rationales[role.id] = str(item.get("rationale") or role.description)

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
