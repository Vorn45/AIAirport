"""Self-recovery: when Staff reports keep getting rejected, the Leader holds a Staff meeting,
splits the work into small checkpoints, and (if nobody can do a part) creates new Staff roles.

New roles are saved to the team config and are never deleted automatically, so they stay
available for later runs.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from backend.agents.leader import DEFAULT_STAFF_SKILLS, LeaderAgent, _sanitize_staff_role
from backend.control.conflict_guard import (
    BoundaryViolationError,
    ConflictGuard,
    LockConflictError,
    patterns_overlap,
)
from backend.control.models_catalog import build_catalog
from backend.models import AgentRole, AgentTask, TaskStatus, TeamConfig
from backend.providers import create_provider

MEETING_SYSTEM = """You are a Staff engineer in a short team meeting called by the Leader because a task keeps failing review.
You can NOT read files now. Answer from the task text, the failure history and your own role.
Return ONLY JSON:
{
  "can_help": true,
  "root_cause": "your view of why the task keeps failing, max 40 words",
  "offer": "which concrete part you could take, or what is missing (a skill, folder access, a specialist), max 40 words",
  "paths": ["folders/files you could own for that part"]
}"""

RECOVER_SYSTEM = """You are the Leader (Tech Lead). A Staff task was rejected repeatedly, so you are re-planning it.
Read the failure history and the meeting notes, then choose ONE of:

A) SPLIT: break the task into 2-6 small CHECKPOINTS. Each checkpoint is one small, verifiable step with its own owner,
   its own acceptance criteria, and non-overlapping `owned_paths`. Assign each to the best-fitting existing Staff role.
B) NEW STAFF: if no existing role fits a checkpoint (missing skill or folder access), define it in `new_roles`
   (max {max_new}) and assign checkpoints to it. Pick its `model` ONLY from AVAILABLE MODELS using its exact `key`:
   a strong model for risky or logic-heavy work, a cheap model for docs, text or repetitive work.
C) GIVE UP: only if the blocker is environmental and no Staff can fix it (missing files, wrong folder, no access):
   set "give_up": true and explain in "reason".

Rules:
- Do NOT repeat the same plan that already failed. Make each checkpoint smaller and more concrete than the original.
- Checkpoint `owned_paths` must not overlap each other and must stay inside the assigned role's allowed paths.
- Keep verify_command empty unless you are sure it works on the host OS.

Return ONLY JSON:
{
  "diagnosis": "root cause in 1-2 sentences",
  "give_up": false,
  "reason": "",
  "new_roles": [
    {"id": "snake_case_id", "name": "Display Name", "description": "what it owns", "allowed_paths": ["dir/**"],
     "denied_paths": [], "skills": ["read_file", "search_code", "patch_file", "write_file"], "model": "<key from AVAILABLE MODELS>"}
  ],
  "checkpoints": [
    {"id": "cp1", "title": "short", "description": "what exactly to do", "assigned_role_id": "role id",
     "owned_paths": ["relative/path"], "acceptance_criteria": ["observable check"], "verify_command": "", "depends_on": []}
  ]
}"""


class RecoveryOutcome:
    """Result of one recovery attempt."""

    def __init__(self) -> None:
        self.gave_up = False
        self.reason = ""
        self.diagnosis = ""
        self.meeting: list[dict[str, Any]] = []
        self.checkpoints: list[AgentTask] = []
        self.new_roles: list[AgentRole] = []


def _model_keys(catalog: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    """Connected models keyed as 'group:model' so the Leader can name one unambiguously."""
    keys: dict[str, dict[str, str]] = {}
    for group in catalog:
        if not group.get("connected") or group.get("kind") == "mock":
            continue
        for m in group["models"]:
            keys[f"{group['id']}:{m['model']}"] = {
                "label": m["label"],
                "provider": m["provider"],
                "cli_command": m["cli_command"],
                "model": m["model"],
            }
    return keys


def resolve_model(choice: str, keys: dict[str, dict[str, str]], fallback: AgentRole) -> tuple[str, str, str]:
    """Map the Leader's chosen model key to (provider, cli_command, model); fall back to a known-good role."""
    picked = keys.get(str(choice or "").strip())
    if picked is None:
        return fallback.provider.value, fallback.cli_command, fallback.model
    return picked["provider"], picked["cli_command"], picked["model"]


def _compact_history(task: AgentTask) -> list[dict[str, str]]:
    return [
        {"feedback": d.feedback[:500], "next_steps": "; ".join(d.next_steps)[:300]}
        for d in task.review_history[-3:]
    ]


class RecoveryCoordinator:
    """Runs the Staff meeting and asks the Leader for a recovery plan."""

    def __init__(
        self,
        team: TeamConfig,
        leader: LeaderAgent,
        usage: Any = None,
        catalog_fn: Callable[[], list[dict[str, Any]]] | None = None,
    ) -> None:
        self.team = team
        self.leader = leader
        self.usage = usage
        self.catalog_fn = catalog_fn or (lambda: build_catalog(live_gemini=False))

    # ------------------------------------------------------------------ meeting
    def hold_meeting(self, task: AgentTask) -> list[dict[str, Any]]:
        """Ask each Staff role (in parallel, one short call each) what it thinks and what it can take."""
        roster = [
            {"id": s.id, "name": s.name, "owns": s.allowed_paths, "skills": s.skills}
            for s in self.team.staff
        ]
        brief = (
            f"FAILING TASK: {task.title}\n{task.description[:600]}\n"
            f"OWNER: {task.assigned_role_id}   PATHS: {task.owned_paths}\n"
            f"FAILURE HISTORY: {json.dumps(_compact_history(task))}\n"
            f"STAFF ROSTER: {json.dumps(roster)}\n"
        )

        def _ask(role: AgentRole) -> dict[str, Any]:
            try:
                provider = create_provider(role, self.usage)
                raw = provider.complete_json(
                    MEETING_SYSTEM,
                    brief + f"\nYOU ARE: {role.id} ({role.name}), you own {role.allowed_paths}.",
                    context={"phase": "staff_meeting", "workspace_dir": self.leader.workspace_dir, "task": task.model_dump(mode="json"), "role_id": role.id},
                )
            except Exception as exc:  # one silent Staff must not stop the meeting (but budget errors must)
                if exc.__class__.__name__ == "BudgetExceeded":
                    raise
                return {"role": role.id, "can_help": False, "root_cause": "", "offer": f"(no answer: {exc})", "paths": []}
            return {
                "role": role.id,
                "can_help": bool(raw.get("can_help", False)),
                "root_cause": str(raw.get("root_cause", ""))[:300],
                "offer": str(raw.get("offer", ""))[:300],
                "paths": [str(p) for p in (raw.get("paths") or [])][:6],
            }

        attendees = list(self.team.staff)[:6]
        if not attendees:
            return []
        with ThreadPoolExecutor(max_workers=min(4, len(attendees))) as pool:
            return list(pool.map(_ask, attendees))

    # ------------------------------------------------------------------ plan
    def plan_recovery(
        self,
        run_goal: str,
        task: AgentTask,
        other_active: list[AgentTask],
        use_meeting: bool,
    ) -> RecoveryOutcome:
        out = RecoveryOutcome()
        if use_meeting:
            out.meeting = self.hold_meeting(task)

        keys = _model_keys(self.catalog_fn())
        models_block = json.dumps(
            [{"key": k, "label": v["label"]} for k, v in keys.items()], indent=1
        )
        staff_block = json.dumps(
            [{"id": s.id, "name": s.name, "allowed_paths": s.allowed_paths, "denied_paths": s.denied_paths} for s in self.team.staff],
            indent=1,
        )
        base = (
            f"HUMAN GOAL: {run_goal}\n\n"
            f"FAILED TASK: {task.id} - {task.title}\n{task.description}\n"
            f"Owner: {task.assigned_role_id}  Paths: {task.owned_paths}\n"
            f"Acceptance criteria: {task.acceptance_criteria}\n"
            f"Staff's last report: {task.staff_notes[:700]}\n"
            f"Rejections so far: {json.dumps(_compact_history(task), indent=1)}\n\n"
            f"MEETING NOTES: {json.dumps(out.meeting, indent=1) if out.meeting else '(no meeting held)'}\n\n"
            f"EXISTING STAFF:\n{staff_block}\n\n"
            f"AVAILABLE MODELS (only these are connected):\n{models_block}\n"
        )
        system = RECOVER_SYSTEM.replace("{max_new}", str(self.team.max_auto_staff))
        ctx = {
            "phase": "leader_recover",
            "workspace_dir": self.leader.workspace_dir,
            "goal": run_goal,
            "task": task.model_dump(mode="json"),
            "staff": [s.model_dump(mode="json") for s in self.team.staff],
            "model_keys": list(keys),
            "meeting": out.meeting,
        }

        last_error = ""
        for _ in range(2):
            prompt = base + (f"\nYOUR PREVIOUS ANSWER WAS INVALID: {last_error}\nFix it.\n" if last_error else "")
            raw = self.leader.provider.complete_json(system, prompt, context=ctx)
            out.diagnosis = str(raw.get("diagnosis", ""))[:400]
            if raw.get("give_up"):
                out.gave_up = True
                out.reason = str(raw.get("reason") or out.diagnosis or "No Staff can fix this.")[:400]
                return out
            try:
                roles = self._build_new_roles(raw.get("new_roles"), task, keys)
                cps = self._build_checkpoints(raw.get("checkpoints"), task, roles, other_active)
            except (ValueError, BoundaryViolationError, LockConflictError) as exc:
                last_error = str(exc)
                continue
            out.new_roles = roles
            out.checkpoints = cps
            return out

        out.gave_up = True
        out.reason = f"Leader could not produce a valid recovery plan: {last_error}"
        return out

    # ------------------------------------------------------------------ builders
    def _build_new_roles(
        self, raw_roles: Any, task: AgentTask, keys: dict[str, dict[str, str]]
    ) -> list[AgentRole]:
        roles: list[AgentRole] = []
        if not isinstance(raw_roles, list):
            return roles
        seen = {self.team.leader.id, *(s.id for s in self.team.staff)}
        claimed: list[str] = []  # new roles only need to avoid each other: the failed task is being replaced
        fallback = self.team.get_role(task.assigned_role_id) or self.team.staff[0]
        for idx, item in enumerate(raw_roles[: self.team.max_auto_staff], start=1):
            if not isinstance(item, dict):
                continue
            safe_id = re.sub(r"[^a-z0-9_]", "_", f"aux_{task.id}_{idx}".lower())
            role = _sanitize_staff_role(item, safe_id, self.team, claimed, seen)
            if role is None:
                continue
            provider, cli, model = resolve_model(str(item.get("model", "")), keys, fallback)
            role = role.model_copy(
                update={
                    "provider": type(role.provider)(provider),
                    "cli_command": cli,
                    "model": model,
                    "auto_created": True,
                    "created_reason": f"Created by the Leader after '{task.title}' failed review repeatedly.",
                    "skills": [s for s in role.skills if s in DEFAULT_STAFF_SKILLS] or list(DEFAULT_STAFF_SKILLS),
                }
            )
            roles.append(role)
        return roles

    def _build_checkpoints(
        self,
        raw_cps: Any,
        task: AgentTask,
        new_roles: list[AgentRole],
        other_active: list[AgentTask],
    ) -> list[AgentTask]:
        if not isinstance(raw_cps, list) or not raw_cps:
            raise ValueError("'checkpoints' must be a non-empty list.")
        # Resolve roles against existing staff plus the roles proposed in this very answer.
        probe_team = self.team.model_copy(update={"staff": [*self.team.staff, *new_roles]})
        id_map = {str(c.get("id") or f"cp{i}"): f"{task.id}-cp{i}" for i, c in enumerate(raw_cps[:6], start=1) if isinstance(c, dict)}
        cps: list[AgentTask] = []
        for i, item in enumerate(raw_cps[:6], start=1):
            if not isinstance(item, dict):
                continue
            deps = [id_map[d] for d in (str(x) for x in item.get("depends_on", [])) if d in id_map]
            cps.append(
                AgentTask(
                    id=f"{task.id}-cp{i}",
                    goal_id=task.goal_id,
                    title=str(item.get("title") or f"Checkpoint {i}")[:120],
                    description=str(item.get("description") or task.description),
                    assigned_role_id=str(item.get("assigned_role_id") or ""),
                    owned_paths=[str(p) for p in item.get("owned_paths", [])],
                    acceptance_criteria=[str(c) for c in item.get("acceptance_criteria", [])],
                    verify_command=str(item.get("verify_command") or ""),
                    depends_on=[*task.depends_on, *deps],
                    max_attempts=task.max_attempts,
                    recovery_depth=task.recovery_depth + 1,
                    parent_task_id=task.id,
                )
            )
        if not cps:
            raise ValueError("No valid checkpoints.")

        guard = ConflictGuard()
        for cp in cps:
            role = probe_team.get_role(cp.assigned_role_id)
            if role is None or role.id == probe_team.leader.id:
                raise BoundaryViolationError(f"Checkpoint '{cp.title}' assigned to unknown role '{cp.assigned_role_id}'.")
            if not cp.owned_paths:
                raise ValueError(f"Checkpoint '{cp.title}' has no owned_paths.")
            guard.acquire_locks(cp.id, role, cp.owned_paths)  # raises on boundary breach or overlap
        for a_idx, a in enumerate(cps):
            for b in cps[a_idx + 1 :]:
                for pa in a.owned_paths:
                    for pb in b.owned_paths:
                        if patterns_overlap(pa, pb):
                            raise LockConflictError(f"'{a.id}' ({pa}) overlaps '{b.id}' ({pb}).")
        live = [t for t in other_active if t.id != task.id and t.status not in {TaskStatus.APPROVED, TaskStatus.REPLACED, TaskStatus.FAILED}]
        for cp in cps:
            for other in live:
                for pa in cp.owned_paths:
                    for pb in other.owned_paths:
                        if patterns_overlap(pa, pb):
                            raise LockConflictError(f"'{cp.id}' ({pa}) overlaps running task '{other.id}' ({pb}).")
        return cps
