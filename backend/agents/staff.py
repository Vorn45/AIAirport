"""Staff Agent: executes one scoped task using read/search/patch/write skills under ConflictGuard."""

from __future__ import annotations

import fnmatch
import json
from typing import Any, Callable

from backend.control.skills import build_project_object, run_read_skill
from backend.control.workspace import WorkspaceManager
from backend.models import AgentRole, AgentTask, AttachmentRef, FileChange, VerificationCheck
from backend.providers import create_provider


STAFF_EXECUTE_SYSTEM = """You are a specialized Staff Engineer working under a Tech Lead inside a shared project zone.
You have strict role boundaries and exclusive file locks.

CRITICAL RULES:
1. You may ONLY modify files matching your `owned_paths` AND your role's `allowed_paths`.
2. Check `OWNED FILE PREVIEWS` and `PROJECT OBJECT` first! If the file contents you need are ALREADY shown there (or you are creating a new file), do NOT waste turns calling `analyze_project` or `read_file` — return `"action": "submit"` immediately on turn 1! Only call `read_files` / `search_code` / `read_file` for files NOT already shown in `OWNED FILE PREVIEWS`.
3. For large existing files, prefer `"action": "patch"` with exact `target` and `replacement` strings instead of rewriting the whole file.
4. For new or small files, use `"action": "write"` with full `content`.
5. When `run_command` is enabled, test/compile your changes yourself before submitting!

ON EACH TURN, RETURN ONE JSON OBJECT:
Option A — Use a skill first (you can do this up to several turns before submitting):
  {"action": "analyze_project"}
  {"action": "list_files", "prefix": "optional/folder"}
  {"action": "search_code", "query": "symbol_or_text", "prefix": "optional/folder"}
  {"action": "read_file", "path": "relative/path.ext", "start_line": 1, "end_line": 150}
  {"action": "read_files", "paths": ["a/one.ext", "b/two.ext"]}   <- up to 5 files in ONE turn (preferred, much faster)
  {"action": "run_command", "command": "shell command to run/test code inside workspace"}

Option B — Submit your file changes:
{
  "action": "submit",
  "notes": "short summary of what you implemented",
  "operations": [
    {
      "path": "relative/path/from/owned_paths",
      "action": "patch",
      "target": "exact existing lines to replace",
      "replacement": "new replacement lines",
      "summary": "why this patch was applied"
    },
    {
      "path": "relative/new_file.ext",
      "action": "write",
      "content": "full file text",
      "summary": "why this file was created"
    }
  ]
}"""


SkillEventHook = Callable[[str, str], None]

KEEP_FULL_RECENT = 2  # most recent observations are always sent in full
OLD_OBSERVATION_CHARS = 700


def _is_owned(path: str, owned_paths: list[str]) -> bool:
    norm = path.replace("\\", "/").lstrip("./")
    return any(
        fnmatch.fnmatch(norm, pat) or norm.startswith(pat.rstrip("*").rstrip("/") + "/") or norm == pat
        for pat in owned_paths
    )


def compact_history(history: list[dict[str, Any]], owned_paths: list[str]) -> list[dict[str, Any]]:
    """Shrink older skill observations so each step doesn't re-send everything it ever read.

    Recent observations and reads of files this task owns (needed for exact-match patches) stay
    in full; project dumps, listings, searches and old command output are cut down.
    """
    compacted: list[dict[str, Any]] = []
    cutoff = len(history) - KEEP_FULL_RECENT
    for idx, entry in enumerate(history):
        call, result = entry["call"], entry["result"]
        action = str(call.get("action", ""))
        if action == "analyze_project" and isinstance(result.get("project_object"), dict):
            obj = result["project_object"]
            result = {
                "skill": "analyze_project",
                "stack": obj.get("stack"),
                "file_count": obj.get("file_count"),
                "manifests": list((obj.get("manifests") or {}).keys()),
                "note": "full project object omitted: see PROJECT OBJECT in the prompt",
            }
        elif idx < cutoff:
            if action == "read_file":
                keep = _is_owned(str(call.get("path", "")), owned_paths)
            elif action == "read_files":
                keep = any(_is_owned(str(p), owned_paths) for p in call.get("paths") or [])
            else:
                keep = False
            if not keep:
                text = json.dumps(result)
                if len(text) > OLD_OBSERVATION_CHARS:
                    result = {
                        "truncated": text[:OLD_OBSERVATION_CHARS],
                        "note": "older observation truncated; repeat the call if you need it again",
                    }
        compacted.append({"call": call, "result": result})
    return compacted


class StaffAgent:
    """Executes a single AgentTask within the workspace under ConflictGuard enforcement."""

    def __init__(self, role: AgentRole, usage: Any = None) -> None:
        self.role = role
        self.provider = create_provider(role, usage)

    def execute_task(
        self,
        goal: str,
        task: AgentTask,
        workspace: WorkspaceManager,
        previous_feedback: str = "",
        max_skill_steps: int = 6,
        on_skill: SkillEventHook | None = None,
        attachments: list[AttachmentRef] | None = None,
        cancel_check: Callable[[], None] | None = None,
        known_good_paths: list[str] | None = None,
        project_obj: dict[str, Any] | None = None,
        workspace_files: list[str] | None = None,
    ) -> tuple[str, list[FileChange]]:
        """Run optional read/search skill steps, then apply patch/write operations through ConflictGuard."""
        existing_files = workspace_files if workspace_files is not None else workspace.list_files(limit=300)
        history: list[dict[str, Any]] = []

        # Provide compact initial preview of files directly inside owned_paths
        initial_owned_previews: dict[str, str] = {}
        for rel in existing_files:
            if len(initial_owned_previews) >= 6:
                break
            if any(rel.startswith(p.rstrip("*").rstrip("/")) for p in task.owned_paths):
                try:
                    initial_owned_previews[rel] = workspace.read_file(rel, max_chars=2500)
                except OSError:
                    continue

        attached_block = ""
        if attachments:
            att_list = [
                {
                    "filename": a.filename,
                    "content_type": a.content_type,
                    "text_preview": a.text_preview[:5000] if a.text_preview else "<attached image/file — inspect visually if image/*>",
                }
                for a in attachments
            ]
            attached_block = f"\nATTACHED REFERENCE FILES:\n{json.dumps(att_list, indent=2)}\n"

        project_obj = project_obj if project_obj is not None else build_project_object(workspace)
        base_prompt = (
            f"OVERALL GOAL:\n{goal}\n\n"
            f"PROJECT OBJECT: stack={json.dumps(project_obj.get('stack', []))}, symbols={json.dumps(project_obj.get('symbols', {}))[:4000]}\n"
            f"YOUR ROLE: {self.role.name} ({self.role.id})\n"
            f"ENABLED SKILLS: {json.dumps(self.role.skills)}\n"
            f"ROLE BOUNDARY (allowed_paths): {json.dumps(self.role.allowed_paths)}\n"
            f"TASK ID: {task.id}\n"
            f"TASK TITLE: {task.title}\n"
            f"TASK DESCRIPTION: {task.description}\n"
            f"OWNED PATHS (you may ONLY modify these): {json.dumps(task.owned_paths)}\n"
            f"ACCEPTANCE CRITERIA: {json.dumps(task.acceptance_criteria)}\n"
            f"WORKSPACE FILE TREE ({len(existing_files)} files): {json.dumps(existing_files[:120])}\n"
            f"OWNED FILE PREVIEWS:\n{json.dumps(initial_owned_previews, indent=2)}\n"
            f"{attached_block}"
        )
        if known_good_paths:
            base_prompt += (
                "\nALREADY REVIEWED & APPROVED, UNCHANGED SINCE (do not re-read or rewrite unless your task "
                f"requires it): {json.dumps(known_good_paths)}\n"
            )
        if previous_feedback:
            base_prompt += (
                f"\nLEADER COMMENT & NEXT ACTION POINTS FOR {self.role.id} "
                f"(you MUST address every point below):\n{previous_feedback}\n"
            )

        ctx: dict[str, Any] = {
            "phase": "staff_execute",
            "workspace_dir": str(workspace.root),
            "goal": goal,
            "role": self.role.model_dump(mode="json"),
            "task": task.model_dump(mode="json"),
            "attempt": task.attempts,
            "feedback": previous_feedback,
            "workspace_files": existing_files,
            "attachments": [a.model_dump(mode="json") for a in (attachments or [])],
        }

        steps = max(1, max_skill_steps)
        raw: dict[str, Any] = {}
        for step in range(steps):
            if cancel_check:
                cancel_check()  # raises RunCancelled between model calls
            prompt = base_prompt
            if history:
                prompt += (
                    "\nSKILL OBSERVATIONS SO FAR:\n"
                    f"{json.dumps(compact_history(history, task.owned_paths), indent=1)}\n"
                )
            if step == steps - 1:
                prompt += "\nFINAL STEP: You MUST now return action='submit' with your operations."

            raw = self.provider.complete_json(STAFF_EXECUTE_SYSTEM, prompt, context=ctx)
            action = str(raw.get("action", "submit")).lower()
            if action in {
                "analyze_project",
                "read_file",
                "read_files",
                "search_code",
                "list_files",
                "run_command",
            } and "operations" not in raw:
                observation = run_read_skill(self.role, workspace, raw)
                history.append({"call": raw, "result": observation})
                if action == "run_command" and "check" in observation:
                    check = VerificationCheck.model_validate(observation["check"])
                    task.command_logs.append(check)
                    if on_skill:
                        on_skill(
                            action,
                            f"run_command('{check.command}') -> exit {check.exit_code}",
                        )
                elif on_skill:
                    target_desc = (
                        raw.get("path")
                        or ", ".join(map(str, raw.get("paths") or []))
                        or raw.get("query")
                        or raw.get("prefix")
                        or "*"
                    )
                    on_skill(action, f"{action}({target_desc})")
                continue
            break

        notes = str(raw.get("notes", ""))
        operations = raw.get("operations", [])
        if not isinstance(operations, list):
            raise ValueError("Staff agent response 'operations' must be a list.")

        for op in operations:
            op_action = str(op.get("action", "write")).lower()
            if op_action == "patch" and "patch_file" not in self.role.skills:
                raise PermissionError(f"Role '{self.role.id}' does not have 'patch_file' skill enabled.")
            if op_action == "write" and "write_file" not in self.role.skills:
                raise PermissionError(f"Role '{self.role.id}' does not have 'write_file' skill enabled.")

        applied = workspace.apply_changes(
            task_id=task.id,
            role=self.role,
            owned_paths=task.owned_paths,
            operations=operations,
        )
        return notes, applied
