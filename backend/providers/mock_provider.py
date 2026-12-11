"""Deterministic Mock provider for offline demos, testing, and dry runs."""

from __future__ import annotations

from typing import Any

from backend.providers.base import LLMProvider


class MockProvider(LLMProvider):
    """Simulates realistic Leader planning, Staff execution, and Leader review without API keys."""

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ctx = context or {}
        phase = ctx.get("phase", "")
        if phase == "leader_understand":
            return self._mock_understand(ctx)
        if phase == "leader_plan":
            return self._mock_plan(ctx)
        if phase == "staff_execute":
            return self._mock_execute(ctx)
        if phase == "leader_review":
            return self._mock_review(ctx)
        if phase == "leader_final_audit":
            return self._mock_final_audit(ctx)
        if phase == "leader_learn_roles":
            return self._mock_learn_roles(ctx)
        if phase == "staff_meeting":
            role_id = ctx.get("role_id", "staff")
            return {
                "can_help": True,
                "root_cause": "Task scope is too large for one report.",
                "offer": f"{role_id} can take one small checkpoint.",
                "paths": [],
            }
        if phase == "leader_recover":
            return self._mock_recover(ctx)
        if phase == "memory_digest":
            proj = ctx.get("project_object") or {}
            return {"digest": f"Mock memory: {proj.get('file_count', 0)} files, stack {proj.get('stack', [])}."}
        return {"ok": True, "note": "Mock response"}

    def _mock_understand(self, ctx: dict[str, Any]) -> dict[str, Any]:
        goal = str(ctx.get("goal", "")).strip()
        proj = ctx.get("project_object") or {}
        stack = proj.get("stack") or ["General"]
        file_count = proj.get("file_count", 0)
        words = [w for w in goal.split() if len(w) > 1]
        is_clear = len(words) >= 3
        questions = (
            []
            if is_clear
            else [
                "Which specific feature or file should we update or create?",
                "Which language/framework or test command should we target?",
            ]
        )
        return {
            "project_purpose": f"Workspace ({file_count} files) using {', '.join(stack)}.",
            "goal_understanding": f"Goal '{goal}' mapped against {', '.join(stack)} project structure.",
            "is_clear": is_clear,
            "questions": questions,
        }

    def _mock_plan(self, ctx: dict[str, Any]) -> dict[str, Any]:
        goal = str(ctx.get("goal", "Build module"))
        staff_ids = {s["id"] for s in ctx.get("staff", [])}
        tasks: list[dict[str, Any]] = []

        if "backend_dev" in staff_ids:
            tasks.append(
                {
                    "id": "task-backend",
                    "title": "Implement core backend module",
                    "description": f"Build the core backend logic for goal: {goal}",
                    "assigned_role_id": "backend_dev",
                    "owned_paths": ["app/core.py", "app/__init__.py"],
                    "acceptance_criteria": [
                        "Core module exposes clean functions",
                        "No syntax errors",
                    ],
                    "verify_command": "python -m py_compile app/core.py",
                    "depends_on": [],
                }
            )

        if "frontend_dev" in staff_ids:
            tasks.append(
                {
                    "id": "task-frontend",
                    "title": "Build frontend status page",
                    "description": f"Create lightweight HTML view for goal: {goal}",
                    "assigned_role_id": "frontend_dev",
                    "owned_paths": ["frontend/status.html"],
                    "acceptance_criteria": ["Valid HTML page rendered"],
                    "verify_command": "",
                    "depends_on": [],
                }
            )

        if "qa_engineer" in staff_ids:
            deps = ["task-backend"] if "backend_dev" in staff_ids else []
            tasks.append(
                {
                    "id": "task-qa",
                    "title": "Write and run automated tests",
                    "description": f"Create unit tests verifying goal: {goal}",
                    "assigned_role_id": "qa_engineer",
                    "owned_paths": ["tests/test_core.py"],
                    "acceptance_criteria": ["All unit tests pass"],
                    "verify_command": "pytest -q tests/test_core.py",
                    "depends_on": deps,
                }
            )

        if "docs_writer" in staff_ids:
            deps = ["task-backend"] if "backend_dev" in staff_ids else []
            tasks.append(
                {
                    "id": "task-docs",
                    "title": "Document solution and usage",
                    "description": f"Write concise documentation for goal: {goal}",
                    "assigned_role_id": "docs_writer",
                    "owned_paths": ["docs/OVERVIEW.md"],
                    "acceptance_criteria": ["Overview markdown created"],
                    "verify_command": "",
                    "depends_on": deps,
                }
            )

        if not tasks and ctx.get("staff"):
            first = ctx["staff"][0]
            first_path = (first.get("allowed_paths") or ["work/output.txt"])[0].replace("**", "output.txt")
            tasks.append(
                {
                    "id": "task-1",
                    "title": "Complete primary deliverable",
                    "description": goal,
                    "assigned_role_id": first["id"],
                    "owned_paths": [first_path],
                    "acceptance_criteria": ["Deliverable created cleanly"],
                    "verify_command": "",
                    "depends_on": [],
                }
            )

        return {
            "plan_summary": f"Leader decomposed goal into {len(tasks)} non-overlapping role tasks.",
            "tasks": tasks,
        }

    def _mock_recover(self, ctx: dict[str, Any]) -> dict[str, Any]:
        task = ctx.get("task", {})
        if "ENVBLOCK" in str(task.get("description", "")):
            return {"diagnosis": "Workspace is wrong.", "give_up": True, "reason": "Environmental: wrong folder."}
        owned = list(task.get("owned_paths") or ["work/output.txt"])
        keys = ctx.get("model_keys") or []
        return {
            "diagnosis": "Task too big; split into checkpoints.",
            "give_up": False,
            "new_roles": [
                {
                    "id": "recovery_helper",
                    "name": "Recovery Helper",
                    "description": "Owns the extra notes created during recovery.",
                    "allowed_paths": ["recovery_extra/**"],
                    "model": keys[0] if keys else "",
                }
            ],
            "checkpoints": [
                {
                    "id": "a",
                    "title": f"Part 1 of {task.get('title', 'task')}",
                    "description": "First small step.",
                    "assigned_role_id": task.get("assigned_role_id"),
                    "owned_paths": owned[:1],
                    "acceptance_criteria": ["File written"],
                },
                {
                    "id": "b",
                    "title": "Notes checkpoint",
                    "description": "Write the notes.",
                    "assigned_role_id": "recovery_helper",
                    "owned_paths": ["recovery_extra/NOTES.md"],
                    "acceptance_criteria": ["Notes written"],
                    "depends_on": ["a"],
                },
            ],
        }

    def _mock_execute(self, ctx: dict[str, Any]) -> dict[str, Any]:
        task = ctx.get("task", {})
        role_id = task.get("assigned_role_id", "staff")
        owned = task.get("owned_paths", [])
        goal = ctx.get("goal", "Goal")
        operations: list[dict[str, Any]] = []

        for path in owned:
            if path.endswith("__init__.py"):
                content = '"""Generated package."""\n'
            elif path == "app/core.py" or (role_id == "backend_dev" and path.endswith(".py")):
                content = (
                    f'"""Core implementation for: {goal}"""\n\n\n'
                    "def execute_goal(name: str = 'world') -> dict[str, str]:\n"
                    '    """Return structured status payload."""\n'
                    '    return {"status": "ok", "target": name}\n'
                )
            elif path.endswith(".py") and ("test" in path or role_id == "qa_engineer"):
                content = (
                    "from app.core import execute_goal\n\n\n"
                    "def test_execute_goal():\n"
                    '    res = execute_goal("agent")\n'
                    '    assert res["status"] == "ok"\n'
                    '    assert res["target"] == "agent"\n'
                )
            elif path.endswith(".html"):
                content = (
                    "<!doctype html>\n<html><head><title>Goal Status</title></head>\n"
                    f"<body><h1>{goal}</h1><p>Status: Ready</p></body></html>\n"
                )
            elif path.endswith(".md"):
                content = f"# Project Overview\n\nGoal: {goal}\n\nGenerated by `{role_id}`.\n"
            else:
                content = f"# Generated by {role_id}\nGoal: {goal}\n"

            operations.append(
                {
                    "path": path,
                    "action": "write",
                    "content": content,
                    "summary": f"Implemented {path} for {task.get('title', 'task')}",
                }
            )

        return {
            "notes": f"Completed task '{task.get('title')}' within role boundary {owned}.",
            "operations": operations,
        }

    def _mock_review(self, ctx: dict[str, Any]) -> dict[str, Any]:
        verification = ctx.get("verification") or {}
        passed = verification.get("passed", True)
        files_changed = ctx.get("files_changed", [])
        if not passed:
            return {
                "approved": False,
                "feedback": (
                    f"Verification command failed (exit {verification.get('exit_code')}): "
                    f"{verification.get('stderr') or verification.get('stdout')}"
                ),
                "next_steps": [
                    "Read the failing command error output carefully.",
                    "Fix the broken implementation inside your owned files and re-verify.",
                ],
            }
        if not files_changed:
            return {
                "approved": False,
                "feedback": "No files were changed by the staff agent.",
                "next_steps": [
                    "Create or patch at least one file inside your owned_paths.",
                ],
            }
        return {
            "approved": True,
            "feedback": "All acceptance criteria and automated checks passed cleanly.",
            "next_steps": [],
        }

    def _mock_final_audit(self, ctx: dict[str, Any]) -> dict[str, Any]:
        tasks = ctx.get("tasks", [])
        final_err = str(ctx.get("final_check_error", "")).strip()
        if final_err:
            target_id = str(tasks[-1].get("id", "")) if tasks else ""
            return {
                "approved": False,
                "alignment_score": 45,
                "missing_requirements": [final_err],
                "summary": f"Final verification needs correction: {final_err}",
                "fix_task_id": target_id,
                "fix_instructions": f"Fix the codebase so the final verification check succeeds: {final_err}",
            }
        roles = sorted({str(t.get("assigned_role_id", "")) for t in tasks if t.get("assigned_role_id")})
        return {
            "approved": True,
            "alignment_score": 99,
            "missing_requirements": [],
            "summary": f"Leader checked all {len(tasks)} staff task(s) across roles {roles} and confirmed 99% human-goal alignment.",
            "fix_task_id": "",
            "fix_instructions": "",
        }

    def _mock_learn_roles(self, ctx: dict[str, Any]) -> dict[str, Any]:
        proj = ctx.get("project_object") or {}
        files = [str(f) for f in proj.get("files_sample", [])]
        stack = [str(s) for s in proj.get("stack", [])]

        top_dirs = {f.split("/")[0] for f in files if "/" in f}
        staff: list[dict[str, Any]] = []

        backend_globs = [f"{d}/**" for d in ("backend", "server", "api", "app", "controllers", "services") if d in top_dirs]
        if backend_globs or any(f.endswith((".py", ".go", ".java", ".rs")) for f in files):
            staff.append(
                {
                    "id": "backend_dev",
                    "name": "Backend Engineer",
                    "description": f"Owns server/core application code ({', '.join(stack) or 'backend'}).",
                    "allowed_paths": backend_globs or ["app/**", "backend/**", "*.py"],
                    "denied_paths": ["frontend/**", "tests/**", "docs/**"],
                    "rationale": "Detected backend/core source files in this workspace.",
                }
            )

        frontend_globs = [f"{d}/**" for d in ("frontend", "web", "client", "ui", "public", "styles") if d in top_dirs]
        if frontend_globs or any(f.endswith((".tsx", ".ts", ".jsx", ".vue", ".html")) for f in files):
            staff.append(
                {
                    "id": "frontend_dev",
                    "name": "Frontend Engineer",
                    "description": "Owns UI views, components, and client assets.",
                    "allowed_paths": frontend_globs or ["frontend/**", "src/components/**", "*.html"],
                    "denied_paths": ["backend/**", "tests/**", "docs/**"],
                    "rationale": "Detected frontend/UI files in this project.",
                }
            )

        test_globs = [f"{d}/**" for d in ("tests", "test", "__tests__", "e2e", "spec") if d in top_dirs]
        staff.append(
            {
                "id": "qa_engineer",
                "name": "QA & Verification Engineer",
                "description": "Owns automated test suites and quality verification checks.",
                "allowed_paths": test_globs or ["tests/**", "test_*.py", "*.test.*"],
                "denied_paths": ["backend/**", "frontend/**"],
                "rationale": "Verifies deliverables with automated tests.",
            }
        )

        staff.append(
            {
                "id": "docs_writer",
                "name": "Documentation Specialist",
                "description": "Owns README and architecture documentation.",
                "allowed_paths": ["docs/**", "README.md", "*.md"],
                "denied_paths": ["backend/**", "frontend/**", "tests/**"],
                "rationale": "Keeps README and project documentation up to date.",
            }
        )

        verify_cmd = "pytest" if any("Python" in s for s in stack) else ("npm test" if any("TypeScript" in s for s in stack) else "")
        return {
            "project_purpose": f"Project with {proj.get('file_count', 0)} file(s) using {', '.join(stack) or 'multi-file layout'}.",
            "architecture_notes": f"Top folders detected: {', '.join(sorted(top_dirs)) or 'root files'}.",
            "suggested_verify_command": verify_cmd,
            "staff": staff,
        }
