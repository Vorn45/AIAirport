"""Role performance metrics and workspace role-access scanner."""

from __future__ import annotations

import os
from pathlib import Path
import string
from typing import Any

from backend.control.conflict_guard import BoundaryViolationError, ConflictGuard
from backend.control.workspace import WorkspaceManager
from backend.models import GoalRun, TaskStatus, TeamConfig


def compute_role_performance(team: TeamConfig, runs: list[GoalRun]) -> dict[str, Any]:
    """Compute per-role KPIs across all recorded GoalRuns."""
    stats: dict[str, dict[str, Any]] = {}

    def _init_entry(role_id: str, name: str, role_type: str, provider: str, model: str) -> dict[str, Any]:
        return {
            "role_id": role_id,
            "name": name,
            "role_type": role_type,
            "provider": provider,
            "model": model,
            "tasks_assigned": 0,
            "tasks_approved": 0,
            "tasks_failed": 0,
            "first_pass_approvals": 0,
            "revision_rounds": 0,
            "boundary_violations": 0,
            "checks_passed": 0,
            "checks_failed": 0,
            "files_delivered": 0,
            "reviews_conducted": 0,
            "performance_score": 100,
        }

    stats[team.leader.id] = _init_entry(
        team.leader.id,
        team.leader.name,
        team.leader.role_type.value,
        team.leader.provider.value,
        team.leader.cli_command or team.leader.model,
    )
    for member in team.staff:
        stats[member.id] = _init_entry(
            member.id,
            member.name,
            member.role_type.value,
            member.provider.value,
            member.cli_command or member.model,
        )

    for run in runs:
        violations_by_task: dict[str, int] = {}
        for evt in run.events:
            if evt.event_type == "boundary_violation" and evt.task_id:
                violations_by_task[evt.task_id] = violations_by_task.get(evt.task_id, 0) + 1

        for task in run.tasks:
            entry = stats.get(task.assigned_role_id)
            if entry is None:
                entry = _init_entry(
                    task.assigned_role_id,
                    task.assigned_role_id,
                    "staff",
                    "unknown",
                    "",
                )
                stats[task.assigned_role_id] = entry

            entry["tasks_assigned"] += 1
            entry["files_delivered"] += len(task.files_changed)
            entry["boundary_violations"] += violations_by_task.get(task.id, 0)

            if task.attempts > 1:
                entry["revision_rounds"] += task.attempts - 1

            if task.verification and task.verification.command != "(none)":
                if task.verification.passed:
                    entry["checks_passed"] += 1
                else:
                    entry["checks_failed"] += 1

            if task.review is not None:
                stats[team.leader.id]["reviews_conducted"] += 1

            if task.status == TaskStatus.APPROVED:
                entry["tasks_approved"] += 1
                if task.attempts == 1:
                    entry["first_pass_approvals"] += 1
            elif task.status in {TaskStatus.FAILED, TaskStatus.BLOCKED, TaskStatus.REPLACED}:
                entry["tasks_failed"] += 1

    # Calculate 0-100 performance score for each role
    for role_id, item in stats.items():
        if item["role_type"] == "leader":
            total_runs = len(runs)
            completed = sum(1 for r in runs if r.status.value == "completed")
            item["performance_score"] = (
                round((completed / total_runs) * 100) if total_runs > 0 else 100
            )
            continue

        assigned = item["tasks_assigned"]
        if assigned == 0:
            item["performance_score"] = 100
            continue
        approval_ratio = item["tasks_approved"] / assigned
        first_pass_ratio = item["first_pass_approvals"] / assigned
        penalty = (item["boundary_violations"] * 12) + (item["revision_rounds"] * 5)
        raw_score = (approval_ratio * 70) + (first_pass_ratio * 30) - penalty
        item["performance_score"] = max(0, min(100, round(raw_score)))

    return {
        "total_runs": len(runs),
        "completed_runs": sum(1 for r in runs if r.status.value == "completed"),
        "roles": list(stats.values()),
    }


def detect_project_stack(root: Path, files: list[str]) -> list[str]:
    """Detect languages and frameworks present in a project directory."""
    if not root.exists():
        return []
    stack: list[str] = []
    if (root / ".git").exists():
        stack.append("Git")
    if (root / "pom.xml").exists() or (root / "build.gradle").exists() or (
        root / "build.gradle.kts"
    ).exists() or any(f.endswith((".java", ".kt")) for f in files):
        stack.append("Java/Kotlin")
    if (root / "tsconfig.json").exists() or any(f.endswith((".ts", ".tsx")) for f in files):
        stack.append("TypeScript")
    if (root / "package.json").exists() or any(
        f.endswith((".js", ".jsx", ".vue", ".svelte")) for f in files
    ):
        stack.append("Node/JS")
    if (root / "go.mod").exists() or any(f.endswith(".go") for f in files):
        stack.append("Go")
    if any(f.endswith((".csproj", ".sln", ".cs")) for f in files):
        stack.append("C#/.NET")
    if (root / "composer.json").exists() or any(f.endswith(".php") for f in files):
        stack.append("PHP")
    if (root / "Cargo.toml").exists() or any(f.endswith(".rs") for f in files):
        stack.append("Rust")
    if (root / "pyproject.toml").exists() or (root / "requirements.txt").exists() or any(
        f.endswith(".py") for f in files
    ):
        stack.append("Python")
    return stack


def inspect_project_workspace(workspace_dir: str | Path, team: TeamConfig) -> dict[str, Any]:
    """Scan an existing project folder and map each file to its owning Staff role."""
    root = Path(workspace_dir).resolve()
    exists = root.exists()
    guard = ConflictGuard()
    ws = WorkspaceManager(root, guard) if exists else None
    files = ws.list_files(limit=250) if ws else []

    mapped_files: list[dict[str, Any]] = []
    role_counts: dict[str, int] = {s.id: 0 for s in team.staff}
    unowned_count = 0

    for rel in files:
        owners: list[str] = []
        for staff in team.staff:
            try:
                guard.check_role_allows(staff, rel)
                owners.append(staff.id)
                role_counts[staff.id] += 1
            except BoundaryViolationError:
                continue
        if not owners:
            unowned_count += 1
        mapped_files.append({"path": rel, "allowed_roles": owners})

    stack_hints = detect_project_stack(root, files) if exists else []

    return {
        "workspace_dir": str(root),
        "exists": exists,
        "file_count": len(files),
        "stack": stack_hints,
        "role_file_counts": role_counts,
        "unowned_files": unowned_count,
        "files": mapped_files[:120],
    }


def _list_roots() -> list[dict[str, Any]]:
    """Return available filesystem roots (Windows drives or '/')."""
    entries: list[dict[str, Any]] = []
    if os.name == "nt":
        drives = (
            os.listdrives()
            if hasattr(os, "listdrives")
            else [f"{d}:\\" for d in string.ascii_uppercase if Path(f"{d}:\\").exists()]
        )
        for drv in drives:
            entries.append({"name": drv, "path": drv, "is_git": False})
    else:
        entries.append({"name": "/", "path": "/", "is_git": False})
    return entries


def browse_computer_folders(path: str = "", default_workspace: str | Path = ".") -> dict[str, Any]:
    """Browse directories on the host computer for choosing an existing project."""
    home = Path.home()
    shortcuts = [
        {"name": "Current Workspace", "path": str(Path(default_workspace).resolve())},
        {"name": "User Home", "path": str(home)},
    ]
    for sub in ("Desktop", "Documents", "Projects"):
        candidate = home / sub
        if candidate.exists():
            shortcuts.append({"name": sub, "path": str(candidate)})

    cleaned = path.strip()
    if not cleaned:
        return {
            "current_path": "",
            "parent_path": "",
            "shortcuts": shortcuts,
            "directories": _list_roots(),
        }

    target = Path(cleaned).resolve()
    if not target.exists() or not target.is_dir():
        return {
            "current_path": "",
            "parent_path": "",
            "shortcuts": shortcuts,
            "directories": _list_roots(),
            "error": f"Folder not found: {cleaned}",
        }

    parent = str(target.parent) if target.parent != target else ""
    dirs: list[dict[str, Any]] = []
    try:
        for child in sorted(target.iterdir(), key=lambda p: p.name.lower()):
            if not child.is_dir():
                continue
            if child.name.startswith("$") or child.name in {
                "System Volume Information",
                "$RECYCLE.BIN",
                "node_modules",
                "__pycache__",
                ".git",
                ".venv",
            }:
                continue
            dirs.append(
                {
                    "name": child.name,
                    "path": str(child),
                    "is_git": (child / ".git").exists(),
                }
            )
            if len(dirs) >= 200:
                break
    except PermissionError:
        pass

    return {
        "current_path": str(target),
        "parent_path": parent,
        "shortcuts": shortcuts,
        "directories": dirs,
    }
