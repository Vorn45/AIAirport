"""Tests for ConflictGuard role separation, path boundary enforcement, and exclusive locks."""

import pytest

from backend.control.conflict_guard import (
    BoundaryViolationError,
    ConflictGuard,
    LockConflictError,
    patterns_overlap,
)
from backend.control.workspace import WorkspaceManager
from backend.models import AgentRole, RoleType


def _backend_role() -> AgentRole:
    return AgentRole(
        id="backend_dev",
        name="Backend Engineer",
        role_type=RoleType.STAFF,
        allowed_paths=["app/**", "backend/**"],
        denied_paths=["frontend/**", "tests/**"],
        can_write_files=True,
    )


def _frontend_role() -> AgentRole:
    return AgentRole(
        id="frontend_dev",
        name="Frontend Engineer",
        role_type=RoleType.STAFF,
        allowed_paths=["frontend/**"],
        denied_paths=["backend/**"],
        can_write_files=True,
    )


def test_patterns_overlap_detects_conflicts():
    assert patterns_overlap("app/**", "app/core.py")
    assert patterns_overlap("app/core.py", "app/**")
    assert patterns_overlap("app/a.py", "app/a.py")
    assert not patterns_overlap("app/**", "frontend/**")
    assert not patterns_overlap("app/a.py", "app/b.py")


def test_lock_conflict_between_two_tasks():
    guard = ConflictGuard()
    role = _backend_role()
    guard.acquire_locks("task-1", role, ["app/core.py"])

    with pytest.raises(LockConflictError):
        guard.acquire_locks("task-2", role, ["app/**"])

    guard.release_locks("task-1")
    locks = guard.acquire_locks("task-2", role, ["app/**"])
    assert len(locks) == 1


def test_role_boundary_blocks_cross_role_write(tmp_path):
    guard = ConflictGuard()
    ws = WorkspaceManager(tmp_path, guard)
    backend = _backend_role()
    frontend = _frontend_role()

    guard.acquire_locks("task-be", backend, ["app/core.py"])

    # Backend tries to write into frontend/ -> must be blocked
    with pytest.raises(BoundaryViolationError):
        ws.apply_changes(
            "task-be",
            backend,
            ["app/core.py"],
            [{"path": "frontend/index.html", "action": "write", "content": "<html/>"}],
        )

    # Path traversal must be blocked
    with pytest.raises(BoundaryViolationError):
        ws.apply_changes(
            "task-be",
            backend,
            ["app/core.py"],
            [{"path": "../escape.py", "action": "write", "content": "bad"}],
        )

    # Leader/read-only role cannot write files
    leader = AgentRole(
        id="leader",
        name="Leader",
        role_type=RoleType.LEADER,
        allowed_paths=["**"],
        can_write_files=False,
    )
    with pytest.raises(BoundaryViolationError):
        guard.acquire_locks("task-lead", leader, ["app/core.py"])

    # Frontend works fine inside its own boundary
    guard.acquire_locks("task-fe", frontend, ["frontend/index.html"])
    applied = ws.apply_changes(
        "task-fe",
        frontend,
        ["frontend/index.html"],
        [{"path": "frontend/index.html", "action": "write", "content": "<h1>OK</h1>"}],
    )
    assert len(applied) == 1
    assert (tmp_path / "frontend" / "index.html").read_text(encoding="utf-8") == "<h1>OK</h1>"


def test_default_team_supports_java_js_and_go(tmp_path):
    from backend.agents.roles import default_team_config
    from backend.control.metrics import detect_project_stack

    team = default_team_config()
    guard = ConflictGuard()
    be = team.get_role("backend_dev")
    fe = team.get_role("frontend_dev")
    qa = team.get_role("qa_engineer")
    assert be and fe and qa

    guard.check_role_allows(be, "src/main/java/com/app/Controller.java")
    guard.check_role_allows(be, "server.js")
    guard.check_role_allows(be, "cmd/api/main.go")
    guard.check_role_allows(fe, "src/components/Navbar.vue")
    guard.check_role_allows(qa, "src/test/java/com/app/ControllerTest.java")

    (tmp_path / "pom.xml").write_text("<project/>", encoding="utf-8")
    (tmp_path / "package.json").write_text("{}", encoding="utf-8")
    stack = detect_project_stack(tmp_path, ["src/main/java/App.java", "src/App.tsx"])
    assert "Java/Kotlin" in stack
    assert "TypeScript" in stack
    assert "Node/JS" in stack
