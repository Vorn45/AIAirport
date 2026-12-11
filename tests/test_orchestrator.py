"""End-to-end tests for Leader planning, Staff execution, checks, and revision loops."""

import subprocess
import sys

from backend.agents.orchestrator import Orchestrator
from backend.agents.roles import default_team_config
from backend.agents.staff import StaffAgent
from backend.control.conflict_guard import ConflictGuard
from backend.control.store import StateStore
from backend.control.workspace import WorkspaceManager
from backend.models import AgentTask, GoalStatus, TaskStatus
from backend.providers.cli_provider import CLIProvider, detect_installed_clis


def test_full_leader_staff_mock_run(tmp_path):
    ws_dir = tmp_path / "workspace"
    state_dir = tmp_path / "state"
    team = default_team_config()
    store = StateStore(state_dir)
    orch = Orchestrator(team=team, store=store)

    run = orch.create_run(
        goal="Build core module, UI status page, unit tests, and docs",
        workspace_dir=ws_dir,
    )
    finished = orch.execute_run(run)

    assert finished.status == GoalStatus.COMPLETED
    assert len(finished.tasks) == 4
    assert all(t.status == TaskStatus.APPROVED for t in finished.tasks)
    assert "run_command" in team.leader.skills
    assert any(e.event_type == "leader_final_audit" for e in finished.events)
    assert (ws_dir / "app" / "core.py").exists()
    assert (ws_dir / "frontend" / "status.html").exists()
    assert (ws_dir / "tests" / "test_core.py").exists()
    assert (ws_dir / "docs" / "OVERVIEW.md").exists()

    # All locks must be released when execution finishes
    assert orch.guard.active_locks == []
    assert store.load_locks() == []


def test_plan_only_creates_non_overlapping_tasks(tmp_path):
    ws_dir = tmp_path / "workspace"
    state_dir = tmp_path / "state"
    team = default_team_config()
    store = StateStore(state_dir)
    orch = Orchestrator(team=team, store=store)

    run = orch.create_run(goal="Create microservice", workspace_dir=ws_dir)
    planned = orch.plan_only(run)

    assert planned.status == GoalStatus.PLANNING
    assert len(planned.tasks) >= 1
    assert not (ws_dir / "app" / "core.py").exists()


def test_cli_provider_executes_subprocess_and_parses_json():
    detected = detect_installed_clis()
    assert "git" in detected
    assert "agy" in detected

    agy_cmd, use_shell, send_stdin = CLIProvider(
        model="gemini-4-hydrogen-low", cli_command="agy"
    )._build_command("hello world")
    assert use_shell is False
    assert send_stdin is False
    assert agy_cmd[0] == "agy"
    assert "--model" in agy_cmd and "gemini-4-hydrogen-low" in agy_cmd
    assert "-p=hello world" in agy_cmd

    cmd = f'"{sys.executable}" -c "import json; print(json.dumps({{\'ok\': True, \'agent\': \'cli\'}}))"'
    provider = CLIProvider(model="custom", cli_command=cmd)
    out = provider.complete_json("sys", "user")
    assert out == {"ok": True, "agent": "cli"}


def test_git_worktree_isolation_and_merge(tmp_path):
    ws_dir = tmp_path / "git_ws"
    ws_dir.mkdir()
    subprocess.run(["git", "init"], cwd=ws_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=ws_dir, check=True)
    subprocess.run(["git", "config", "user.email", "test@local"], cwd=ws_dir, check=True)
    (ws_dir / "README.md").write_text("# Init\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=ws_dir, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=ws_dir, check=True, capture_output=True)

    team = default_team_config()
    team.use_git_worktrees = True
    store = StateStore(tmp_path / "state")
    orch = Orchestrator(team=team, store=store)

    run = orch.create_run(goal="Add core module and tests", workspace_dir=ws_dir)
    finished = orch.execute_run(run)

    assert finished.status == GoalStatus.COMPLETED
    assert all(t.status == TaskStatus.APPROVED for t in finished.tasks)
    assert all(t.worktree_branch.startswith("agentctl/") for t in finished.tasks)
    assert any(t.diff_patch for t in finished.tasks)
    assert (ws_dir / "app" / "core.py").exists()
    assert (ws_dir / "tests" / "test_core.py").exists()
    # Temporary worktrees cleaned up after merge
    assert not any((ws_dir / ".agentctl_worktrees").glob("*"))


def test_staff_read_search_and_patch_skill_loop(tmp_path):
    ws_dir = tmp_path / "zone"
    (ws_dir / "app").mkdir(parents=True)
    (ws_dir / "app" / "service.py").write_text(
        "def greet():\n    return 'old'\n", encoding="utf-8"
    )

    guard = ConflictGuard()
    ws = WorkspaceManager(ws_dir, guard)
    team = default_team_config()
    role = team.get_role("backend_dev")
    assert role is not None
    guard.acquire_locks("task-patch", role, ["app/service.py"])

    # Fake multi-turn provider: turn 1 search_code -> turn 2 read_file -> turn 3 patch submit
    responses = [
        {"action": "search_code", "query": "greet"},
        {"action": "read_file", "path": "app/service.py", "start_line": 1, "end_line": 10},
        {
            "action": "submit",
            "notes": "Patched greet return value",
            "operations": [
                {
                    "path": "app/service.py",
                    "action": "patch",
                    "target": "    return 'old'",
                    "replacement": "    return 'new'",
                    "summary": "Update greet()",
                }
            ],
        },
    ]

    class _SkillFakeProvider:
        def complete_json(self, system_prompt, user_prompt, context=None):
            return responses.pop(0)

    agent = StaffAgent(role)
    agent.provider = _SkillFakeProvider()  # type: ignore[assignment]
    skill_calls: list[str] = []
    task = AgentTask(
        id="task-patch",
        goal_id="g1",
        title="Update greet",
        description="Change old to new",
        assigned_role_id="backend_dev",
        owned_paths=["app/service.py"],
    )

    notes, changes = agent.execute_task(
        goal="Update greet",
        task=task,
        workspace=ws,
        max_skill_steps=5,
        on_skill=lambda name, detail: skill_calls.append(name),
    )
    assert "Patched" in notes
    assert skill_calls == ["search_code", "read_file"]
    assert changes[0].action == "patch"
    assert "return 'new'" in (ws_dir / "app" / "service.py").read_text(encoding="utf-8")
    assert "-    return 'old'" in ws.last_diff
    assert "+    return 'new'" in ws.last_diff


def test_resume_failed_run_keeps_approved_tasks(tmp_path):
    ws_dir = tmp_path / "ws"
    state_dir = tmp_path / "state"
    team = default_team_config()
    store = StateStore(state_dir)
    orch = Orchestrator(team=team, store=store)

    run = orch.create_run(goal="Resume test", workspace_dir=ws_dir)
    run = orch.plan_only(run)
    # Simulate task 0 having already written its files and passed approval
    (ws_dir / "app").mkdir(parents=True, exist_ok=True)
    (ws_dir / "app" / "__init__.py").write_text("", encoding="utf-8")
    (ws_dir / "app" / "core.py").write_text(
        "def execute_goal(name='world'):\n    return {'status': 'ok', 'target': name}\n",
        encoding="utf-8",
    )
    run.tasks[0].status = TaskStatus.APPROVED
    run.tasks[0].attempts = 1
    run.tasks[1].status = TaskStatus.FAILED
    run.tasks[1].attempts = 1
    run.tasks[1].error = "Transient error"
    run.tasks[2].status = TaskStatus.BLOCKED
    run.status = GoalStatus.FAILED
    store.save_run(run)

    finished = orch.execute_run(run)
    assert finished.status == GoalStatus.COMPLETED
    assert finished.tasks[0].attempts == 1  # untouched already-approved task
    assert all(t.status == TaskStatus.APPROVED for t in finished.tasks)


def test_verifier_handles_python3_alias(tmp_path):
    from backend.control.verifier import Verifier

    v = Verifier(tmp_path)
    res = v.run('python3 -c "print(123)"')
    assert res.passed is True
    assert "123" in res.stdout


def test_staff_run_command_skill_records_output(tmp_path):
    ws_dir = tmp_path / "cmd_zone"
    ws_dir.mkdir(parents=True)
    guard = ConflictGuard()
    ws = WorkspaceManager(ws_dir, guard)
    team = default_team_config()
    role = team.get_role("backend_dev")
    assert role is not None
    guard.acquire_locks("task-cmd", role, ["app/out.py"])

    responses = [
        {"action": "run_command", "command": 'python -c "print(\'hello-zone\')"'},
        {
            "action": "submit",
            "notes": "Ran command and verified output",
            "operations": [
                {"path": "app/out.py", "action": "write", "content": "X = 1\n", "summary": "Write out.py"}
            ],
        },
    ]

    class _CmdFakeProvider:
        def complete_json(self, system_prompt, user_prompt, context=None):
            return responses.pop(0)

    agent = StaffAgent(role)
    agent.provider = _CmdFakeProvider()  # type: ignore[assignment]
    task = AgentTask(
        id="task-cmd",
        goal_id="g1",
        title="Run code",
        description="Execute command",
        assigned_role_id="backend_dev",
        owned_paths=["app/out.py"],
    )
    notes, changes = agent.execute_task(goal="Run code", task=task, workspace=ws)
    assert len(task.command_logs) == 1
    assert task.command_logs[0].passed is True
    assert "hello-zone" in task.command_logs[0].stdout
    assert len(changes) == 1


def test_auto_approve_false_waits_for_boss_after_leader_check(tmp_path):
    ws_dir = tmp_path / "ws"
    state_dir = tmp_path / "state"
    team = default_team_config()
    store = StateStore(state_dir)
    orch = Orchestrator(team=team, store=store)

    run = orch.create_run(
        goal="Build service with manual boss sign-off",
        workspace_dir=ws_dir,
        auto_approve=False,
    )
    finished = orch.execute_run(run)

    # Leader MUST still check & approve every task, then pause for Boss sign-off
    assert finished.status == GoalStatus.AWAITING_APPROVAL
    assert all(t.status == TaskStatus.APPROVED for t in finished.tasks)
    assert all(t.review is not None and t.review.approved for t in finished.tasks)


def test_leader_final_audit_loops_staff_until_approved(tmp_path, monkeypatch):
    from backend.agents.leader import LeaderAgent

    ws_dir = tmp_path / "ws_loop"
    state_dir = tmp_path / "state_loop"
    team = default_team_config()
    team.max_review_rounds = 2
    store = StateStore(state_dir)
    orch = Orchestrator(team=team, store=store)

    run = orch.create_run(goal="Build module and fix integration", workspace_dir=ws_dir)
    audit_calls = {"count": 0}
    orig_audit = LeaderAgent.audit_goal

    def _flaky_audit(self, goal, tasks, final_check_error="", target_alignment=99):
        audit_calls["count"] += 1
        if audit_calls["count"] == 1:
            return {
                "approved": False,
                "alignment_score": 65,
                "missing_requirements": ["Integration glue"],
                "summary": "Missing integration glue in backend.",
                "fix_task_id": tasks[0].id,
                "fix_instructions": "Update module so integration passes.",
            }
        return orig_audit(self, goal, tasks, final_check_error=final_check_error, target_alignment=target_alignment)

    monkeypatch.setattr(LeaderAgent, "audit_goal", _flaky_audit)
    finished = orch.execute_run(run)

    assert audit_calls["count"] == 2
    assert finished.status == GoalStatus.COMPLETED
    assert any(e.event_type == "leader_fix_loop" for e in finished.events)
    assert finished.tasks[0].attempts >= 2
    assert len(finished.tasks[0].review_history) >= 2
    assert any(r.next_steps for r in finished.tasks[0].review_history)


def test_leader_plan_can_add_specialist_role_and_audit_99_percent(tmp_path, monkeypatch):
    from backend.agents.leader import LeaderAgent

    ws_dir = tmp_path / "ws_dynamic_role"
    state_dir = tmp_path / "state_dynamic_role"
    team = default_team_config()
    store = StateStore(state_dir)
    orch = Orchestrator(team=team, store=store)

    run = orch.create_run(goal="Fix billing database bug and test", workspace_dir=ws_dir, deep_mode=True)

    # Mock Leader plan returning a dynamically created specialist role 'db_dev'
    class _PlanProvider:
        def __init__(self, real_provider):
            self._real = real_provider

        def complete_json(self, system_prompt, user_prompt, context=None):
            phase = (context or {}).get("phase", "")
            if phase == "leader_plan":
                return {
                    "plan_summary": "Add db_dev specialist to fix billing SQL schema",
                    "new_roles": [
                        {
                            "id": "db_dev",
                            "name": "Database Specialist",
                            "description": "Owns SQL migrations and schema fixes",
                            "allowed_paths": ["migrations/**"],
                            "denied_paths": ["tests/**"],
                        }
                    ],
                    "tasks": [
                        {
                            "id": "task-db",
                            "title": "Fix billing migration",
                            "description": "Create migration fix",
                            "assigned_role_id": "db_dev",
                            "owned_paths": ["migrations/001.sql"],
                            "acceptance_criteria": ["SQL file valid"],
                            "verify_command": "",
                            "depends_on": [],
                        }
                    ],
                }
            return self._real.complete_json(system_prompt, user_prompt, context=context)

    def _patched_leader(t, wrapper_cls):
        inst = LeaderAgent(t)
        inst.provider = wrapper_cls(inst.provider)
        return inst

    monkeypatch.setattr(
        "backend.agents.orchestrator.LeaderAgent",
        lambda t: _patched_leader(t, _PlanProvider),
    )

    finished = orch.execute_run(run)
    assert finished.status == GoalStatus.COMPLETED
    assert finished.alignment_score >= 99
    assert any(s.id == "db_dev" for s in team.staff)
    assert any(e.event_type == "role_added" for e in finished.events)
    assert (ws_dir / "migrations" / "001.sql").exists()


def test_leader_can_repair_broken_verify_command_during_review(tmp_path, monkeypatch):
    from backend.agents.leader import LeaderAgent
    from backend.models import ReviewDecision

    ws_dir = tmp_path / "ws_repair_cmd"
    state_dir = tmp_path / "state_repair_cmd"
    team = default_team_config()
    store = StateStore(state_dir)
    orch = Orchestrator(team=team, store=store)

    run = orch.create_run(
        goal="Create module with broken verify command repaired by Leader",
        workspace_dir=ws_dir,
        deep_mode=False,
    )
    orch.plan_only(run, verify_command="this_command_does_not_exist_xyz")

    orig_review = LeaderAgent.review_task
    calls = {"count": 0}

    def _repair_review(self, task, workspace):
        calls["count"] += 1
        if (
            task.verification
            and not task.verification.passed
            and task.verify_command == "this_command_does_not_exist_xyz"
        ):
            return ReviewDecision(
                approved=False,
                feedback="Verify command failed because executable does not exist; switching to none.",
                next_steps=["Re-submit so verification passes."],
                updated_verify_command="",
            )
        return orig_review(self, task, workspace)

    monkeypatch.setattr(LeaderAgent, "review_task", _repair_review)
    finished = orch.execute_run(run)

    assert calls["count"] >= 2
    assert finished.status == GoalStatus.COMPLETED
    assert any(e.event_type == "verify_command_updated" for e in finished.events)


def test_multimodal_image_extraction_and_delete_missing_file_guard(tmp_path):
    import pytest
    from backend.providers.base import extract_image_attachments

    img_path = tmp_path / "shot.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
    imgs = extract_image_attachments(
        {
            "attachments": [
                {
                    "filename": "shot.png",
                    "content_type": "image/png",
                    "stored_path": str(img_path),
                }
            ]
        }
    )
    assert len(imgs) == 1
    assert imgs[0]["mime_type"] == "image/png"
    assert imgs[0]["base64"]

    ws = WorkspaceManager(tmp_path / "ws_del", ConflictGuard())
    role = default_team_config().staff[0]
    ws.guard.acquire_locks("t-del", role, ["backend/nope.py"])
    with pytest.raises(FileNotFoundError, match="Cannot delete missing file"):
        ws.apply_changes(
            "t-del",
            role,
            ["backend/nope.py"],
            [{"path": "backend/nope.py", "action": "delete"}],
        )
