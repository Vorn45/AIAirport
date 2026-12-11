"""Tests for token usage tracking, budgets, project memory, review skipping and history trimming."""

import json

import pytest

from backend.agents.leader import LeaderAgent
from backend.agents.orchestrator import Orchestrator
from backend.agents.roles import default_team_config
from backend.agents.staff import compact_history
from backend.control.memory import ProjectMemory, deterministic_digest, file_sha
from backend.control.store import StateStore
from backend.control.usage import BudgetExceeded, UsageTracker
from backend.models import (
    AgentRole,
    AgentTask,
    GoalStatus,
    ProviderName,
    RoleType,
    TaskStatus,
    VerificationCheck,
)
from backend.providers.base import LLMProvider, ResilientProvider


class _Echo(LLMProvider):
    def __init__(self, real=None):
        super().__init__(model="echo")
        self.real = real

    def complete_json(self, system_prompt, user_prompt, context=None):
        self.last_usage = self.real
        return {"ok": True}


# ---------- usage tracker ----------

def test_tracker_records_real_and_estimated_usage():
    tracker = UsageTracker()
    ResilientProvider(
        _Echo({"input": 100, "output": 20}), usage=tracker, role_id="leader", provider_name="anthropic"
    ).complete_json("sys", "user")
    ResilientProvider(_Echo(), usage=tracker, role_id="worker", provider_name="gemini").complete_json(
        "s" * 400, "u" * 400
    )
    snap = tracker.snapshot()
    assert snap["by_role"]["leader"]["input_tokens"] == 100
    assert snap["by_role"]["leader"]["estimated"] is False
    assert snap["by_role"]["worker"]["estimated"] is True
    assert snap["by_role"]["worker"]["input_tokens"] == 200
    assert snap["total_calls"] == 2
    assert "Tokens used" in tracker.summary_line()


def test_budget_blocks_next_call_without_retry():
    tracker = UsageTracker(budget_tokens=50)
    prov = ResilientProvider(
        _Echo({"input": 40, "output": 20}), usage=tracker, role_id="r", sleep=lambda _s: None
    )
    prov.complete_json("s", "u")  # uses 60 >= 50
    with pytest.raises(BudgetExceeded):
        prov.complete_json("s", "u")
    assert tracker.snapshot()["total_calls"] == 1


def test_run_records_usage_and_summary_event(tmp_path):
    store = StateStore(tmp_path / "state")
    orch = Orchestrator(team=default_team_config(), store=store)
    run = orch.create_run(goal="Build core module and tests", workspace_dir=tmp_path / "ws")
    finished = orch.execute_run(run)
    assert finished.status == GoalStatus.COMPLETED
    assert finished.usage["total_calls"] > 0
    assert "leader" in finished.usage["by_role"]
    assert any(e.event_type == "usage_summary" for e in finished.events)
    assert store.get_run(run.id).usage["total_calls"] == finished.usage["total_calls"]


def test_tiny_budget_stops_run_and_it_can_resume(tmp_path):
    store = StateStore(tmp_path / "state")
    team = default_team_config()
    team.max_run_tokens = 1500  # enough to start, far too little to finish
    orch = Orchestrator(team=team, store=store)
    run = orch.create_run(goal="Build core module and tests", workspace_dir=tmp_path / "ws")
    stopped = orch.execute_run(run)
    assert stopped.status == GoalStatus.FAILED
    assert "Token budget" in stopped.final_summary or "budget" in stopped.final_summary.lower()

    team.max_run_tokens = 0
    resumed = Orchestrator(team=team, store=store).execute_run(stopped)
    assert resumed.status == GoalStatus.COMPLETED


# ---------- reviewer role ----------

def test_reviewer_role_handles_task_review():
    team = default_team_config()
    team.reviewer = AgentRole(
        id="reviewer", name="Reviewer", role_type=RoleType.LEADER, provider=ProviderName.MOCK, model="cheap"
    )
    leader = LeaderAgent(team)
    assert leader.review_provider is not leader.provider
    assert leader.review_provider.model == "cheap"
    assert LeaderAgent(default_team_config()).review_provider is not None


# ---------- skip review when check failed ----------

def _task(check):
    t = AgentTask(
        id="t", goal_id="g", title="x", description="d", assigned_role_id="backend_dev",
        owned_paths=["app/**"],
    )
    t.verification = check
    return t


def _check(exit_code, stderr="", passed=None):
    return VerificationCheck(
        command="pytest", exit_code=exit_code, passed=exit_code == 0 if passed is None else passed,
        stderr=stderr,
    )


def test_quick_reject_on_real_test_failure():
    leader = LeaderAgent(default_team_config())
    decision = leader.quick_reject(_task(_check(1, "AssertionError: 2 != 3")))
    assert decision is not None and not decision.approved
    assert "AssertionError" in decision.feedback and decision.next_steps


@pytest.mark.parametrize(
    "check",
    [
        _check(0),
        _check(1, "'test' is not recognized as an internal or external command"),
        _check(127, "bash: foo: command not found"),
        _check(-1, "Command timed out after 60s."),
    ],
)
def test_quick_reject_defers_to_reviewer_when_not_a_code_failure(check):
    assert LeaderAgent(default_team_config()).quick_reject(_task(check)) is None


def test_failed_check_skips_review_model_call(tmp_path, monkeypatch):
    reviews = {"n": 0}
    real_review = LeaderAgent.review_task

    def _counting(self, task, ws):
        reviews["n"] += 1
        return real_review(self, task, ws)

    monkeypatch.setattr(LeaderAgent, "review_task", _counting)
    store = StateStore(tmp_path / "state")
    team = default_team_config()
    team.self_recovery = False  # this test is about the review skip, not about recovery
    orch = Orchestrator(team=team, store=store)
    run = orch.create_run(goal="Build core module and tests", workspace_dir=tmp_path / "ws")
    orch.plan_only(run)
    for t in run.tasks:
        t.verify_command = 'python -c "import sys; sys.exit(3)"'
        t.max_attempts = 2
    finished = orch.execute_run(run)
    assert reviews["n"] == 0
    assert any(e.event_type == "review_skipped" for e in finished.events)
    assert finished.status == GoalStatus.FAILED


# ---------- staff history trimming ----------

def test_compact_history_trims_old_noise_but_keeps_owned_reads():
    big_project = {"skill": "analyze_project", "project_object": {"stack": ["Python"], "file_count": 9,
                   "manifests": {"pyproject.toml": "x" * 5000}, "symbols": {"a.py": ["f"] * 500}}}
    history = [
        {"call": {"action": "analyze_project"}, "result": big_project},
        {"call": {"action": "search_code", "query": "q"}, "result": {"matches": ["m" * 100] * 50}},
        {"call": {"action": "read_file", "path": "app/core.py"}, "result": {"content": "c" * 3000}},
        {"call": {"action": "read_file", "path": "docs/other.md"}, "result": {"content": "d" * 3000}},
        {"call": {"action": "read_file", "path": "docs/last.md"}, "result": {"content": "e" * 3000}},
        {"call": {"action": "list_files"}, "result": {"files": ["f"] * 10}},
    ]
    out = compact_history(history, owned_paths=["app/**"])
    assert len(json.dumps(out[0])) < 600  # project dump collapsed
    assert "truncated" in out[1]["result"]  # old search trimmed
    assert out[2]["result"]["content"] == "c" * 3000  # owned file kept in full for exact patches
    assert "truncated" in out[3]["result"]  # old non-owned read trimmed
    assert out[4]["result"]["content"] == "e" * 3000  # recent kept in full
    assert out[5]["result"] == {"files": ["f"] * 10}
    assert len(json.dumps(out)) < len(json.dumps(history)) / 2


# ---------- project memory (.agentctl/MEMORY.md inside the workspace) ----------

_PROJ = {
    "stack": ["Python"], "file_count": 3, "files_sample": ["app/a.py", "tests/t.py", "README.md"],
    "manifests": {"pyproject.toml": "[project]"}, "symbols": {"app/a.py": ["run", "Thing"]},
}


def test_memory_file_lives_in_workspace_and_keeps_user_notes(tmp_path):
    mem = ProjectMemory()
    team = default_team_config()
    first = mem.get_digest(tmp_path, _PROJ, team)
    md = tmp_path / ".agentctl" / "MEMORY.md"
    assert md.exists() and first.startswith(deterministic_digest(_PROJ)[:30])
    assert mem.is_fresh(tmp_path, _PROJ)

    # the owner edits Notes by hand; it must survive and reach the prompt
    md.write_text(md.read_text(encoding="utf-8").replace(
        "_(Write rules for the AI here. They are sent on every run. Example: never edit legacy/.)_",
        "Never edit legacy/. Tests are slow.",
    ), encoding="utf-8")
    assert "Never edit legacy/" in mem.get_digest(tmp_path, _PROJ, team)

    # unchanged project -> summary reused; changed project -> rebuilt but notes kept
    changed = {**_PROJ, "file_count": 4, "files_sample": [*_PROJ["files_sample"], "app/b.py"]}
    assert not mem.is_fresh(tmp_path, changed)
    assert "Never edit legacy/" in mem.get_digest(tmp_path, changed, team)
    assert mem.is_fresh(tmp_path, changed)


def test_memory_role_writes_digest_and_lessons_are_bounded(tmp_path):
    team = default_team_config()
    team.memory = AgentRole(
        id="memory", name="Memory", role_type=RoleType.STAFF, provider=ProviderName.MOCK, model="cheap"
    )
    mem = ProjectMemory()
    assert mem.get_digest(tmp_path, _PROJ, team).startswith("Mock memory")
    mem.add_lessons(tmp_path, [f"lesson {i} " + "x" * 400 for i in range(10)])
    lessons = mem.load(tmp_path)["lessons"]
    assert len(lessons) == 6 and all(len(x) <= 200 for x in lessons)


def test_reviewed_table_roundtrip_and_change_detection(tmp_path):
    mem = ProjectMemory()
    (tmp_path / "a.py").write_text("print(1)\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("print(2)\n", encoding="utf-8")
    mem.record_approved(tmp_path, "run-1", "Build X", ["a.py", "b.py"], date="2026-01-01")
    assert sorted(mem.unchanged_reviewed_paths(tmp_path)) == ["a.py", "b.py"]
    assert mem.is_already_approved(tmp_path, "build  x", "a.py", file_sha(tmp_path / "a.py"))
    assert not mem.is_already_approved(tmp_path, "Different goal", "a.py", file_sha(tmp_path / "a.py"))

    (tmp_path / "a.py").write_text("print('edited')\n", encoding="utf-8")
    assert mem.unchanged_reviewed_paths(tmp_path) == ["b.py"]

    md = tmp_path / ".agentctl" / "MEMORY.md"  # owner deletes a table row to force a re-look
    md.write_text("\n".join(ln for ln in md.read_text(encoding="utf-8").splitlines() if "`b.py`" not in ln), encoding="utf-8")
    assert mem.unchanged_reviewed_paths(tmp_path) == []


def test_memory_file_is_hidden_from_agents(tmp_path):
    from backend.control.conflict_guard import ConflictGuard
    from backend.control.workspace import WorkspaceManager

    ProjectMemory().add_lessons(tmp_path, ["x"])
    (tmp_path / "real.py").write_text("1", encoding="utf-8")
    assert WorkspaceManager(tmp_path, ConflictGuard()).list_files() == ["real.py"]


def test_rerun_of_same_goal_skips_review_and_changed_goal_does_not(tmp_path, monkeypatch):
    reviews = {"n": 0}
    real_review = LeaderAgent.review_task

    def _counting(self, task, ws):
        reviews["n"] += 1
        return real_review(self, task, ws)

    monkeypatch.setattr(LeaderAgent, "review_task", _counting)
    store = StateStore(tmp_path / "state")
    ws = tmp_path / "ws"

    def _run(goal):
        orch = Orchestrator(team=default_team_config(), store=store)
        return orch, orch.execute_run(orch.create_run(goal=goal, workspace_dir=ws))

    _, first = _run("Build core module and tests")
    assert first.status == GoalStatus.COMPLETED
    first_reviews = reviews["n"]
    assert first_reviews >= len(first.tasks)
    md = (ws / ".agentctl" / "MEMORY.md").read_text(encoding="utf-8")
    assert "Reviewed & approved files" in md and "app/core.py" in md

    reviews["n"] = 0
    _, second = _run("Build core module and tests")  # same goal, identical output
    assert second.status == GoalStatus.COMPLETED
    assert reviews["n"] == 0
    assert any(e.event_type == "review_skipped" and "identical" in e.message for e in second.events)

    reviews["n"] = 0
    _, third = _run("Build core module, tests and a different feature")  # new goal -> reviewed again
    assert reviews["n"] > 0


def test_warm_memory_cuts_leader_planning_calls(tmp_path):
    from backend.control.workspace import WorkspaceManager
    from backend.control.conflict_guard import ConflictGuard

    ws = tmp_path / "ws"
    (ws / "app").mkdir(parents=True)
    (ws / "app" / "a.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    mem = ProjectMemory()
    calls = {"n": 0}

    class _Reader:
        def complete_json(self, system_prompt, user_prompt, context=None):
            calls["n"] += 1
            if calls["n"] < 9:
                return {"action": "list_files"}  # keeps asking to inspect more files
            return {"plan_summary": "p", "tasks": [{"id": "t1", "title": "x", "description": "d",
                    "assigned_role_id": "backend_dev", "owned_paths": ["app/a.py"]}]}

    def _plan():
        calls["n"] = 0
        leader = LeaderAgent(default_team_config(), memory=mem)
        leader.provider = _Reader()
        wm = WorkspaceManager(ws, ConflictGuard())
        try:
            leader.plan_goal("g", "do it", wm.list_files(), workspace=wm, deep_mode=True)
        except ValueError:
            pass  # plan may fail validation after the reader gives up; we only count calls
        return calls["n"]

    cold = _plan()
    warm = _plan()
    assert warm < cold and warm <= 4


def test_run_saves_lessons_and_memory_reaches_leader_prompt(tmp_path):
    store = StateStore(tmp_path / "state")
    orch = Orchestrator(team=default_team_config(), store=store)
    run = orch.create_run(goal="Build core module and tests", workspace_dir=tmp_path / "ws")
    finished = orch.execute_run(run)
    assert finished.status == GoalStatus.COMPLETED
    saved = orch.memory.load(finished.workspace_dir)
    assert saved.get("digest") and saved.get("lessons") and saved.get("reviewed")

    seen = {}
    leader = LeaderAgent(default_team_config(), memory=orch.memory)

    class _Spy:
        def complete_json(self, system_prompt, user_prompt, context=None):
            seen["prompt"] = user_prompt
            return {"is_clear": True, "questions": []}

    leader.provider = _Spy()
    from backend.control.workspace import WorkspaceManager

    leader.understand_goal("Add a healthcheck endpoint", WorkspaceManager(finished.workspace_dir, orch.guard))
    assert "PROJECT MEMORY" in seen["prompt"]
    assert "LESSONS FROM PAST RUNS" in seen["prompt"]


# ---------- subscription (CLI) setup ----------

def test_claude_cli_picks_model_per_role():
    from backend.providers.cli_provider import CLIProvider

    cmd, shell, stdin = CLIProvider(model="haiku", cli_command="claude")._build_command("x")
    assert cmd[:4] == ["claude", "-p", "--output-format", "text"] and cmd[-2:] == ["--model", "haiku"]
    assert shell is False and stdin is True
    plain, _, _ = CLIProvider(model="claude", cli_command="claude")._build_command("x")
    assert "--model" not in plain


def test_subscription_example_loads():
    from backend.agents.roles import load_team_yaml

    team = load_team_yaml("team.subscription.example.yaml")
    assert team.leader.provider.value == "cli" and team.leader.model == "sonnet"
    assert team.reviewer.model == "haiku"
    assert all(s.cli_command == "agy" for s in team.staff)
