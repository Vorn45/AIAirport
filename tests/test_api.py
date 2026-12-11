"""Tests for FastAPI endpoints."""

import base64
from fastapi.testclient import TestClient

from backend.api.app import create_app


def test_api_health_team_and_plan_run(tmp_path):
    app = create_app(
        state_dir=tmp_path / "state",
        default_workspace=tmp_path / "ws",
        env_file=tmp_path / ".env",
    )
    client = TestClient(app)

    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

    clis_res = client.get("/api/clis")
    assert clis_res.status_code == 200
    assert "git" in clis_res.json()

    skills_res = client.get("/api/skills")
    assert skills_res.status_code == 200
    assert "read_file" in skills_res.json()
    assert "patch_file" in skills_res.json()

    team_res = client.get("/api/team")
    assert team_res.status_code == 200
    team = team_res.json()
    assert team["leader"]["role_type"] == "leader"
    assert len(team["staff"]) == 4

    # Plan-only GoalRun via API
    run_res = client.post(
        "/api/runs",
        json={"goal": "Build API endpoint and tests", "plan_only": True, "execute": False},
    )
    assert run_res.status_code == 200
    run = run_res.json()
    assert run["status"] == "planning"
    assert len(run["tasks"]) == 4

    list_res = client.get("/api/runs")
    assert list_res.status_code == 200
    assert len(list_res.json()) == 1

    # Workspace role-access inspection
    ws_dir = tmp_path / "ws"
    (ws_dir / "backend").mkdir(parents=True, exist_ok=True)
    (ws_dir / "backend" / "api.py").write_text("# api\n", encoding="utf-8")
    (ws_dir / "frontend").mkdir(parents=True, exist_ok=True)
    (ws_dir / "frontend" / "index.html").write_text("<html/>\n", encoding="utf-8")

    inspect_res = client.get("/api/workspace/inspect", params={"path": str(ws_dir)})
    assert inspect_res.status_code == 200
    insp = inspect_res.json()
    assert insp["exists"] is True
    assert insp["role_file_counts"]["backend_dev"] >= 1
    assert insp["role_file_counts"]["frontend_dev"] >= 1

    # Role performance KPIs & provider status
    perf_res = client.get("/api/performance")
    assert perf_res.status_code == 200
    assert perf_res.json()["total_runs"] == 1

    prov_res = client.get("/api/providers/status")
    assert prov_res.status_code == 200
    assert "api_keys" in prov_res.json()

    # Manual Boss review override on first planned task
    first_task_id = run["tasks"][0]["id"]
    rev_res = client.post(
        f"/api/runs/{run['id']}/tasks/{first_task_id}/review",
        json={"approved": True, "feedback": "Looks solid"},
    )
    assert rev_res.status_code == 200
    assert rev_res.json()["tasks"][0]["status"] == "approved"

    # Filesystem browse (roots + specific directory)
    roots_res = client.get("/api/filesystem/browse")
    assert roots_res.status_code == 200
    assert len(roots_res.json()["directories"]) >= 1

    dir_res = client.get("/api/filesystem/browse", params={"path": str(ws_dir)})
    assert dir_res.status_code == 200
    names = [d["name"] for d in dir_res.json()["directories"]]
    assert "backend" in names and "frontend" in names

    # File upload & attach to a GoalRun
    encoded = base64.b64encode(b"# Spec\nBuild feature X\n").decode("ascii")
    up_res = client.post(
        "/api/uploads",
        json={
            "files": [
                {
                    "filename": "spec.md",
                    "content_type": "text/markdown",
                    "content_base64": encoded,
                }
            ]
        },
    )
    assert up_res.status_code == 200
    att = up_res.json()[0]
    assert att["filename"] == "spec.md"
    assert "Build feature X" in att["text_preview"]

    att_run_res = client.post(
        "/api/runs",
        json={
            "goal": "Implement spec",
            "plan_only": True,
            "execute": False,
            "attachment_ids": [att["id"]],
        },
    )
    assert att_run_res.status_code == 200
    assert len(att_run_res.json()["attachments"]) == 1
    assert att_run_res.json()["attachments"][0]["filename"] == "spec.md"

    # Vague goal triggers needs_clarification when clarify_if_unclear=True
    clarify_req = client.post(
        "/api/runs",
        json={
            "goal": "fix",
            "plan_only": True,
            "execute": False,
            "clarify_if_unclear": True,
        },
    )
    assert clarify_req.status_code == 200
    c_run = clarify_req.json()
    assert c_run["status"] == "needs_clarification"
    assert len(c_run["clarification_questions"]) >= 1
    assert c_run["project_summary"]["file_count"] >= 1

    # Human answers clarification and resumes
    ans_res = client.post(
        f"/api/runs/{c_run['id']}/clarify",
        json={"answer": "Update backend api.py endpoint", "proceed": False},
    )
    assert ans_res.status_code == 200
    assert "Update backend api.py endpoint" in ans_res.json()["goal"]
    assert ans_res.json()["clarification_questions"] == []

    # Delete run endpoint
    del_res = client.delete(f"/api/runs/{c_run['id']}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True
    assert client.get(f"/api/runs/{c_run['id']}").status_code == 404


def test_api_provider_keys_and_connection_test(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    env_path = tmp_path / ".env"
    app = create_app(
        state_dir=tmp_path / "state",
        default_workspace=tmp_path / "ws",
        env_file=env_path,
    )
    client = TestClient(app)

    res = client.post(
        "/api/providers/keys",
        json={
            "anthropic_api_key": "sk-ant-test-123",
            "openai_base_url": "http://localhost:11434/v1",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["api_keys"]["anthropic"] is True
    assert body["openai_base_url"] == "http://localhost:11434/v1"
    assert "sk-ant-test-123" not in res.text
    assert env_path.exists()
    env_text = env_path.read_text(encoding="utf-8")
    assert "ANTHROPIC_API_KEY=sk-ant-test-123" in env_text
    assert "OPENAI_BASE_URL=http://localhost:11434/v1" in env_text

    test_res = client.post(
        "/api/providers/test",
        json={"provider": "mock", "model": "mock-demo", "cli_command": ""},
    )
    assert test_res.status_code == 200
    assert test_res.json()["ok"] is True

    bad_login = client.post("/api/clis/login", json={"cli_name": "unknown_cli"})
    assert bad_login.status_code == 400


def test_api_leader_learn_workspace_and_assign_roles(tmp_path):
    ws_dir = tmp_path / "sample_proj"
    (ws_dir / "backend").mkdir(parents=True)
    (ws_dir / "backend" / "server.py").write_text("def run(): pass\n", encoding="utf-8")
    (ws_dir / "frontend").mkdir(parents=True)
    (ws_dir / "frontend" / "App.tsx").write_text("export default function App() {}\n", encoding="utf-8")
    (ws_dir / "tests").mkdir(parents=True)
    (ws_dir / "tests" / "test_server.py").write_text("def test_ok(): assert True\n", encoding="utf-8")

    app = create_app(
        state_dir=tmp_path / "state",
        default_workspace=ws_dir,
        env_file=tmp_path / ".env",
    )
    client = TestClient(app)

    res = client.post(
        "/api/workspace/learn-roles",
        json={"path": str(ws_dir), "apply_to_team": True},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["applied"] is True
    role_ids = [r["id"] for r in body["suggested_staff"]]
    assert "backend_dev" in role_ids
    assert "frontend_dev" in role_ids
    assert "qa_engineer" in role_ids
    assert client.get("/api/team").json()["staff"] == body["team"]["staff"]


def test_api_clone_workspace_repo(tmp_path, monkeypatch):
    import subprocess
    from pathlib import Path

    app = create_app(
        state_dir=tmp_path / "state",
        default_workspace=tmp_path / "base_ws",
        env_file=tmp_path / ".env",
    )
    client = TestClient(app)

    bad = client.post("/api/workspace/clone", json={"repo_url": "not-a-git-url"})
    assert bad.status_code == 400

    def _fake_clone(cmd, **kwargs):
        dest = Path(cmd[-1])
        (dest / "backend").mkdir(parents=True, exist_ok=True)
        (dest / "backend" / "main.py").write_text("print('hi')\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("backend.api.app.subprocess.run", _fake_clone)
    parent = tmp_path / "clones"
    res = client.post(
        "/api/workspace/clone",
        json={
            "repo_url": "https://github.com/Vorn45/AIAirport.git",
            "target_parent_dir": str(parent),
            "auto_learn": True,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["cloned"] is True
    assert Path(data["path"]).name == "AIAirport"
    assert data["learned"]["applied"] is True
    assert any(r["id"] == "backend_dev" for r in data["learned"]["suggested_staff"])
