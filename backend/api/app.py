"""FastAPI REST & SSE server for controlling Leader-and-Staff agent runs."""

from __future__ import annotations

import asyncio
import base64
import hmac
from pathlib import Path
import re
import subprocess
import sys
import threading
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend import __version__
from backend.agents.leader import LeaderAgent
from backend.agents.orchestrator import Orchestrator
from backend.agents.roles import default_team_config
from backend.config import settings
from backend.control.conflict_guard import ConflictGuard
from backend.control.models_catalog import build_catalog
from backend.control.metrics import (
    browse_computer_folders,
    compute_role_performance,
    inspect_project_workspace,
)
from backend.control.skills import SKILL_CATALOG
from backend.control.store import StateStore, atomic_write_text
from backend.control.workspace import WorkspaceManager
from backend.models import (
    DONE_TASK_STATUSES,
    AgentRole,
    AttachmentRef,
    CreateGoalRequest,
    EventLog,
    FileLock,
    GoalRun,
    GoalStatus,
    ProviderName,
    ReviewDecision,
    RoleType,
    TaskStatus,
    TeamConfig,
)
from backend.providers import create_provider
from backend.providers.cli_provider import detect_installed_clis, resolve_cli_executable


class ManualReviewRequest(BaseModel):
    approved: bool
    feedback: str = ""


class UploadFileItem(BaseModel):
    filename: str
    content_type: str = "application/octet-stream"
    content_base64: str


class UploadBatchRequest(BaseModel):
    files: list[UploadFileItem]


class ClarifyRunRequest(BaseModel):
    answer: str = ""
    proceed: bool = True


class UpdateProviderKeysRequest(BaseModel):
    anthropic_api_key: str | None = None
    gemini_api_key: str | None = None
    openai_api_key: str | None = None
    openai_base_url: str | None = None


class TestProviderRequest(BaseModel):
    provider: ProviderName
    model: str = "gemini-3.5-flash-lite"
    cli_command: str = ""


class CliLoginRequest(BaseModel):
    cli_name: str


class LearnWorkspaceRequest(BaseModel):
    path: str = ""
    apply_to_team: bool = False


class CloneRepoRequest(BaseModel):
    repo_url: str
    target_parent_dir: str = ""
    folder_name: str = ""
    auto_learn: bool = True


def _write_env_file(env_path: Path) -> None:
    """Update only the managed keys in .env, preserving every other line the user wrote."""
    managed = {
        "GEMINI_API_KEY": settings.gemini_api_key,
        "ANTHROPIC_API_KEY": settings.anthropic_api_key,
        "OPENAI_API_KEY": settings.openai_api_key,
        "OPENAI_BASE_URL": settings.openai_base_url,
        "AGENTCTL_STATE_DIR": settings.agentctl_state_dir,
        "AGENTCTL_DEFAULT_WORKSPACE": settings.agentctl_default_workspace,
    }
    existing = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    written: set[str] = set()
    lines: list[str] = []
    for line in existing:
        key = line.split("=", 1)[0].strip() if "=" in line and not line.lstrip().startswith("#") else ""
        if key in managed:
            lines.append(f"{key}={managed[key]}")
            written.add(key)
        else:
            lines.append(line)
    for key, value in managed.items():
        if key not in written:
            lines.append(f"{key}={value}")
    atomic_write_text(env_path, "\n".join(lines).rstrip("\n") + "\n")


def create_app(
    state_dir: str | Path | None = None,
    default_workspace: str | Path | None = None,
    env_file: str | Path | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    resolved_state = Path(state_dir).resolve() if state_dir else settings.state_path()
    resolved_ws = (
        Path(default_workspace).resolve()
        if default_workspace
        else Path(settings.agentctl_default_workspace).resolve()
    )
    resolved_env = Path(env_file).resolve() if env_file else (Path.cwd() / ".env").resolve()
    store = StateStore(resolved_state)
    # Runs run in daemon threads, so anything still "executing" on disk died with the last process.
    store.recover_interrupted_runs()
    guard = ConflictGuard(store.load_locks())

    # run_id -> Orchestrator for runs executing in THIS process (used for cancel / double-start guard)
    active_runs: dict[str, Orchestrator] = {}
    active_lock = threading.Lock()

    def _start_worker(orchestrator: Orchestrator, run: GoalRun, *args: object) -> None:
        with active_lock:
            if run.id in active_runs:
                raise HTTPException(status_code=409, detail=f"Run '{run.id}' is already executing.")
            active_runs[run.id] = orchestrator

        def _target() -> None:
            try:
                orchestrator.execute_run(run, *args)  # type: ignore[arg-type]
            finally:
                with active_lock:
                    active_runs.pop(run.id, None)

        threading.Thread(target=_target, daemon=True).start()

    # Seed team config if not present yet
    fallback_yaml = Path.cwd() / "team.example.yaml"
    if store.load_team_config(fallback_yaml) is None:
        store.save_team_config(default_team_config())

    app = FastAPI(
        title="Agent Control API",
        version=__version__,
        description="Structured Leader-and-Staff multi-agent control plane.",
    )
    # Only the local UI origins may call the API from a browser (override with AGENTCTL_ALLOWED_ORIGINS).
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins(),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def require_api_token(request: Request, call_next):  # type: ignore[no-untyped-def]
        token = settings.agentctl_api_token.strip()
        path = request.url.path
        if (
            token
            and path.startswith("/api/")
            and path != "/api/health"
            and request.method != "OPTIONS"
        ):
            auth = request.headers.get("authorization", "")
            supplied = (
                auth[7:].strip()
                if auth.lower().startswith("bearer ")
                else request.headers.get("x-api-token") or request.query_params.get("token") or ""
            )
            if not hmac.compare_digest(supplied.encode(), token.encode()):
                return JSONResponse({"detail": "Invalid or missing API token."}, status_code=401)
        return await call_next(request)

    def _get_team() -> TeamConfig:
        team = store.load_team_config(fallback_yaml)
        return team or default_team_config()

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "version": __version__,
            "state_dir": str(resolved_state),
            "default_workspace": str(resolved_ws),
        }

    @app.get("/api/clis")
    def list_clis() -> dict[str, dict[str, str | bool]]:
        return detect_installed_clis()

    @app.get("/api/skills")
    def list_skills() -> dict[str, dict[str, str]]:
        return SKILL_CATALOG

    @app.get("/api/providers/status")
    def providers_status() -> dict[str, object]:
        return {
            "api_keys": {
                "anthropic": bool(settings.anthropic_api_key.strip()),
                "gemini": bool(settings.gemini_api_key.strip()),
                "openai": bool(settings.openai_api_key.strip()),
            },
            "openai_base_url": settings.openai_base_url,
            "clis": detect_installed_clis(),
        }

    @app.get("/api/models")
    def list_models(live: bool = True) -> list[dict[str, object]]:
        """Models selectable per role, grouped by connection, with whether each is ready to use."""
        return build_catalog(live_gemini=live)

    @app.post("/api/providers/keys")
    def update_provider_keys(req: UpdateProviderKeysRequest) -> dict[str, object]:
        if req.anthropic_api_key is not None and req.anthropic_api_key.strip():
            settings.anthropic_api_key = req.anthropic_api_key.strip()
        if req.gemini_api_key is not None and req.gemini_api_key.strip():
            settings.gemini_api_key = req.gemini_api_key.strip()
        if req.openai_api_key is not None and req.openai_api_key.strip():
            settings.openai_api_key = req.openai_api_key.strip()
        if req.openai_base_url is not None and req.openai_base_url.strip():
            settings.openai_base_url = req.openai_base_url.strip()
        _write_env_file(resolved_env)
        return providers_status()

    @app.post("/api/providers/test")
    def test_provider_connection(req: TestProviderRequest) -> dict[str, object]:
        role = AgentRole(
            id="probe",
            name="Probe",
            role_type=RoleType.LEADER,
            provider=req.provider,
            model=req.model,
            cli_command=req.cli_command,
        )
        try:
            res = create_provider(role).complete_json(
                "Return JSON only.",
                'Reply with a JSON object having key "ok" set to true.',
            )
            return {"ok": True, "response": res}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    @app.post("/api/clis/login")
    def launch_cli_login(req: CliLoginRequest) -> dict[str, object]:
        """Open the official interactive terminal sign-in for an installed CLI (agy, claude, codex)."""
        name = req.cli_name.strip().lower()
        login_args: dict[str, list[str]] = {
            "agy": [],
            "claude": ["login"],
            "codex": ["login"],
        }
        if name not in login_args:
            raise HTTPException(
                status_code=400,
                detail="Account sign-in terminal is supported for: agy, claude, codex.",
            )
        exe = resolve_cli_executable(name)
        if exe is None:
            return {
                "launched": False,
                "error": f"CLI '{name}' is not installed on this machine yet.",
            }
        args = [exe, *login_args[name]]
        try:
            if sys.platform == "win32":
                cmd_str = subprocess.list2cmdline(args)
                subprocess.Popen(
                    ["cmd", "/c", "start", f"{name} Sign In", "cmd", "/k", cmd_str],
                    shell=False,
                )
            else:
                subprocess.Popen(args)
            return {
                "launched": True,
                "message": f"Opened terminal for '{name}' sign-in. Complete login there, then click Test Role.",
            }
        except Exception as exc:
            return {"launched": False, "error": str(exc)}

    @app.get("/api/performance")
    def get_performance() -> dict[str, object]:
        return compute_role_performance(_get_team(), store.list_runs())

    @app.get("/api/workspace/inspect")
    def inspect_workspace(path: str = Query(default="")) -> dict[str, object]:
        target = path.strip() or str(resolved_ws)
        return inspect_project_workspace(target, _get_team())

    def _learn_and_apply(target_path: Path, apply_to_team: bool) -> dict[str, object]:
        team = _get_team()
        ws = WorkspaceManager(target_path, guard)
        learned = LeaderAgent(team).learn_and_design_roles(ws)
        if apply_to_team:
            team.staff = learned["suggested_staff"]
            team.default_verify_command = str(learned.get("suggested_verify_command") or "")
            store.save_team_config(team)
        return {
            **learned,
            "applied": apply_to_team,
            "team": team,
        }

    @app.post("/api/workspace/learn-roles")
    def learn_workspace_roles(req: LearnWorkspaceRequest) -> dict[str, object]:
        """Have Tech Lead read the selected project and design conflict-free Staff roles for it."""
        target_str = req.path.strip() or str(resolved_ws)
        target_path = Path(target_str).resolve()
        if not target_path.exists() or not target_path.is_dir():
            raise HTTPException(status_code=404, detail=f"Project folder not found: {target_path}")
        try:
            return _learn_and_apply(target_path, req.apply_to_team)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Leader failed to learn project: {exc}") from exc

    @app.post("/api/workspace/clone")
    def clone_workspace_repo(req: CloneRepoRequest) -> dict[str, object]:
        """Clone a Git repository URL into a local folder and have Tech Lead learn & assign roles."""
        url = req.repo_url.strip()
        if not re.match(r"^(https?://|ssh://|git@)[^\s]+$", url):
            raise HTTPException(
                status_code=400,
                detail="Enter a valid Git repository URL (https://..., http://..., ssh://..., or git@...).",
            )
        raw_name = req.folder_name.strip() or url.rstrip("/").split("/")[-1].split(":")[-1]
        if raw_name.endswith(".git"):
            raw_name = raw_name[:-4]
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "-", raw_name).strip(".-")
        if not safe_name:
            raise HTTPException(status_code=400, detail="Could not determine a valid folder name from repository URL.")

        parent = Path(req.target_parent_dir.strip()).resolve() if req.target_parent_dir.strip() else resolved_ws.parent
        parent.mkdir(parents=True, exist_ok=True)
        dest = (parent / safe_name).resolve()
        if dest.exists() and any(dest.iterdir()):
            raise HTTPException(
                status_code=409,
                detail=f"Target folder '{dest}' already exists and is not empty. Choose a different Folder Name or Save Directory.",
            )

        try:
            proc = subprocess.run(
                ["git", "clone", url, str(dest)],
                capture_output=True,
                text=True,
                timeout=180,
            )
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Failed to launch git clone: {exc}") from exc
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(status_code=504, detail="git clone timed out after 180s.") from exc

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "git clone failed").strip()
            raise HTTPException(status_code=400, detail=f"git clone failed: {err[:500]}")

        learned = _learn_and_apply(dest, req.auto_learn)
        return {
            "cloned": True,
            "path": str(dest),
            "repo_url": url,
            "learned": learned,
        }

    @app.get("/api/filesystem/browse")
    def browse_filesystem(path: str = Query(default="")) -> dict[str, object]:
        return browse_computer_folders(path=path, default_workspace=resolved_ws)

    @app.post("/api/filesystem/native-pick")
    def native_folder_pick(initial_dir: str = Query(default="")) -> dict[str, object]:
        """Open a native OS folder picker dialog on the host machine."""
        start = initial_dir.strip() or str(resolved_ws)
        script = (
            "import sys, tkinter as tk; from tkinter import filedialog; "
            "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
            "p = filedialog.askdirectory(initialdir=sys.argv[1], title='Select Project Folder'); "
            "r.destroy(); print(p or '')"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", script, start],
                capture_output=True,
                text=True,
                timeout=120,
            )
            chosen = proc.stdout.strip()
            return {"selected": chosen, "cancelled": chosen == ""}
        except Exception as exc:
            return {"selected": "", "cancelled": True, "error": str(exc)}

    @app.get("/api/team", response_model=TeamConfig)
    def get_team() -> TeamConfig:
        return _get_team()

    @app.put("/api/team", response_model=TeamConfig)
    def update_team(team: TeamConfig) -> TeamConfig:
        store.save_team_config(team)
        return team

    @app.get("/api/runs", response_model=list[GoalRun])
    def list_runs() -> list[GoalRun]:
        return store.list_runs()

    @app.get("/api/runs/{run_id}", response_model=GoalRun)
    def get_run(run_id: str) -> GoalRun:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        return run

    @app.delete("/api/runs/{run_id}")
    def delete_run(run_id: str) -> dict[str, bool]:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        for t in run.tasks:
            guard.release_locks(t.id)
        store.save_locks(guard.active_locks)
        deleted = store.delete_run(run_id)
        return {"deleted": deleted}

    @app.post("/api/uploads", response_model=list[AttachmentRef])
    def upload_files(req: UploadBatchRequest) -> list[AttachmentRef]:
        saved: list[AttachmentRef] = []
        limit = settings.agentctl_max_upload_bytes
        total = 0
        for item in req.files:
            # base64 inflates by ~4/3: reject obviously oversized payloads before decoding
            if len(item.content_base64) > limit * 4 // 3 + 8:
                raise HTTPException(
                    status_code=413, detail=f"'{item.filename}' exceeds the {limit} byte upload limit."
                )
            try:
                raw_bytes = base64.b64decode(item.content_base64)
            except Exception as exc:
                raise HTTPException(
                    status_code=400, detail=f"Invalid base64 for '{item.filename}': {exc}"
                ) from exc
            total += len(raw_bytes)
            if len(raw_bytes) > limit or total > limit * 2:
                raise HTTPException(
                    status_code=413, detail=f"Upload too large (limit {limit} bytes per file)."
                )
            saved.append(store.save_upload(item.filename, item.content_type, raw_bytes))
        return saved

    @app.post("/api/runs", response_model=GoalRun)
    def create_run(req: CreateGoalRequest) -> GoalRun:
        if not req.goal.strip():
            raise HTTPException(status_code=400, detail="Goal must not be empty.")
        team = _get_team()
        orchestrator = Orchestrator(team=team, store=store, guard=guard)
        ws = Path(req.workspace_dir).resolve() if req.workspace_dir else resolved_ws
        attachments: list[AttachmentRef] = []
        for aid in req.attachment_ids:
            ref = store.get_upload(aid)
            if ref is not None:
                attachments.append(ref)
        run = orchestrator.create_run(
            goal=req.goal.strip(),
            workspace_dir=ws,
            attachments=attachments,
            auto_approve=req.auto_approve,
            deep_mode=req.deep_mode,
        )

        verify_cmd = req.verify_command or ""
        if req.plan_only:
            return orchestrator.plan_only(
                run,
                verify_command=verify_cmd,
                clarify_if_unclear=req.clarify_if_unclear,
            )

        if req.execute:
            _start_worker(orchestrator, run, verify_cmd, req.clarify_if_unclear)
        return run

    @app.post("/api/runs/{run_id}/clarify", response_model=GoalRun)
    def clarify_run(run_id: str, req: ClarifyRunRequest) -> GoalRun:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        answer = req.answer.strip()
        if answer:
            run.goal = f"{run.goal}\n\nHuman clarification: {answer}"
            run.events.append(
                EventLog(
                    level="info",
                    actor="human",
                    event_type="human_clarified",
                    message=f"Clarification provided: {answer}",
                )
            )
        elif req.proceed:
            if "Proceed autonomously without asking further" not in run.goal:
                run.goal = (
                    f"{run.goal}\n\nHuman instruction: Proceed autonomously without asking further "
                    "clarification questions — choose concrete sensible improvements in the project now."
                )
            run.events.append(
                EventLog(
                    level="info",
                    actor="human",
                    event_type="human_clarified",
                    message="Human clicked Proceed Anyway — planning concrete tasks autonomously.",
                )
            )
        run.clarification_questions = []
        run.status = GoalStatus.PLANNING
        store.save_run(run)
        if req.proceed:
            team = _get_team()
            orchestrator = Orchestrator(team=team, store=store, guard=guard)
            _start_worker(orchestrator, run, "", False)
        return run

    @app.post("/api/runs/{run_id}/execute", response_model=GoalRun)
    def execute_existing_run(run_id: str) -> GoalRun:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        team = _get_team()
        orchestrator = Orchestrator(team=team, store=store, guard=guard)
        _start_worker(orchestrator, run, "")
        return run

    @app.post("/api/runs/{run_id}/cancel")
    def cancel_run(run_id: str) -> dict[str, object]:
        """Stop a running goal at the next checkpoint; unfinished tasks stay resumable."""
        with active_lock:
            orchestrator = active_runs.get(run_id)
        if orchestrator is None:
            if store.get_run(run_id) is None:
                raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
            return {"cancelling": False, "detail": "Run is not executing."}
        orchestrator.cancel()
        return {"cancelling": True}

    @app.post("/api/runs/{run_id}/approve-all", response_model=GoalRun)
    def approve_all_run(run_id: str) -> GoalRun:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        unapproved = [t.id for t in run.tasks if t.status not in DONE_TASK_STATUSES]
        if unapproved:
            raise HTTPException(
                status_code=400,
                detail=f"Leader has not approved all tasks yet: {unapproved}",
            )
        run.status = GoalStatus.COMPLETED
        run.final_summary = (
            f"Goal completed (Boss approved after Leader checks): "
            f"{len(run.tasks)}/{len(run.tasks)} tasks approved."
        )
        run.events.append(
            EventLog(
                level="success",
                actor="boss",
                event_type="boss_approved_all",
                message=run.final_summary,
            )
        )
        return store.save_run(run)

    @app.post("/api/runs/{run_id}/tasks/{task_id}/review", response_model=GoalRun)
    def manual_review_task(run_id: str, task_id: str, req: ManualReviewRequest) -> GoalRun:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        task = next((t for t in run.tasks if t.id == task_id), None)
        if task is None:
            raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")

        task.review = ReviewDecision(
            approved=req.approved,
            feedback=req.feedback.strip()
            or ("Approved by Boss." if req.approved else "Boss requested revisions."),
        )
        task.status = TaskStatus.APPROVED if req.approved else TaskStatus.CHANGES_REQUESTED
        if req.approved:
            guard.release_locks(task.id)
            store.save_locks(guard.active_locks)
        run.events.append(
            EventLog(
                level="success" if req.approved else "warn",
                actor="boss",
                event_type="boss_review",
                task_id=task.id,
                message=f"Boss {'APPROVED' if req.approved else 'REJECTED'} '{task.title}': {task.review.feedback}",
            )
        )
        if all(t.status in DONE_TASK_STATUSES for t in run.tasks):
            run.status = GoalStatus.COMPLETED
            run.final_summary = f"Goal completed: {len(run.tasks)}/{len(run.tasks)} tasks approved."
        return store.save_run(run)

    @app.get("/api/locks", response_model=list[FileLock])
    def list_locks() -> list[FileLock]:
        return guard.active_locks

    @app.delete("/api/locks/{task_id}")
    def release_task_lock(task_id: str) -> dict[str, int]:
        released = guard.release_locks(task_id)
        store.save_locks(guard.active_locks)
        return {"released": released}

    @app.get("/api/runs/{run_id}/events")
    async def stream_run_events(run_id: str) -> StreamingResponse:
        if store.get_run(run_id) is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

        async def event_generator() -> AsyncGenerator[str, None]:
            sent = 0
            while True:
                current = store.get_run(run_id)
                if current is None:
                    break
                while sent < len(current.events):
                    evt = current.events[sent]
                    sent += 1
                    yield f"data: {evt.model_dump_json()}\n\n"
                if current.status.value in {"completed", "failed"}:
                    yield f"event: done\ndata: {current.status.value}\n\n"
                    break
                await asyncio.sleep(0.4)

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    frontend_dist = Path.cwd() / "frontend" / "dist"
    if frontend_dist.exists():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    return app


app = create_app()
