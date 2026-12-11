"""JSON-backed persistence store for GoalRuns, TeamConfig, and active FileLocks."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import threading
import time
import uuid
import yaml

from backend.models import (
    AttachmentRef,
    EventLog,
    FileLock,
    GoalRun,
    GoalStatus,
    TaskStatus,
    TeamConfig,
    utc_now,
)

log = logging.getLogger(__name__)

_ACTIVE_RUN_STATUSES = {GoalStatus.PLANNING, GoalStatus.EXECUTING, GoalStatus.VERIFYING}
_IN_FLIGHT_TASK_STATUSES = {TaskStatus.IN_PROGRESS, TaskStatus.SUBMITTED, TaskStatus.CHECKING}


def atomic_write_text(path: Path, text: str) -> None:
    """Write via temp file + rename so a crash/concurrent reader never sees a half-written file."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(text, encoding="utf-8")
    try:
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:  # Windows: target briefly held open by a reader/AV scanner
                if attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        tmp.unlink(missing_ok=True)


class StateStore:
    """Thread-safe persistence for runs, team configuration, and active locks."""

    def __init__(self, state_dir: str | Path) -> None:
        self.state_dir = Path(state_dir).resolve()
        self.runs_dir = self.state_dir / "runs"
        self.uploads_dir = self.state_dir / "uploads"
        self.memory_dir = self.state_dir / "memory"
        self.locks_file = self.state_dir / "locks.json"
        self.team_file = self.state_dir / "team.yaml"
        self._io_lock = threading.RLock()
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

    def save_run(self, run: GoalRun) -> GoalRun:
        run.updated_at = utc_now()
        with self._io_lock:
            atomic_write_text(self.runs_dir / f"{run.id}.json", run.model_dump_json(indent=2))
        return run

    def get_run(self, run_id: str) -> GoalRun | None:
        with self._io_lock:
            target = self.runs_dir / f"{run_id}.json"
            if not target.exists():
                return None
            return GoalRun.model_validate_json(target.read_text(encoding="utf-8"))

    def list_runs(self) -> list[GoalRun]:
        with self._io_lock:
            runs: list[GoalRun] = []
            for path in self.runs_dir.glob("*.json"):
                try:
                    runs.append(GoalRun.model_validate_json(path.read_text(encoding="utf-8")))
                except (OSError, ValueError) as exc:  # one corrupt file must not hide every run
                    log.warning("Skipping unreadable run file %s: %s", path.name, exc)
            runs.sort(key=lambda r: r.created_at, reverse=True)
            return runs

    def delete_run(self, run_id: str) -> bool:
        with self._io_lock:
            target = self.runs_dir / f"{run_id}.json"
            if not target.exists():
                return False
            target.unlink()
            return True

    def save_locks(self, locks: list[FileLock]) -> None:
        with self._io_lock:
            payload = [l.model_dump(mode="json") for l in locks]
            atomic_write_text(self.locks_file, json.dumps(payload, indent=2))

    def load_locks(self) -> list[FileLock]:
        with self._io_lock:
            if not self.locks_file.exists():
                return []
            try:
                raw = json.loads(self.locks_file.read_text(encoding="utf-8"))
                return [FileLock.model_validate(item) for item in raw]
            except (OSError, ValueError):
                return []

    def save_team_config(self, team: TeamConfig) -> Path:
        with self._io_lock:
            data = team.model_dump(mode="json")
            atomic_write_text(
                self.team_file, yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
            )
            return self.team_file

    def load_team_config(self, fallback_path: Path | None = None) -> TeamConfig | None:
        with self._io_lock:
            candidate = self.team_file if self.team_file.exists() else fallback_path
            if candidate is None or not candidate.exists():
                return None
            raw = yaml.safe_load(candidate.read_text(encoding="utf-8"))
            return TeamConfig.model_validate(raw)

    def save_upload(self, filename: str, content_type: str, data: bytes) -> AttachmentRef:
        """Persist an uploaded file and extract text preview if UTF-8 readable."""
        safe_name = Path(filename).name or "upload.bin"
        att_id = f"att-{uuid.uuid4().hex[:8]}"
        bin_path = self.uploads_dir / f"{att_id}_{safe_name}"
        meta_path = self.uploads_dir / f"{att_id}.json"

        text_preview = ""
        is_text_mime = content_type.startswith("text/") or any(
            safe_name.lower().endswith(ext)
            for ext in (
                ".txt",
                ".md",
                ".py",
                ".js",
                ".ts",
                ".tsx",
                ".jsx",
                ".json",
                ".yaml",
                ".yml",
                ".csv",
                ".html",
                ".css",
                ".sql",
                ".env",
                ".log",
            )
        )
        if is_text_mime or len(data) <= 200_000:
            try:
                decoded = data.decode("utf-8")
                if "\x00" not in decoded:
                    text_preview = decoded[:16000]
            except UnicodeDecodeError:
                pass

        ref = AttachmentRef(
            id=att_id,
            filename=safe_name,
            content_type=content_type or "application/octet-stream",
            size_bytes=len(data),
            stored_path=str(bin_path),
            text_preview=text_preview,
        )
        with self._io_lock:
            bin_path.write_bytes(data)
            meta_path.write_text(ref.model_dump_json(indent=2), encoding="utf-8")
        return ref

    def recover_interrupted_runs(self) -> list[str]:
        """Call once at server start, when no run can still be executing in this process.

        Runs left in an active state were killed by a restart/crash: mark them failed (resumable
        via /execute), put in-flight tasks back to pending, and drop their stale file locks.
        """
        recovered: list[str] = []
        for run in self.list_runs():
            if run.status not in _ACTIVE_RUN_STATUSES:
                continue
            for task in run.tasks:
                if task.status in _IN_FLIGHT_TASK_STATUSES:
                    task.status = TaskStatus.PENDING
                    task.error = "Interrupted by server restart; will retry on resume."
            run.status = GoalStatus.FAILED
            run.final_summary = "Interrupted by a server restart. Execute the run again to resume."
            run.events.append(
                EventLog(
                    level="warn",
                    actor="orchestrator",
                    event_type="run_interrupted",
                    message=run.final_summary,
                )
            )
            self.save_run(run)
            recovered.append(run.id)
        self.save_locks([])  # no run is executing, so every persisted lock is stale
        return recovered

    def get_upload(self, attachment_id: str) -> AttachmentRef | None:
        with self._io_lock:
            meta_path = self.uploads_dir / f"{attachment_id}.json"
            if not meta_path.exists():
                return None
            return AttachmentRef.model_validate_json(meta_path.read_text(encoding="utf-8"))
