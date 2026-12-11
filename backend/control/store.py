"""JSON-backed persistence store for GoalRuns, TeamConfig, and active FileLocks."""

from __future__ import annotations

from pathlib import Path
import threading
import uuid
import yaml

from backend.models import AttachmentRef, FileLock, GoalRun, TeamConfig, utc_now


class StateStore:
    """Thread-safe persistence for runs, team configuration, and active locks."""

    def __init__(self, state_dir: str | Path) -> None:
        self.state_dir = Path(state_dir).resolve()
        self.runs_dir = self.state_dir / "runs"
        self.uploads_dir = self.state_dir / "uploads"
        self.locks_file = self.state_dir / "locks.json"
        self.team_file = self.state_dir / "team.yaml"
        self._io_lock = threading.RLock()
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

    def save_run(self, run: GoalRun) -> GoalRun:
        run.updated_at = utc_now()
        with self._io_lock:
            target = self.runs_dir / f"{run.id}.json"
            target.write_text(run.model_dump_json(indent=2), encoding="utf-8")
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
                runs.append(GoalRun.model_validate_json(path.read_text(encoding="utf-8")))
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
            import json

            self.locks_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load_locks(self) -> list[FileLock]:
        with self._io_lock:
            if not self.locks_file.exists():
                return []
            import json

            raw = json.loads(self.locks_file.read_text(encoding="utf-8"))
            return [FileLock.model_validate(item) for item in raw]

    def save_team_config(self, team: TeamConfig) -> Path:
        with self._io_lock:
            data = team.model_dump(mode="json")
            self.team_file.write_text(
                yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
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

    def get_upload(self, attachment_id: str) -> AttachmentRef | None:
        with self._io_lock:
            meta_path = self.uploads_dir / f"{attachment_id}.json"
            if not meta_path.exists():
                return None
            return AttachmentRef.model_validate_json(meta_path.read_text(encoding="utf-8"))
