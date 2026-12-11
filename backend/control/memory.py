"""Compact per-project memory: a short digest + lessons, reused instead of re-sending the project.

Without memory the Leader receives up to ~14k characters of project JSON on every run. With memory the
digest (<= ~1.5k chars) is built once per project state (optionally by a cheap model) and reused
until the project's manifests/file list change.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import threading
from typing import Any

from backend.control.store import atomic_write_text
from backend.models import TeamConfig
from backend.providers import create_provider

log = logging.getLogger(__name__)

MEMORY_SYSTEM = """You maintain the long-term memory of a software project for a team of AI agents.
From the project object below, write a COMPACT digest (max 1200 characters, plain text) covering:
purpose, architecture/folder layout, conventions, how to build/test, and pitfalls an engineer must know.
No filler. Return JSON: {"digest": "..."}"""

MAX_DIGEST_CHARS = 1500
MAX_LESSONS = 6
MAX_LESSON_CHARS = 200


def fingerprint(project_obj: dict[str, Any]) -> str:
    """Stable hash of what the digest depends on (manifests, file count, sampled file list)."""
    payload = {
        "manifests": project_obj.get("manifests", {}),
        "file_count": project_obj.get("file_count", 0),
        "files": project_obj.get("files_sample", []),
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def deterministic_digest(project_obj: dict[str, Any]) -> str:
    """Zero-token fallback digest built from the project object."""
    stack = ", ".join(project_obj.get("stack", [])) or "unknown stack"
    manifests = ", ".join(project_obj.get("manifests", {}).keys()) or "none"
    top_dirs = sorted({f.split("/")[0] for f in project_obj.get("files_sample", []) if "/" in f})
    symbols = project_obj.get("symbols", {})
    sym_lines = [f"{p}: {', '.join(s[:5])}" for p, s in list(symbols.items())[:12]]
    text = (
        f"Stack: {stack}. Files: {project_obj.get('file_count', 0)}. Manifests: {manifests}. "
        f"Top folders: {', '.join(top_dirs[:15]) or '(flat)'}.\nKey symbols:\n" + "\n".join(sym_lines)
    )
    return text[:MAX_DIGEST_CHARS]


class ProjectMemory:
    """JSON files in `<state>/memory/`, one per workspace."""

    def __init__(self, memory_dir: str | Path) -> None:
        self.dir = Path(memory_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _path(self, workspace_root: str | Path) -> Path:
        key = hashlib.sha1(str(Path(workspace_root).resolve()).encode("utf-8")).hexdigest()[:16]
        return self.dir / f"{key}.json"

    def load(self, workspace_root: str | Path) -> dict[str, Any]:
        with self._lock:
            try:
                return json.loads(self._path(workspace_root).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return {}

    def _save(self, workspace_root: str | Path, data: dict[str, Any]) -> None:
        with self._lock:
            atomic_write_text(self._path(workspace_root), json.dumps(data, indent=2))

    def add_lessons(self, workspace_root: str | Path, lessons: list[str]) -> None:
        clean = [" ".join(str(item).split())[:MAX_LESSON_CHARS] for item in lessons if str(item).strip()]
        if not clean:
            return
        with self._lock:
            data = self.load(workspace_root)
            merged = [x for x in data.get("lessons", []) if x not in clean] + clean
            data["lessons"] = merged[-MAX_LESSONS:]
            self._save(workspace_root, data)

    def get_digest(
        self,
        workspace_root: str | Path,
        project_obj: dict[str, Any],
        team: TeamConfig,
        usage: Any = None,
    ) -> str:
        """Return the cached digest (+ lessons); rebuild it only if the project changed."""
        fp = fingerprint(project_obj)
        with self._lock:
            data = self.load(workspace_root)
            if data.get("fingerprint") != fp or not data.get("digest"):
                digest = ""
                if team.memory is not None:
                    try:
                        prompt = f"PROJECT OBJECT:\n{json.dumps(project_obj, indent=1)[:9000]}"
                        raw = create_provider(team.memory, usage).complete_json(
                            MEMORY_SYSTEM,
                            prompt,
                            context={"phase": "memory_digest", "project_object": project_obj},
                        )
                        digest = str(raw.get("digest", "")).strip()[:MAX_DIGEST_CHARS]
                    except Exception as exc:  # memory must never break a run
                        log.warning("Memory model failed, using deterministic digest: %s", exc)
                data["digest"] = digest or deterministic_digest(project_obj)
                data["fingerprint"] = fp
                self._save(workspace_root, data)
        lessons = data.get("lessons", [])
        text = data["digest"]
        if lessons:
            text += "\nLESSONS FROM PAST RUNS ON THIS PROJECT:\n" + "\n".join(f"- {x}" for x in lessons)
        return text
