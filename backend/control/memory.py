"""Per-project memory kept as a markdown file INSIDE the workspace: `<workspace>/.agentctl/MEMORY.md`.

It is human-readable and editable. It stores:
  * Summary    - a short digest of the project (built once, rebuilt only if the project structure changes)
  * Notes      - written by you; always sent to the AI (e.g. "never touch legacy/", "tests are slow")
  * Lessons    - short facts learned from past runs
  * Reviewed   - a table of files the Leader/Reviewer already approved, with a content hash and the goal

Reuse is what saves tokens: a fresh summary replaces the big project dump, the Leader skips most
pre-reading, and work whose output is byte-identical to something already approved for the same goal
is not reviewed again. Delete a table row (or the whole file) to force a fresh look.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import re
import threading
from typing import Any

from backend.control.store import atomic_write_text
from backend.models import TeamConfig
from backend.providers import create_provider

log = logging.getLogger(__name__)

MEMORY_RELPATH = Path(".agentctl") / "MEMORY.md"

MEMORY_SYSTEM = """You maintain the long-term memory of a software project for a team of AI agents.
From the project object below, write a COMPACT digest (max 1200 characters, plain text) covering:
purpose, architecture/folder layout, conventions, how to build/test, and pitfalls an engineer must know.
No filler. Return JSON: {"digest": "..."}"""

MAX_DIGEST_CHARS = 1500
MAX_LESSONS = 6
MAX_LESSON_CHARS = 200
MAX_REVIEWED = 300
NOTES_PLACEHOLDER = "_(Write rules for the AI here. They are sent on every run. Example: never edit legacy/.)_"

_HEADER = (
    "# Project Memory\n\n"
    "> Managed by AIAirport. Edit **Notes** freely. Delete a row in the Reviewed table (or this file) "
    "to make the AI look at that part again.\n"
)


def fingerprint(project_obj: dict[str, Any]) -> str:
    """Stable hash of what the digest depends on (manifests, file count, sampled file list)."""
    payload = {
        "manifests": project_obj.get("manifests", {}),
        "file_count": project_obj.get("file_count", 0),
        "files": project_obj.get("files_sample", []),
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def goal_id(goal: str) -> str:
    return hashlib.sha1(" ".join(goal.split()).lower().encode("utf-8")).hexdigest()[:8]


def file_sha(path: Path) -> str:
    """Short content hash of a file, or 'deleted' if it does not exist."""
    try:
        return hashlib.sha1(path.read_bytes()).hexdigest()[:12]
    except OSError:
        return "deleted"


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


# ---------- markdown (de)serialisation ----------

def _sections(text: str) -> dict[str, str]:
    parts = re.split(r"^## +(.+?) *$", text, flags=re.MULTILINE)
    out: dict[str, str] = {}
    for i in range(1, len(parts) - 1, 2):
        out[parts[i].strip().lower()] = parts[i + 1].strip("\n")
    return out


def parse_memory(text: str) -> dict[str, Any]:
    fp = re.search(r"<!--\s*agentctl:fingerprint=([0-9a-f]+)\s*-->", text)
    sec = _sections(text)

    def bullets(body: str) -> list[str]:
        return [ln[2:].strip() for ln in body.splitlines() if ln.startswith("- ") and ln[2:].strip()]

    notes = next((v for k, v in sec.items() if k.startswith("notes")), "").strip()
    if notes == NOTES_PLACEHOLDER:
        notes = ""
    reviewed: dict[str, dict[str, str]] = {}
    for ln in next((v for k, v in sec.items() if k.startswith("reviewed")), "").splitlines():
        cells = [c.strip().strip("`") for c in ln.strip().strip("|").split("|")]
        if len(cells) >= 4 and cells[0] and cells[0].lower() != "file" and not set(cells[0]) <= set("-: "):
            reviewed[cells[0]] = {"sha": cells[1], "goal": cells[2], "run": cells[3], "date": cells[4] if len(cells) > 4 else ""}
    return {
        "fingerprint": fp.group(1) if fp else "",
        "digest": next((v for k, v in sec.items() if k.startswith("summary")), "").strip(),
        "notes": notes,
        "lessons": bullets(next((v for k, v in sec.items() if k.startswith("lessons")), "")),
        "reviewed": reviewed,
    }


def render_memory(data: dict[str, Any]) -> str:
    lessons = "\n".join(f"- {x}" for x in data.get("lessons", [])) or "_(none yet)_"
    rows = ["| File | Hash | Goal | Run | Date |", "|---|---|---|---|---|"]
    for path, info in sorted(data.get("reviewed", {}).items()):
        rows.append(f"| `{path}` | `{info['sha']}` | `{info['goal']}` | {info['run']} | {info.get('date', '')} |")
    return (
        f"{_HEADER}\n<!-- agentctl:fingerprint={data.get('fingerprint', '')} -->\n\n"
        f"## Summary\n\n{data.get('digest', '').strip() or '_(not built yet)_'}\n\n"
        f"## Notes (yours: always sent to the AI)\n\n{data.get('notes', '').strip() or NOTES_PLACEHOLDER}\n\n"
        f"## Lessons from past runs\n\n{lessons}\n\n"
        f"## Reviewed & approved files\n\n" + "\n".join(rows) + "\n"
    )


class ProjectMemory:
    """Reads and writes `<workspace>/.agentctl/MEMORY.md`. Every method is best-effort and thread-safe."""

    def __init__(self) -> None:
        self._lock = threading.RLock()

    def path(self, workspace_root: str | Path) -> Path:
        return Path(workspace_root) / MEMORY_RELPATH

    def load(self, workspace_root: str | Path) -> dict[str, Any]:
        with self._lock:
            try:
                return parse_memory(self.path(workspace_root).read_text(encoding="utf-8"))
            except OSError:
                return parse_memory("")

    def _save(self, workspace_root: str | Path, data: dict[str, Any]) -> None:
        with self._lock:
            target = self.path(workspace_root)
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_text(target, render_memory(data))
            except OSError as exc:  # read-only project etc.: memory is an optimisation, never fatal
                log.warning("Could not write %s: %s", target, exc)

    # ----- summary / notes / lessons -----

    def is_fresh(self, workspace_root: str | Path, project_obj: dict[str, Any]) -> bool:
        data = self.load(workspace_root)
        return bool(data["digest"]) and data["fingerprint"] == fingerprint(project_obj)

    def get_digest(
        self,
        workspace_root: str | Path,
        project_obj: dict[str, Any],
        team: TeamConfig,
        usage: Any = None,
    ) -> str:
        """Return summary + your notes + lessons for the prompt; rebuild the summary only if stale."""
        fp = fingerprint(project_obj)
        with self._lock:
            data = self.load(workspace_root)
            if data["fingerprint"] != fp or not data["digest"]:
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
        text = data["digest"]
        if data["notes"]:
            text += "\nNOTES FROM THE PROJECT OWNER (follow these):\n" + data["notes"]
        if data["lessons"]:
            text += "\nLESSONS FROM PAST RUNS ON THIS PROJECT:\n" + "\n".join(f"- {x}" for x in data["lessons"])
        return text

    def add_lessons(self, workspace_root: str | Path, lessons: list[str]) -> None:
        clean = [" ".join(str(item).split())[:MAX_LESSON_CHARS] for item in lessons if str(item).strip()]
        if not clean:
            return
        with self._lock:
            data = self.load(workspace_root)
            data["lessons"] = ([x for x in data["lessons"] if x not in clean] + clean)[-MAX_LESSONS:]
            self._save(workspace_root, data)

    # ----- reviewed & approved files -----

    def record_approved(
        self, workspace_root: str | Path, run_id: str, goal: str, paths: list[str], date: str = ""
    ) -> None:
        """Remember files the reviewer approved, with their current content hash."""
        if not paths:
            return
        root = Path(workspace_root)
        with self._lock:
            data = self.load(workspace_root)
            for rel in paths:
                data["reviewed"][rel] = {"sha": file_sha(root / rel), "goal": goal_id(goal), "run": run_id, "date": date}
            if len(data["reviewed"]) > MAX_REVIEWED:  # keep the newest entries
                for key in list(data["reviewed"])[: len(data["reviewed"]) - MAX_REVIEWED]:
                    del data["reviewed"][key]
            self._save(workspace_root, data)

    def is_already_approved(self, workspace_root: str | Path, goal: str, rel_path: str, current_sha: str) -> bool:
        """True if this exact content was approved before for this same goal."""
        info = self.load(workspace_root)["reviewed"].get(rel_path)
        return bool(info) and info["sha"] == current_sha and info["goal"] == goal_id(goal)

    def unchanged_reviewed_paths(self, workspace_root: str | Path, limit: int = 40) -> list[str]:
        """Approved files whose content still matches the approved hash (safe to skip re-reading)."""
        root = Path(workspace_root)
        out = [p for p, info in self.load(workspace_root)["reviewed"].items() if file_sha(root / p) == info["sha"]]
        return out[:limit]
