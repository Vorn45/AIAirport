"""Sandboxed workspace file operations guarded by ConflictGuard."""

from __future__ import annotations

from collections import deque
import difflib
from pathlib import Path

from backend.control.conflict_guard import (
    BoundaryViolationError,
    ConflictGuard,
    normalize_rel_path,
)
from backend.models import AgentRole, FileChange


IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".agentctl",  # per-project memory file (MEMORY.md) lives here
    ".agentctl_state",
    ".agentctl_worktrees",
    ".pytest_cache",
    ".next",
    ".nuxt",
    ".output",
    ".cache",
    "coverage",
    "dist",
    "build",
    "target",
}


def _is_data_volume_dir(dirpath: Path) -> bool:
    """Detect runtime DB storage directories (e.g. Postgres data volumes) so they don't flood scans."""
    try:
        if (dirpath / "PG_VERSION").is_file():
            return True
        if (dirpath / "pg_wal").is_dir() and (dirpath / "pg_xact").is_dir():
            return True
    except OSError:
        return False
    return False


class WorkspaceManager:
    """Provides safe file discovery and lock-checked writes inside a target directory."""

    def __init__(self, root_dir: str | Path, guard: ConflictGuard) -> None:
        self.root = Path(root_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.guard = guard
        self.last_diff: str = ""

    def resolve_safe(self, rel_path: str) -> Path:
        """Resolve a workspace-relative path and ensure it remains inside root."""
        norm = normalize_rel_path(rel_path)
        target = (self.root / norm).resolve()
        try:
            target.relative_to(self.root)
        except ValueError as exc:
            raise BoundaryViolationError(
                f"Resolved path '{target}' escapes workspace root '{self.root}'."
            ) from exc
        return target

    def list_files(self, limit: int = 500, prefix: str = "") -> list[str]:
        """List relative file paths breadth-first, skipping ignored/DB-volume directories."""
        results: list[str] = []
        if not self.root.exists():
            return results
        norm_prefix = prefix.strip().replace("\\", "/").lstrip("./").lstrip("/")
        queue: deque[Path] = deque([self.root])
        while queue and len(results) < limit:
            current = queue.popleft()
            try:
                entries = sorted(current.iterdir(), key=lambda p: p.name.lower())
            except OSError:
                continue
            subdirs: list[Path] = []
            for entry in entries:
                name = entry.name
                if name in IGNORED_DIRS:
                    continue
                if entry.is_dir():
                    if _is_data_volume_dir(entry):
                        continue
                    # When prefix is scoped to a subfolder, skip unrelated top-level subtrees
                    rel_dir = entry.relative_to(self.root).as_posix()
                    if norm_prefix and not (
                        rel_dir.startswith(norm_prefix) or norm_prefix.startswith(rel_dir + "/")
                    ):
                        continue
                    subdirs.append(entry)
                elif entry.is_file():
                    rel = entry.relative_to(self.root).as_posix()
                    if norm_prefix and not rel.startswith(norm_prefix):
                        continue
                    results.append(rel)
                    if len(results) >= limit:
                        break
            queue.extend(subdirs)
        return results

    def read_file(
        self,
        rel_path: str,
        max_chars: int = 12000,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> str:
        """Read a text file (or specific line range with line numbers) inside the workspace."""
        target = self.resolve_safe(rel_path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {rel_path}")
        content = target.read_text(encoding="utf-8", errors="replace")
        if start_line is not None or end_line is not None:
            lines = content.splitlines()
            s = max(1, start_line or 1)
            e = min(len(lines), end_line or len(lines))
            numbered = [f"{idx}: {lines[idx - 1]}" for idx in range(s, e + 1)]
            sliced = "\n".join(numbered)
            if len(sliced) > max_chars:
                return sliced[:max_chars] + f"\n... [truncated {len(sliced) - max_chars} chars]"
            return sliced
        if len(content) > max_chars:
            return content[:max_chars] + f"\n... [truncated {len(content) - max_chars} chars]"
        return content

    def search_files(self, query: str, prefix: str = "", limit: int = 40) -> list[dict[str, object]]:
        """Search workspace text files for a substring or case-insensitive pattern."""
        needle = query.strip()
        if not needle:
            return []
        needle_lower = needle.lower()
        matches: list[dict[str, object]] = []
        for rel in self.list_files(limit=400, prefix=prefix):
            target = self.resolve_safe(rel)
            try:
                if target.stat().st_size > 512_000:
                    continue
                text = target.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for idx, line in enumerate(text.splitlines(), start=1):
                if needle_lower in line.lower():
                    matches.append({"path": rel, "line": idx, "text": line.strip()[:200]})
                    if len(matches) >= limit:
                        return matches
        return matches

    def apply_changes(
        self,
        task_id: str,
        role: AgentRole,
        owned_paths: list[str],
        operations: list[dict],
    ) -> list[FileChange]:
        """Validate ALL operations first (atomic check), then compute new content and apply."""
        prepared: list[tuple[str, str, str, str, str]] = []
        for op in operations:
            raw_path = str(op.get("path", ""))
            action = str(op.get("action", "write")).lower()
            summary = str(op.get("summary", ""))
            norm = self.guard.assert_write_allowed(task_id, role, owned_paths, raw_path)
            if action not in {"write", "patch", "delete"}:
                raise ValueError(f"Unsupported file action '{action}' on '{norm}'.")

            target = self.resolve_safe(norm)
            old_text = (
                target.read_text(encoding="utf-8", errors="replace")
                if target.exists() and target.is_file()
                else ""
            )

            if action == "write":
                new_text = str(op.get("content", ""))
            elif action == "patch":
                if not target.exists():
                    raise FileNotFoundError(f"Cannot patch missing file: {norm}")
                find_str = str(op.get("target", ""))
                replace_str = str(op.get("replacement", ""))
                if not find_str:
                    raise ValueError(f"Patch on '{norm}' requires non-empty 'target'.")
                if find_str not in old_text:
                    raise ValueError(
                        f"Patch target not found in '{norm}'. Read the file first for exact text."
                    )
                new_text = old_text.replace(find_str, replace_str, 1)
            elif action == "delete":
                if not target.exists():
                    raise FileNotFoundError(f"Cannot delete missing file: {norm}")
                new_text = ""
            else:
                new_text = ""

            prepared.append((norm, action, old_text, new_text, summary))

        applied: list[FileChange] = []
        diff_chunks: list[str] = []
        for norm, action, old_text, new_text, summary in prepared:
            target = self.resolve_safe(norm)
            if action in {"write", "patch"}:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(new_text, encoding="utf-8")
            elif action == "delete" and target.exists():
                target.unlink()

            diff_lines = list(
                difflib.unified_diff(
                    old_text.splitlines(keepends=True),
                    new_text.splitlines(keepends=True),
                    fromfile=f"a/{norm}",
                    tofile=f"b/{norm}",
                )
            )
            if diff_lines:
                diff_chunks.append("".join(diff_lines))
            applied.append(FileChange(path=norm, action=action, summary=summary))
        self.last_diff = "\n".join(diff_chunks)[:16000]
        return applied
