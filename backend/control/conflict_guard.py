"""Role boundary enforcement and exclusive file lock management."""

from __future__ import annotations

from fnmatch import fnmatch
from pathlib import PurePosixPath
import threading

from backend.models import AgentRole, FileLock


class BoundaryViolationError(PermissionError):
    """Raised when an agent attempts to access or modify a file outside its role scope."""


class LockConflictError(RuntimeError):
    """Raised when a task tries to lock a path already owned by another active task."""


def normalize_rel_path(path: str) -> str:
    """Normalize a workspace-relative path to clean POSIX slashes without traversal."""
    cleaned = path.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.lstrip("/")
    if not cleaned:
        raise BoundaryViolationError("Empty file path is not allowed.")
    parts = PurePosixPath(cleaned).parts
    if ".." in parts:
        raise BoundaryViolationError(f"Path traversal ('..') is forbidden: {path}")
    return "/".join(parts)


def match_pattern(rel_path: str, pattern: str) -> bool:
    """Match a normalized relative path against a glob/prefix pattern."""
    norm_path = normalize_rel_path(rel_path)
    norm_pat = pattern.strip().replace("\\", "/").lstrip("./").lstrip("/")
    if not norm_pat:
        return False
    if norm_pat == "**":
        return True
    if norm_pat.endswith("/**"):
        prefix = norm_pat[:-3].rstrip("/")
        return norm_path == prefix or norm_path.startswith(prefix + "/")
    if norm_pat.endswith("/*"):
        prefix = norm_pat[:-2].rstrip("/")
        if not norm_path.startswith(prefix + "/"):
            return False
        rest = norm_path[len(prefix) + 1 :]
        return "/" not in rest
    return fnmatch(norm_path, norm_pat)


def _static_prefix(pattern: str) -> str:
    """Extract the non-wildcard directory prefix of a glob pattern."""
    norm = pattern.strip().replace("\\", "/").lstrip("./").lstrip("/")
    parts = norm.split("/")
    prefix_parts: list[str] = []
    for part in parts:
        if any(ch in part for ch in ("*", "?", "[")):
            break
        prefix_parts.append(part)
    return "/".join(prefix_parts)


def patterns_overlap(pattern_a: str, pattern_b: str) -> bool:
    """Return True if two path patterns could match any common file."""
    a = pattern_a.strip().replace("\\", "/").lstrip("./").lstrip("/")
    b = pattern_b.strip().replace("\\", "/").lstrip("./").lstrip("/")
    if not a or not b:
        return False
    if a == b or a == "**" or b == "**":
        return True
    if match_pattern(a, b) or match_pattern(b, a):
        return True

    # If one is a recursive directory glob (dir/**), check if the other shares/lies under dir
    for first, second in ((a, b), (b, a)):
        if first.endswith("/**"):
            dir_prefix = first[:-3].rstrip("/")
            second_prefix = _static_prefix(second)
            if second_prefix == dir_prefix or second_prefix.startswith(dir_prefix + "/"):
                return True
            if dir_prefix.startswith(second_prefix + "/") and ("*" in second):
                return True
    return False


class ConflictGuard:
    """Enforces strict role boundaries and exclusive task file locks."""

    def __init__(self, initial_locks: list[FileLock] | None = None) -> None:
        self._lock = threading.RLock()
        self._locks: list[FileLock] = list(initial_locks or [])

    @property
    def active_locks(self) -> list[FileLock]:
        with self._lock:
            return list(self._locks)

    def check_role_allows(self, role: AgentRole, rel_path: str) -> None:
        """Verify that a role is permitted to write to rel_path."""
        norm = normalize_rel_path(rel_path)
        if not role.can_write_files:
            raise BoundaryViolationError(
                f"Role '{role.id}' ({role.name}) is read-only and cannot write '{norm}'."
            )
        for denied in role.denied_paths:
            if match_pattern(norm, denied):
                raise BoundaryViolationError(
                    f"Role '{role.id}' is explicitly denied access to '{norm}' (matched '{denied}')."
                )
        if not role.allowed_paths:
            raise BoundaryViolationError(
                f"Role '{role.id}' has no allowed_paths configured; cannot write '{norm}'."
            )
        if not any(match_pattern(norm, allowed) for allowed in role.allowed_paths):
            raise BoundaryViolationError(
                f"Role '{role.id}' cannot write '{norm}'; allowed paths: {role.allowed_paths}."
            )

    def check_role_allows_pattern(self, role: AgentRole, owned_pattern: str) -> None:
        """Verify that an assigned owned_paths pattern fits within the role's boundary."""
        if not role.can_write_files:
            raise BoundaryViolationError(
                f"Role '{role.id}' ({role.name}) cannot own writable paths."
            )
        norm_pat = owned_pattern.strip().replace("\\", "/").lstrip("./").lstrip("/")
        if not norm_pat:
            raise BoundaryViolationError("Owned path pattern cannot be empty.")
        if ".." in PurePosixPath(norm_pat).parts:
            raise BoundaryViolationError(f"Path traversal forbidden in pattern: {owned_pattern}")
        for denied in role.denied_paths:
            if patterns_overlap(norm_pat, denied):
                raise BoundaryViolationError(
                    f"Assigned path '{norm_pat}' overlaps denied path '{denied}' for role '{role.id}'."
                )
        if not any(patterns_overlap(norm_pat, allowed) for allowed in role.allowed_paths):
            raise BoundaryViolationError(
                f"Assigned path '{norm_pat}' is outside allowed paths {role.allowed_paths} for role '{role.id}'."
            )

    def acquire_locks(
        self, task_id: str, role: AgentRole, owned_paths: list[str]
    ) -> list[FileLock]:
        """Validate role scope and acquire exclusive locks for all task owned_paths."""
        if not owned_paths:
            raise BoundaryViolationError(
                f"Task '{task_id}' must declare at least one owned path to prevent conflicts."
            )
        with self._lock:
            normalized_patterns = [
                p.strip().replace("\\", "/").lstrip("./").lstrip("/") for p in owned_paths
            ]
            for pat in normalized_patterns:
                self.check_role_allows_pattern(role, pat)

            # Check conflicts against locks held by OTHER tasks
            for pat in normalized_patterns:
                for existing in self._locks:
                    if existing.task_id == task_id:
                        continue
                    if patterns_overlap(pat, existing.path_pattern):
                        raise LockConflictError(
                            f"Path '{pat}' for task '{task_id}' ({role.id}) conflicts with "
                            f"active lock '{existing.path_pattern}' held by task '{existing.task_id}' "
                            f"({existing.owner_role_id})."
                        )

            acquired: list[FileLock] = []
            for pat in normalized_patterns:
                # Avoid duplicate identical lock for same task
                if any(
                    l.task_id == task_id and l.path_pattern == pat for l in self._locks
                ):
                    continue
                lock = FileLock(
                    path_pattern=pat,
                    task_id=task_id,
                    owner_role_id=role.id,
                )
                self._locks.append(lock)
                acquired.append(lock)
            return acquired

    def release_locks(self, task_id: str) -> int:
        """Release all locks held by task_id and return count released."""
        with self._lock:
            before = len(self._locks)
            self._locks = [l for l in self._locks if l.task_id != task_id]
            return before - len(self._locks)

    def assert_write_allowed(
        self, task_id: str, role: AgentRole, owned_paths: list[str], rel_path: str
    ) -> str:
        """Enforce role boundary, task scope, and active lock ownership before disk write."""
        norm = normalize_rel_path(rel_path)
        self.check_role_allows(role, norm)

        if not any(match_pattern(norm, pat) for pat in owned_paths):
            raise BoundaryViolationError(
                f"Task '{task_id}' ({role.id}) attempted to write '{norm}' outside its "
                f"assigned owned_paths {owned_paths}."
            )

        with self._lock:
            # Ensure no OTHER task holds an overlapping lock
            for existing in self._locks:
                if existing.task_id != task_id and match_pattern(norm, existing.path_pattern):
                    raise LockConflictError(
                        f"Write blocked: '{norm}' is locked by task '{existing.task_id}' "
                        f"({existing.owner_role_id})."
                    )
            # Ensure this task holds a covering lock
            if not any(
                existing.task_id == task_id and match_pattern(norm, existing.path_pattern)
                for existing in self._locks
            ):
                raise LockConflictError(
                    f"Write blocked: task '{task_id}' does not hold an active lock for '{norm}'."
                )
        return norm
