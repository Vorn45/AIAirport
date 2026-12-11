"""Git worktree isolation and unified diff capture for conflict-free Staff execution."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess


class GitWorktreeError(RuntimeError):
    """Raised when a Git worktree operation fails."""


class GitWorktreeManager:
    """Manages isolated per-task Git worktrees, diffs, and approved merges."""

    def __init__(self, repo_root: str | Path) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.worktrees_dir = self.repo_root / ".agentctl_worktrees"

    def _run_git(self, args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd or self.repo_root),
            capture_output=True,
            text=True,
            timeout=30,
        )

    def is_ready_repo(self) -> bool:
        """Return True if git is installed, workspace is a git repo, and HEAD exists."""
        if shutil.which("git") is None:
            return False
        if not (self.repo_root / ".git").exists():
            return False
        head = self._run_git(["rev-parse", "--verify", "HEAD"])
        return head.returncode == 0

    def create_worktree(self, task_id: str, role_id: str) -> tuple[Path, str]:
        """Create an isolated worktree branch for a Staff task."""
        safe_task = "".join(c if c.isalnum() or c in "-_" else "-" for c in task_id)
        safe_role = "".join(c if c.isalnum() or c in "-_" else "-" for c in role_id)
        branch = f"agentctl/{safe_role}/{safe_task}"
        wt_path = self.worktrees_dir / safe_task
        if wt_path.exists():
            self.cleanup_worktree(wt_path, branch)
        self.worktrees_dir.mkdir(parents=True, exist_ok=True)
        res = self._run_git(["worktree", "add", "-B", branch, str(wt_path), "HEAD"])
        if res.returncode != 0:
            raise GitWorktreeError(f"git worktree add failed: {res.stderr.strip()}")
        return wt_path, branch

    def capture_diff(self, worktree_path: Path) -> str:
        """Return combined git diff for tracked and untracked changes in the worktree."""
        self._run_git(["add", "-A"], cwd=worktree_path)
        diff = self._run_git(["diff", "--cached"], cwd=worktree_path)
        return diff.stdout[:16000]

    def merge_approved(self, worktree_path: Path, branch: str, message: str) -> None:
        """Commit approved worktree changes and merge them into the main workspace branch."""
        self._run_git(["add", "-A"], cwd=worktree_path)
        status = self._run_git(["status", "--porcelain"], cwd=worktree_path)
        if status.stdout.strip():
            commit = self._run_git(
                [
                    "-c",
                    "user.name=Agent Control",
                    "-c",
                    "user.email=agentctl@local",
                    "commit",
                    "-m",
                    message,
                ],
                cwd=worktree_path,
            )
            if commit.returncode != 0:
                raise GitWorktreeError(f"git commit failed: {commit.stderr.strip()}")

        merge = self._run_git(["merge", "--no-edit", branch], cwd=self.repo_root)
        if merge.returncode != 0:
            self._run_git(["merge", "--abort"], cwd=self.repo_root)
            raise GitWorktreeError(f"git merge failed: {merge.stderr.strip()}")

    def cleanup_worktree(self, worktree_path: Path, branch: str = "") -> None:
        """Remove a task worktree and optionally its temporary branch."""
        if worktree_path.exists():
            self._run_git(["worktree", "remove", "--force", str(worktree_path)])
            if worktree_path.exists():
                shutil.rmtree(worktree_path, ignore_errors=True)
        if branch:
            self._run_git(["branch", "-D", branch])
