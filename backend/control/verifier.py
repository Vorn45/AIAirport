"""Automated verification runner for task and goal check gates."""

from __future__ import annotations

from pathlib import Path
import os
import re
import subprocess
import sys
import time

from backend.config import settings
from backend.models import VerificationCheck


class Verifier:
    """Executes verification commands (tests, linters, syntax checks) in the workspace."""

    def __init__(self, workspace_dir: str | Path, timeout_seconds: int | None = None) -> None:
        self.workspace = Path(workspace_dir).resolve()
        self.timeout_seconds = (
            timeout_seconds if timeout_seconds is not None else settings.agentctl_verify_timeout
        )

    def _build_env(self) -> dict[str, str]:
        env = os.environ.copy()
        venv_bin = str(Path(sys.executable).resolve().parent)
        env["PATH"] = venv_bin + os.pathsep + env.get("PATH", "")
        # Ensure workspace root is importable during pytest/python runs
        existing_py = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            str(self.workspace) + (os.pathsep + existing_py if existing_py else "")
        )
        return env

    def _normalize_command(self, cmd: str) -> str:
        """Map python3/python invocations to the active working Python executable."""
        exe = f'"{sys.executable}"'
        return re.sub(r"^(?:python3|python)(?=\s|$)", lambda _m: exe, cmd)

    def run(self, command: str) -> VerificationCheck:
        """Run a shell verification command and return structured pass/fail output."""
        cmd = command.strip()
        if not cmd:
            return VerificationCheck(
                command="(none)",
                exit_code=0,
                passed=True,
                stdout="No verification command configured; skipped.",
                stderr="",
                duration_ms=0,
            )

        exec_cmd = self._normalize_command(cmd)
        start = time.perf_counter()
        try:
            proc = subprocess.run(
                exec_cmd,
                cwd=str(self.workspace),
                env=self._build_env(),
                shell=True,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            return VerificationCheck(
                command=cmd,
                exit_code=proc.returncode,
                passed=(proc.returncode == 0),
                stdout=proc.stdout[-4000:],
                stderr=proc.stderr[-4000:],
                duration_ms=elapsed_ms,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            return VerificationCheck(
                command=cmd,
                exit_code=-1,
                passed=False,
                stdout=(exc.stdout or "")[-2000:] if isinstance(exc.stdout, str) else "",
                stderr=f"Command timed out after {self.timeout_seconds}s.",
                duration_ms=elapsed_ms,
            )
