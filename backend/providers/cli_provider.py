"""Local CLI coding agent adapter (Claude Code, Codex, Gemini CLI, OpenCode, custom)."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

from backend.config import settings
from backend.providers.base import (
    LLMProvider,
    ProviderError,
    extract_image_attachments,
    extract_json_object,
)


KNOWN_CLIS = ("git", "agy", "claude", "codex", "gemini", "opencode")


def resolve_cli_executable(name: str) -> str | None:
    """Find a CLI executable on PATH or in standard local/npm bin folders on Windows."""
    found = shutil.which(name)
    if found:
        return found
    if os.name == "nt":
        candidate_dirs = [
            Path(os.environ.get("LOCALAPPDATA", "")) / "agy" / "bin",
            Path(os.environ.get("APPDATA", "")) / "npm",
        ]
        for base_dir in candidate_dirs:
            for ext in (".cmd", ".exe", ".bat", ""):
                candidate = base_dir / f"{name}{ext}"
                if candidate.exists() and candidate.is_file():
                    return str(candidate)
    return None


def detect_installed_clis() -> dict[str, dict[str, str | bool]]:
    """Return availability and executable path for common coding CLIs."""
    result: dict[str, dict[str, str | bool]] = {}
    for name in KNOWN_CLIS:
        path = resolve_cli_executable(name)
        result[name] = {
            "installed": path is not None,
            "path": path or "",
        }
    return result


class CLIProvider(LLMProvider):
    """Runs a local CLI coding agent subprocess (claude, codex, gemini, or custom command)."""

    def __init__(self, model: str = "claude", cli_command: str = "") -> None:
        super().__init__(model=model)
        self.cli_command = (cli_command or model or "claude").strip()

    def _build_command(self, combined_prompt: str = "") -> tuple[list[str] | str, bool, bool]:
        """Return (cmd, use_shell, send_stdin) tailored for known coding CLIs or custom commands."""
        lower = self.cli_command.lower()
        if lower in {"agy", "antigravity"}:
            cmd = [
                "agy",
                "--output-format",
                "text",
                "--disable-slash-commands",
                "--print-timeout",
                "150s",
            ]
            if self.model.startswith("gemini-"):
                cmd.extend(["--model", self.model])
            # agy -p takes prompt directly as flag value (cap safely for Windows CreateProcess limits).
            # Keep head AND tail so the trailing instructions (e.g. "FINAL STEP: submit") survive.
            limit = 24000
            if len(combined_prompt) > limit:
                half = limit // 2
                prompt_arg = (
                    combined_prompt[:half]
                    + "\n...[middle of prompt truncated for command-line length limit]...\n"
                    + combined_prompt[-half:]
                )
            else:
                prompt_arg = combined_prompt
            cmd.append(f"-p={prompt_arg}")
            return cmd, False, False
        if lower in {"claude", "claude-code"}:
            cmd = ["claude", "-p", "--output-format", "text"]
            # Pick the Claude model for this role (e.g. "sonnet", "opus", "haiku" or a full model id).
            if self.model and self.model.lower() not in {"claude", "claude-code"}:
                cmd.extend(["--model", self.model])
            return cmd, False, True
        if lower == "codex":
            return ["codex", "exec", "-"], False, True
        if lower == "gemini":
            return [
                "gemini",
                "-p",
                "Read the instructions and context from stdin and return ONLY a valid JSON object.",
                "--output-format",
                "text",
            ], False, True
        if lower == "opencode":
            return ["opencode", "run"], False, True
        return self.cli_command, True, True

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        images = extract_image_attachments(context)
        image_note = ""
        if images:
            paths_txt = "\n".join(f"- {img['filename']}: {img['stored_path']}" for img in images)
            image_note = (
                "\n\nATTACHED VISUAL SCREENSHOTS ON DISK "
                "(read/view these files directly if needed to see what the human is pointing at):\n"
                f"{paths_txt}\n"
            )
        workspace = str((context or {}).get("workspace_dir") or "")
        cwd = workspace if workspace and Path(workspace).is_dir() else None
        cwd_note = (
            "\n\nWORKING DIRECTORY: your current directory IS the project workspace. You may READ files here "
            "to understand the project, but do NOT modify files or run commands yourself; the harness "
            "applies every change from your JSON reply.\n"
            if cwd
            else ""
        )
        combined_prompt = (
            f"{system_prompt}{cwd_note}\n\n"
            "IMPORTANT: Return ONLY a valid JSON object matching the schema.\n\n"
            f"{user_prompt}{image_note}"
        )
        cmd, use_shell, send_stdin = self._build_command(combined_prompt)
        env = os.environ.copy()
        if isinstance(cmd, list):
            resolved_exe = resolve_cli_executable(cmd[0])
            if resolved_exe is None:
                raise ProviderError(
                    f"CLI executable '{cmd[0]}' was not found on PATH. "
                    "Install it first or switch the role provider to 'mock' / API."
                )
            cmd = [resolved_exe, *cmd[1:]]
            exe_dir = str(Path(resolved_exe).resolve().parent)
            env["PATH"] = exe_dir + os.pathsep + env.get("PATH", "")

        try:
            proc = subprocess.run(
                cmd,
                input=combined_prompt if send_stdin else None,
                env=env,
                shell=use_shell,
                cwd=cwd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=settings.agentctl_cli_timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise ProviderError(
                f"CLI agent '{self.cli_command}' timed out after {settings.agentctl_cli_timeout}s.",
                retryable=True,
            ) from exc
        except OSError as exc:
            raise ProviderError(f"Failed to launch CLI agent '{self.cli_command}': {exc}") from exc

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise ProviderError(
                f"CLI agent '{self.cli_command}' exited with {proc.returncode}: {err[:500]}"
            )
        return extract_json_object(proc.stdout)
