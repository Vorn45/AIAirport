"""Built-in Agent Skills for inspecting project objects, reading files, searching, and patching."""

from __future__ import annotations

from pathlib import PurePath
import re
import shlex
from typing import Any

from backend.config import settings
from backend.control.metrics import detect_project_stack
from backend.control.verifier import Verifier
from backend.control.workspace import WorkspaceManager
from backend.models import AgentRole


SKILL_CATALOG: dict[str, dict[str, str]] = {
    "analyze_project": {
        "name": "Analyze Project Object",
        "description": "Read manifests, README, entry points, and code symbols to understand the project.",
    },
    "read_file": {
        "name": "Read File",
        "description": "Read exact file contents or line ranges inside the project zone.",
    },
    "search_code": {
        "name": "Search Code",
        "description": "Search symbols, functions, and text across project files.",
    },
    "patch_file": {
        "name": "Patch File",
        "description": "Apply targeted search-and-replace edits on large existing files.",
    },
    "write_file": {
        "name": "Write File",
        "description": "Create or replace files strictly inside owned role paths.",
    },
    "run_command": {
        "name": "Run Command",
        "description": "Execute run/build/test commands inside the project zone and inspect output.",
    },
}

# Executables a Staff agent may run through the `run_command` skill (policy "allowlist").
# This is a guardrail against runaway/destructive commands, NOT a sandbox: test runners and
# interpreters can still execute arbitrary project code. Use git worktrees / containers for isolation.
RUN_COMMAND_ALLOWED_EXECUTABLES = frozenset(
    {
        "python", "python3", "py", "pytest", "ruff", "mypy", "black", "flake8",
        "node", "npm", "npx", "pnpm", "yarn", "tsc", "vitest", "jest", "eslint", "prettier",
        "go", "cargo", "rustc", "mvn", "mvnw", "gradle", "gradlew", "dotnet", "javac", "java",
        "make", "php", "composer", "git",
    }
)
_GIT_READONLY = frozenset(
    {"status", "diff", "log", "show", "ls-files", "grep", "rev-parse", "blame"}
)
_BLOCKED_ARGS = frozenset({"publish", "uninstall", "--global", "-g", "--force", "--hard"})
_SHELL_META = ("&", "|", ";", ">", "<", "`", "$(", "\n", "\r")


def check_run_command(command: str) -> str | None:
    """Return a human-readable reason if `command` violates the run_command policy, else None."""
    if settings.agentctl_run_command_policy.strip().lower() == "open":
        return None
    cmd = command.strip()
    # Strip quoted segments so metacharacters inside string literals (python -c "a|b") are fine.
    unquoted = re.sub(r"\"(?:[^\"\\]|\\.)*\"|'[^']*'", "", cmd)
    for meta in _SHELL_META:
        if meta in unquoted:
            return (
                f"Shell chaining/redirection ({meta.strip() or 'newline'!r}) is not allowed in run_command. "
                "Run one command per call."
            )
    try:
        tokens = shlex.split(cmd, posix=False)
    except ValueError as exc:
        return f"Could not parse command: {exc}"
    if not tokens:
        return "Command cannot be empty."
    exe = PurePath(tokens[0].strip("\"'")).name.lower()
    for ext in (".exe", ".cmd", ".bat"):
        if exe.endswith(ext):
            exe = exe[: -len(ext)]
    if exe not in RUN_COMMAND_ALLOWED_EXECUTABLES:
        return (
            f"Executable '{exe}' is not allowed in run_command. Allowed: "
            f"{', '.join(sorted(RUN_COMMAND_ALLOWED_EXECUTABLES))}."
        )
    if exe == "git" and (len(tokens) < 2 or tokens[1] not in _GIT_READONLY):
        return f"Only read-only git commands are allowed: {', '.join(sorted(_GIT_READONLY))}."
    bad = [t for t in tokens[1:] if t.lower() in _BLOCKED_ARGS]
    if bad:
        return f"Argument {bad[0]!r} is not allowed in run_command."
    return None


KEY_PROJECT_FILES = (
    "README.md",
    "package.json",
    "tsconfig.json",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "pyproject.toml",
    "requirements.txt",
    "go.mod",
    "Cargo.toml",
    "composer.json",
    "index.html",
    "docker-compose.yml",
    "docker-compose.yaml",
    "compose.yml",
    "Dockerfile",
    "Makefile",
)

SYMBOL_RE = re.compile(
    r"^\s*(?:export\s+(?:default\s+)?(?:async\s+)?(?:function|const|class|interface|type)\s+([A-Za-z_]\w*)"
    r"|(?:public|private|protected)?\s*(?:static\s+)?(?:class|interface|enum|record)\s+([A-Za-z_]\w*)"
    r"|(?:async\s+)?def\s+([A-Za-z_]\w*)"
    r"|class\s+([A-Za-z_]\w*)"
    r"|func\s+(?:\([^)]+\)\s*)?([A-Za-z_]\w*))"
)


def build_project_object(workspace: WorkspaceManager) -> dict[str, Any]:
    """Read key project manifests, entry points, and symbol outline so agents know the project clearly."""
    files = workspace.list_files(limit=300)
    stack = detect_project_stack(workspace.root, files)

    manifests: dict[str, str] = {}
    key_order = {name: idx for idx, name in enumerate(KEY_PROJECT_FILES)}
    manifest_candidates = sorted(
        (rel for rel in files if PurePath(rel).name in key_order and rel.count("/") <= 2),
        key=lambda rel: (rel.count("/"), key_order[PurePath(rel).name], rel),
    )
    for rel in manifest_candidates[:10]:
        try:
            manifests[rel] = workspace.read_file(rel, max_chars=2500)
        except OSError:
            continue

    symbols: dict[str, list[str]] = {}
    code_exts = (".py", ".ts", ".tsx", ".js", ".jsx", ".vue", ".java", ".kt", ".go", ".cs", ".php", ".rs")
    for rel in files:
        if len(symbols) >= 35:
            break
        if not rel.endswith(code_exts):
            continue
        try:
            text = workspace.read_file(rel, max_chars=6000)
        except OSError:
            continue
        found: list[str] = []
        for line in text.splitlines():
            m = SYMBOL_RE.match(line)
            if m:
                sym = next((g for g in m.groups() if g), "")
                if sym and sym not in found:
                    found.append(sym)
            if len(found) >= 12:
                break
        if found:
            symbols[rel] = found

    return {
        "workspace_dir": str(workspace.root),
        "stack": stack,
        "file_count": len(files),
        "files_sample": files[:100],
        "manifests": manifests,
        "symbols": symbols,
    }


def run_read_skill(
    role: AgentRole,
    workspace: WorkspaceManager,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Execute a read-only skill call (`analyze_project`, `read_file`, `search_code`, `list_files`)."""
    action = str(payload.get("action", "")).lower()

    if action == "analyze_project":
        return {"skill": "analyze_project", "project_object": build_project_object(workspace)}

    if action == "list_files":
        prefix = str(payload.get("prefix", ""))
        files = workspace.list_files(limit=200, prefix=prefix)
        return {"skill": "list_files", "files": files}

    if action == "read_files":
        # One model turn can read several files (much faster than one turn per file).
        if "read_file" not in role.skills:
            return {"error": f"Role '{role.id}' does not have the 'read_file' skill enabled."}
        paths = payload.get("paths") or []
        if not isinstance(paths, list):
            return {"skill": "read_files", "error": "'paths' must be a list of relative file paths."}
        files: dict[str, str] = {}
        for raw_path in [str(p).strip() for p in paths[:5] if str(p).strip()]:
            try:
                files[raw_path] = workspace.read_file(raw_path, max_chars=6000)
            except Exception as exc:
                files[raw_path] = f"<error: {exc}>"
        return {"skill": "read_files", "files": files}

    if action == "read_file":
        if "read_file" not in role.skills:
            return {"error": f"Role '{role.id}' does not have the 'read_file' skill enabled."}
        path = str(payload.get("path", "")).strip()
        start_line = payload.get("start_line")
        end_line = payload.get("end_line")
        try:
            text = workspace.read_file(
                path,
                max_chars=10000,
                start_line=int(start_line) if start_line else None,
                end_line=int(end_line) if end_line else None,
            )
            return {"skill": "read_file", "path": path, "content": text}
        except Exception as exc:
            return {"skill": "read_file", "path": path, "error": str(exc)}

    if action == "search_code":
        if "search_code" not in role.skills:
            return {"error": f"Role '{role.id}' does not have the 'search_code' skill enabled."}
        query = str(payload.get("query", ""))
        prefix = str(payload.get("prefix", ""))
        matches = workspace.search_files(query=query, prefix=prefix, limit=40)
        return {"skill": "search_code", "query": query, "matches": matches}

    if action == "run_command":
        if "run_command" not in role.skills:
            return {"error": f"Role '{role.id}' does not have the 'run_command' skill enabled."}
        command = str(payload.get("command", "")).strip()
        if not command:
            return {"skill": "run_command", "error": "Command cannot be empty."}
        violation = check_run_command(command)
        if violation:
            return {"skill": "run_command", "error": f"Blocked by command policy: {violation}"}
        check = Verifier(workspace.root, timeout_seconds=45).run(command)
        return {
            "skill": "run_command",
            "check": check.model_dump(mode="json"),
        }

    return {"error": f"Unknown read skill action: '{action}'."}
