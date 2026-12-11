# Agent Control — Leader & Staff Multi-Agent Orchestrator

**Agent Control** is a structured multi-agent control plane (CLI + FastAPI + React Web UI) that coordinates existing AI models (**Claude**, **Gemini**, **OpenAI / OpenAI-compatible**, or offline **Mock** simulation) in a **Leader + Staff** hierarchy to complete a single software engineering goal **without conflicting edits**.

## Core Architecture

1. **Leader Agent (`leader`)**
   - Receives one goal and breaks it into scoped, non-overlapping tasks.
   - Assigns each task to a specific Staff role with explicit `owned_paths` and dependencies (`depends_on`).
   - Reviews deliverables and automated check results before approving (`TaskStatus.APPROVED`) or requesting revisions (`TaskStatus.CHANGES_REQUESTED`).

2. **Staff Agents (`backend_dev`, `frontend_dev`, `qa_engineer`, `docs_writer`, or custom)**
   - Each Staff role can run its own model/provider (e.g., Claude as Leader, Gemini as Backend/Frontend Staff, Claude as QA Reviewer).
   - Independent tasks run in parallel while dependent tasks wait for upstream Leader approval.

3. **Conflict Guard & Exclusive File Locks**
   - Every role defines `allowed_paths` and `denied_paths`.
   - Before a Staff task runs, `ConflictGuard` acquires exclusive locks on `owned_paths`.
   - Any attempt to write outside a role's boundary, touch another task's locked file, or traverse outside the workspace is blocked before touching disk.

4. **Verification Gate**
   - Tasks run automated verification commands (e.g., `pytest`, `py_compile`) inside the target workspace before the Leader reviews and approves the work.

---

## Quick Start

### 0. Set up Python (first time)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
```

### 1. Run the Offline Demo (No API keys needed)

```powershell
.\.venv\Scripts\python.exe -m backend.cli demo
```

### 2. Configure Real AI Models (Claude / Gemini / OpenAI)

1. Copy `.env.example` to `.env` and fill in your API keys (`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`).
2. Copy or edit `team.example.yaml` (set `provider: anthropic` or `provider: gemini` per role), then run:

```powershell
.\.venv\Scripts\python.exe -m backend.cli init --team team.example.yaml
.\.venv\Scripts\python.exe -m backend.cli roles
.\.venv\Scripts\python.exe -m backend.cli run "Add a healthcheck module and unit tests" --workspace ./my_project
```

### 3. Start the FastAPI Server + React Dashboard

```powershell
# Terminal 1: API server
.\.venv\Scripts\python.exe -m backend.cli server --port 8000

# Terminal 2: React UI (dev mode)
cd frontend
npm install
npm run dev
```

Or build `frontend` (`npm run build`) so FastAPI serves the compiled UI directly at `http://127.0.0.1:8000`.

## Project memory (saves tokens on repeat work)

Each project folder gets `.agentctl/MEMORY.md` the first time you run a goal on it. It is plain markdown you can read and edit:

- **Summary**: short project digest, rebuilt only when the project structure changes (a cheap *Memory* model can write it).
- **Notes**: your own rules for the AI (always sent), e.g. "never edit legacy/".
- **Lessons**: facts learned from past runs (working test commands, repeated mistakes).
- **Reviewed & approved files**: a table of files already approved, with a content hash and the goal.

Effects: the Leader inspects far less when the memory is fresh, Staff are told which files were already approved and unchanged, and re-running the same goal does not pay for a review when the output is byte-identical to what was approved. Delete a table row, or the whole file, to force a fresh look. Turn the review reuse off with `reuse_reviewed_work: false` in the team config. Consider adding `.agentctl/` to the project's `.gitignore`.

## Self-recovery (when a Staff keeps failing)

If a Staff report is rejected twice, the Leader does not just retry the same thing:

1. **Staff meeting**: every Staff role gives a short opinion (one small call each, in parallel).
2. **Checkpoints**: the Leader splits the task into small, verifiable steps and assigns each to the best-fitting role.
3. **New Staff**: if no role fits a step, the Leader creates one and picks a model from the AIs you have connected (strong for risky logic, cheap for docs). New roles are saved with an `AUTO` badge and are never deleted automatically.
4. **Give up early** when the blocker is environmental (wrong folder, missing files), instead of burning tokens.

Settings (team config): `self_recovery`, `recovery_after_failures`, `recovery_meeting`, `max_recovery_rounds`, `max_auto_staff`. A task can be split once, so this cannot loop forever.
