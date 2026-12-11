"""Rich/Typer CLI (`agentctl`) for Leader-and-Staff agent orchestration."""

from __future__ import annotations

from pathlib import Path
import shutil
import threading
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import uvicorn

from backend.agents.orchestrator import Orchestrator
from backend.agents.roles import default_team_config, load_team_yaml
from backend.config import settings
from backend.control.conflict_guard import ConflictGuard
from backend.control.store import StateStore
from backend.models import EventLog, GoalRun, TeamConfig
from backend.providers.cli_provider import detect_installed_clis

app = typer.Typer(
    name="agentctl",
    help="Control Leader & Staff AI agents with role boundaries, file locks, and check gates.",
    no_args_is_help=True,
)
console = Console()
_print_lock = threading.Lock()


def _resolve_team(store: StateStore, team_file: Path | None) -> TeamConfig:
    if team_file is not None:
        return load_team_yaml(team_file)
    fallback = Path.cwd() / "team.example.yaml"
    loaded = store.load_team_config(fallback)
    return loaded or default_team_config()


def _print_event(_run: GoalRun, evt: EventLog) -> None:
    color = {
        "info": "cyan",
        "success": "green",
        "warn": "yellow",
        "error": "red",
    }.get(evt.level, "white")
    task_tag = f" [{evt.task_id}]" if evt.task_id else ""
    with _print_lock:
        console.print(
            f"[dim]{evt.timestamp.strftime('%H:%M:%S')}[/dim] "
            f"[bold {color}]{evt.actor}[/bold {color}]{task_tag}: {evt.message}"
        )


def _render_roles_table(team: TeamConfig) -> Table:
    table = Table(title=f"Team Hierarchy: {team.team_name}", show_lines=True)
    table.add_column("Tier", style="bold")
    table.add_column("Role ID", style="cyan")
    table.add_column("Name")
    table.add_column("Provider / Model", style="magenta")
    table.add_column("Owned Allowed Paths", style="green")
    table.add_column("Denied Paths", style="red")

    table.add_row(
        "LEADER",
        team.leader.id,
        team.leader.name,
        f"{team.leader.provider.value} / {team.leader.model}",
        ", ".join(team.leader.allowed_paths) + " (read/review)",
        ", ".join(team.leader.denied_paths) or "-",
    )
    for staff in team.staff:
        table.add_row(
            "STAFF",
            staff.id,
            staff.name,
            f"{staff.provider.value} / {staff.model}",
            ", ".join(staff.allowed_paths),
            ", ".join(staff.denied_paths) or "-",
        )
    return table


def _render_run_table(run: GoalRun) -> Table:
    table = Table(title=f"Goal Run {run.id} [{run.status.value.upper()}]", show_lines=True)
    table.add_column("Task ID", style="cyan")
    table.add_column("Staff Role", style="magenta")
    table.add_column("Owned Paths", style="green")
    table.add_column("Depends On")
    table.add_column("Status", style="bold")
    table.add_column("Check / Review")

    for task in run.tasks:
        check_info = "-"
        if task.review:
            mark = "APPROVED" if task.review.approved else "REJECTED"
            check_info = f"{mark}: {task.review.feedback[:60]}"
        elif task.verification:
            check_info = f"verify={'PASS' if task.verification.passed else 'FAIL'}"
        table.add_row(
            task.id,
            task.assigned_role_id,
            ", ".join(task.owned_paths),
            ", ".join(task.depends_on) or "-",
            task.status.value,
            check_info,
        )
    return table


@app.command()
def init(
    workspace: Path = typer.Option(Path("."), help="Target project workspace directory."),
    team_file: Path | None = typer.Option(None, "--team", help="Optional YAML team template."),
) -> None:
    """Initialize Agent Control state and team hierarchy config in the workspace."""
    ws = workspace.resolve()
    store = StateStore(settings.state_path(ws))
    team = load_team_yaml(team_file) if team_file else (
        load_team_yaml(Path.cwd() / "team.example.yaml")
        if (Path.cwd() / "team.example.yaml").exists()
        else default_team_config()
    )
    saved = store.save_team_config(team)
    console.print(Panel.fit(f"Initialized team config at:\n[bold]{saved}[/bold]", title="agentctl init"))
    console.print(_render_roles_table(team))


@app.command()
def roles(
    workspace: Path = typer.Option(Path("."), help="Workspace directory."),
    team_file: Path | None = typer.Option(None, "--team", help="Path to team YAML."),
) -> None:
    """Show the configured Leader and Staff role structure and path boundaries."""
    store = StateStore(settings.state_path(workspace.resolve()))
    team = _resolve_team(store, team_file)
    console.print(_render_roles_table(team))


@app.command()
def plan(
    goal: str = typer.Argument(..., help="Single high-level goal for the Leader to plan."),
    workspace: Path = typer.Option(Path("."), help="Target workspace directory."),
    team_file: Path | None = typer.Option(None, "--team", help="Path to team YAML."),
    verify: str = typer.Option("", help="Default verification command."),
) -> None:
    """Ask the Leader agent to decompose a goal into non-conflicting Staff tasks."""
    ws = workspace.resolve()
    store = StateStore(settings.state_path(ws))
    team = _resolve_team(store, team_file)
    orch = Orchestrator(team=team, store=store)
    run = orch.create_run(goal=goal, workspace_dir=ws)
    run = orch.plan_only(run, verify_command=verify, callback=_print_event)
    console.print(_render_run_table(run))


@app.command()
def run(
    goal: str = typer.Argument(..., help="Goal for Leader + Staff to complete and verify."),
    workspace: Path = typer.Option(Path("."), help="Target workspace directory."),
    team_file: Path | None = typer.Option(None, "--team", help="Path to team YAML."),
    verify: str = typer.Option("", help="Final verification command."),
) -> None:
    """Run the full Leader -> Staff -> Lock -> Verify -> Review pipeline for one goal."""
    ws = workspace.resolve()
    store = StateStore(settings.state_path(ws))
    team = _resolve_team(store, team_file)
    orch = Orchestrator(team=team, store=store)
    goal_run = orch.create_run(goal=goal, workspace_dir=ws)
    console.print(Panel.fit(f"[bold]{goal}[/bold]\nWorkspace: {ws}", title=f"Starting {goal_run.id}"))
    finished = orch.execute_run(goal_run, verify_command=verify, callback=_print_event)
    console.print(_render_run_table(finished))
    console.print(
        Panel.fit(
            finished.final_summary,
            title=f"Final Status: {finished.status.value.upper()}",
            border_style="green" if finished.status.value == "completed" else "red",
        )
    )


@app.command()
def demo(
    workspace: Path = typer.Option(Path("demo_workspace"), help="Clean folder for demo run."),
) -> None:
    """Run a self-contained offline Leader+Staff demo in ./demo_workspace using Mock providers."""
    ws = workspace.resolve()
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True, exist_ok=True)
    team = default_team_config()
    store = StateStore(settings.state_path(ws))
    store.save_team_config(team)
    orch = Orchestrator(team=team, store=store)
    console.print(_render_roles_table(team))
    goal_run = orch.create_run(
        goal="Build a status microservice with core module, HTML status page, pytest tests, and docs",
        workspace_dir=ws,
    )
    finished = orch.execute_run(goal_run, callback=_print_event)
    console.print(_render_run_table(finished))
    console.print(
        Panel.fit(
            f"{finished.final_summary}\nDemo files written to: {ws}",
            title=f"Demo {finished.status.value.upper()}",
            border_style="green" if finished.status.value == "completed" else "red",
        )
    )


@app.command()
def status(
    run_id: str | None = typer.Argument(None, help="Optional run ID to inspect."),
    workspace: Path = typer.Option(Path("."), help="Workspace directory."),
) -> None:
    """Inspect recent GoalRuns or a specific run's tasks and reviews."""
    store = StateStore(settings.state_path(workspace.resolve()))
    if run_id:
        goal_run = store.get_run(run_id)
        if goal_run is None:
            console.print(f"[red]Run '{run_id}' not found.[/red]")
            raise typer.Exit(code=1)
        console.print(_render_run_table(goal_run))
        return

    runs = store.list_runs()
    if not runs:
        console.print("No runs recorded yet. Try `agentctl demo` or `agentctl run \"...\"`.")
        return
    table = Table(title="Goal Runs")
    table.add_column("Run ID", style="cyan")
    table.add_column("Status", style="bold")
    table.add_column("Tasks")
    table.add_column("Goal")
    for r in runs:
        approved = sum(1 for t in r.tasks if t.status.value == "approved")
        table.add_row(r.id, r.status.value, f"{approved}/{len(r.tasks)}", r.goal[:70])
    console.print(table)


@app.command()
def locks(
    workspace: Path = typer.Option(Path("."), help="Workspace directory."),
) -> None:
    """List currently active file ownership locks."""
    store = StateStore(settings.state_path(workspace.resolve()))
    guard = ConflictGuard(store.load_locks())
    active = guard.active_locks
    if not active:
        console.print("[green]No active file locks.[/green]")
        return
    table = Table(title="Active File Locks")
    table.add_column("Path Pattern", style="yellow")
    table.add_column("Task ID", style="cyan")
    table.add_column("Owner Role", style="magenta")
    for lock in active:
        table.add_row(lock.path_pattern, lock.task_id, lock.owner_role_id)
    console.print(table)


@app.command()
def clis() -> None:
    """Detect locally installed coding CLIs (git, claude, codex, gemini, opencode)."""
    detected = detect_installed_clis()
    table = Table(title="Detected Local Coding CLIs")
    table.add_column("CLI", style="cyan")
    table.add_column("Status", style="bold")
    table.add_column("Executable Path")
    for name, info in detected.items():
        status_str = "[green]INSTALLED[/green]" if info["installed"] else "[dim]not found[/dim]"
        table.add_row(name, status_str, str(info["path"] or "-"))
    console.print(table)


@app.command()
def server(
    host: str = typer.Option("127.0.0.1", help="Bind host."),
    port: int = typer.Option(8000, help="Bind port."),
) -> None:
    """Start the FastAPI control server for the Web UI and REST/SSE API."""
    console.print(f"Starting Agent Control API on http://{host}:{port}")
    uvicorn.run("backend.api.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
