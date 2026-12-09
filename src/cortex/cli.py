from __future__ import annotations

import asyncio

import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from cortex.config import settings
from cortex.core.orchestrator import CortexCognitiveOrchestrator

app = typer.Typer(
    name="cortex",
    help="Cortex v2.1 Enterprise - Autonomous Multi-Agent Cognitive Architecture CLI.",
    add_completion=False,
)
console = Console()


@app.command("run")
def run_objective(
    objective: str = typer.Argument(..., help="Objective or task for the Cortex multi-agent system."),
    session_id: str = typer.Option(None, "--session", help="Reuse a session id for episodic continuity."),
    as_json: bool = typer.Option(False, "--json", help="Print the full execution response as JSON instead of rich tables."),
) -> None:
    """Execute a complex objective through the Cortex DAG Planner, ReAct Sub-Agents, and Reflexion Critic."""
    orchestrator = CortexCognitiveOrchestrator()
    if not as_json:
        console.print(Panel(f"[bold cyan]Objective:[/bold cyan] {objective}", title="Cortex v2.1 Cognitive Engine"))

    response = asyncio.run(orchestrator.run(objective, session_id=session_id))

    if as_json:
        console.print_json(data=response.model_dump())
        return

    plan_table = Table(title="Execution DAG Plan")
    plan_table.add_column("Node ID", style="cyan")
    plan_table.add_column("Role", style="magenta")
    plan_table.add_column("Title", style="white")
    plan_table.add_column("Status", style="green")

    for node in response.plan.nodes:
        plan_table.add_row(node.id, node.assigned_role.value, node.title, node.status.value)
    console.print(plan_table)

    trace_table = Table(title="Cognitive Step Traces")
    trace_table.add_column("Step", style="yellow")
    trace_table.add_column("Agent", style="magenta")
    trace_table.add_column("Thought / Action Summary", style="white")

    for t in response.traces:
        trace_table.add_row(str(t.step_index), t.agent_role.value, t.thought)
    console.print(trace_table)

    console.print(Panel(response.final_answer, title="[bold green]Verified Deliverable[/bold green]"))
    console.print(
        f"[dim]Session: {response.session_id} | Latency: {response.total_latency_ms}ms | Tokens: {response.total_tokens_used}[/dim]"
    )


@app.command("serve")
def serve_api(
    host: str = typer.Option(settings.host, help="Bind host"),
    port: int = typer.Option(settings.port, help="Bind port"),
    reload: bool = typer.Option(False, help="Enable auto-reload"),
) -> None:
    """Launch the FastAPI REST & WebSocket server."""
    uvicorn.run("cortex.api.server:app", host=host, port=port, reload=reload)


@app.command("stats")
def memory_stats() -> None:
    """Inspect Hierarchical Memory and Knowledge Graph metrics."""
    orchestrator = CortexCognitiveOrchestrator()
    st = orchestrator.memory.stats()
    console.print_json(data=st)


if __name__ == "__main__":
    app()
