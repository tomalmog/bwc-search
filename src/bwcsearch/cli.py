"""CLI: `bwc ingest`, `bwc search`, `bwc eval`."""

from __future__ import annotations

import json
import os
from pathlib import Path

import typer

# Silence harmless model-loading noise (transformers 5.x config warnings and
# weight-loading progress bars) — it drowns the actual results in a terminal.
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
from rich.console import Console
from rich.panel import Panel

from .config import load_config
from .system import System

app = typer.Typer(add_completion=False, pretty_exceptions_show_locals=False)
console = Console()

ALL_STAGES = ["transcript", "frames", "captions", "audio_events"]


@app.command()
def ingest(
    videos: list[Path] = typer.Argument(..., help="Video files to ingest"),
    config: Path = typer.Option(None, "--config", "-c"),
    stages: str = typer.Option(",".join(ALL_STAGES), help="Comma-separated stages to run"),
):
    """Index videos: transcript, frame embeddings, VLM captions, audio events."""
    from .ingest import ingest_video

    system = System(load_config(config))
    stage_list = [s.strip() for s in stages.split(",")]
    for v in videos:
        ingest_video(system, v, stage_list)
    console.print(f"[green]Done.[/] Doc store: {len(system.docs)} docs")


@app.command()
def search(
    query: str,
    k: int = typer.Option(5, "-k"),
    config: Path = typer.Option(None, "--config", "-c"),
    no_plan: bool = typer.Option(False, "--no-plan", help="Skip LLM query planning"),
    no_verify: bool = typer.Option(False, "--no-verify", help="Skip VLM verification"),
    deep: bool = typer.Option(False, "--deep", help="Agentic search: iterative tool-use "
                              "over the indexes for hard/multi-hop queries (slower)"),
    max_frames: int = typer.Option(None, "--max-frames", help="Frames the verifier examines "
                                   "per candidate (default from config; raise for high-scrutiny "
                                   "searches at higher cost/latency)"),
):
    """Search the indexed corpus with a natural-language query."""
    cfg = load_config(config)
    if max_frames is not None:
        cfg["reranker"]["max_frames"] = max_frames
    system = System(cfg)
    if deep:
        from .agent import deep_search

        segments, meta = deep_search(system, query, k=k)
        console.print(f"[dim]agent: {meta['steps']} tool calls[/]")
        for step in meta["trace"]:
            args = {k2: v for k2, v in step["args"].items() if k2 != "segments"}
            console.print(f"  [dim]{step['tool']}({json.dumps(args)[1:-1][:90]})[/]")
    else:
        from .search import search as run_search

        segments, meta = run_search(system, query, k=k, plan=not no_plan, verify=not no_verify)

    if plan := meta.get("plan"):
        subs = ", ".join(f"[{s['modality']}] {s['text']}" for s in plan["subqueries"])
        console.print(f"[dim]plan: {subs}[/]")
    if not segments:
        console.print(Panel("[yellow]No confident matches.[/]", title="result"))
        for b in meta.get("below_threshold", []):
            console.print(f"  [dim]closest (rejected): {b['video']} {b['span']} — {b['verdict']}[/]")
        return
    for i, seg in enumerate(segments, 1):
        lines = [f"[bold]{seg.video_id}[/]  [cyan]{seg.timespan()}[/]"]
        if seg.verdict:
            lines.append(f"[green]verified:[/] {seg.verdict} [dim](conf {seg.confidence:.2f})[/]")
        for d in seg.evidence[:4]:
            if d.text:
                lines.append(f"  [dim]{d.modality} {d.timespan()}:[/] {d.text[:140]}")
        console.print(Panel("\n".join(lines), title=f"#{i}"))


@app.command("eval")
def eval_cmd(
    queries: Path = typer.Option(Path("eval/queries.yaml"), "--queries", "-q"),
    config: Path = typer.Option(None, "--config", "-c"),
    no_verify: bool = typer.Option(False, "--no-verify"),
    no_plan: bool = typer.Option(False, "--no-plan"),
):
    """Run the labeled query set and report precision/recall metrics."""
    from .evaluate import run_eval

    system = System(load_config(config))
    run_eval(system, queries, plan=not no_plan, verify=not no_verify)


if __name__ == "__main__":
    app()
