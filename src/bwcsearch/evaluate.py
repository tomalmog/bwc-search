"""Eval harness: labeled (query -> ground-truth spans) pairs -> precision metrics.

A prediction hits if its temporal IoU with a ground-truth span is >= 0.3, or its
midpoint lands inside the span (the "would a reviewer land in the right place"
criterion). No-answer queries score correct when the system abstains — abstention
accuracy is reported separately, since precision-on-hard-queries is the goal.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import yaml
from rich.console import Console
from rich.table import Table

from .schema import Segment, _fmt_ts
from .search import search
from .system import System

console = Console()
TIOU_THRESHOLD = 0.3


def run_eval(system: System, queries_path: Path, plan: bool = True, verify: bool = True) -> dict:
    spec = yaml.safe_load(queries_path.read_text())
    rows, per_query = [], []
    for q in spec["queries"]:
        segments, _ = search(system, q["query"], k=5, plan=plan, verify=verify)
        truth = q.get("truth", [])  # [] means a correct system returns nothing
        row = _score(q, segments, truth)
        per_query.append(row)
        rows.append(row)

    answerable = [r for r in rows if r["type"] != "no_answer"]
    no_answer = [r for r in rows if r["type"] == "no_answer"]
    metrics = {
        "P@1": _mean([r["hit@1"] for r in answerable]),
        "Hit@5": _mean([r["hit@5"] for r in answerable]),
        "MRR": _mean([r["rr"] for r in answerable]),
        "abstention_acc": _mean([r["correct_abstain"] for r in no_answer]) if no_answer else None,
        "false_abstain_rate": _mean([1.0 if r["abstained"] else 0.0 for r in answerable]),
    }

    table = Table(title="Per-query results")
    for col in ("query", "type", "expected", "top result", "hit@1", "hit@5"):
        table.add_column(col)
    for r in per_query:
        table.add_row(r["query"][:48], r["type"], r["expected"], r["got"],
                      _mark(r["hit@1"]), _mark(r["hit@5"]))
    console.print(table)
    console.print({k: (round(v, 3) if v is not None else "n/a") for k, v in metrics.items()})

    out = {"metrics": metrics, "per_query": per_query,
           "config": {"plan": plan, "verify": verify},
           "timestamp": time.strftime("%Y-%m-%d %H:%M")}
    results_path = Path("eval") / f"results-{time.strftime('%Y%m%d-%H%M%S')}.json"
    results_path.write_text(json.dumps(out, indent=2))
    console.print(f"[dim]written: {results_path}[/]")
    return out


def _score(q: dict, segments: list[Segment], truth: list[dict]) -> dict:
    qtype = q.get("type", "easy")
    abstained = len(segments) == 0
    if not truth:
        return {
            "query": q["query"], "type": "no_answer",
            "expected": "(abstain)", "got": "(abstain)" if abstained else _desc(segments[0]),
            "hit@1": 1.0 if abstained else 0.0, "hit@5": 1.0 if abstained else 0.0,
            "rr": None, "correct_abstain": 1.0 if abstained else 0.0, "abstained": abstained,
        }
    hits = [_matches(s, truth) for s in segments[:5]]
    first_hit = next((i for i, h in enumerate(hits) if h), None)
    return {
        "query": q["query"], "type": qtype,
        "expected": "; ".join(f"{t['video']} {_fmt_ts(t['start'])}-{_fmt_ts(t['end'])}" for t in truth),
        "got": _desc(segments[0]) if segments else "(abstain)",
        "hit@1": 1.0 if hits and hits[0] else 0.0,
        "hit@5": 1.0 if first_hit is not None else 0.0,
        "rr": 1.0 / (first_hit + 1) if first_hit is not None else 0.0,
        "correct_abstain": None, "abstained": abstained,
    }


def _matches(seg: Segment, truth: list[dict]) -> bool:
    """A hit is any of: tIoU >= 0.3; prediction midpoint inside truth; or a
    bounded prediction (<= 2 min) covering >= 70% of the truth span — a reviewer
    playing that clip sees the event, which is the point."""
    for t in truth:
        if seg.video_id != t["video"]:
            continue
        if _tiou(seg.t_start, seg.t_end, t["start"], t["end"]) >= TIOU_THRESHOLD:
            return True
        mid = (seg.t_start + seg.t_end) / 2
        if t["start"] <= mid <= t["end"]:
            return True
        inter = max(0.0, min(seg.t_end, t["end"]) - max(seg.t_start, t["start"]))
        truth_dur = max(t["end"] - t["start"], 1e-9)
        if inter / truth_dur >= 0.7 and seg.t_end - seg.t_start <= 120:
            return True
    return False


def _tiou(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0


def _desc(seg: Segment) -> str:
    return f"{seg.video_id} {seg.timespan()}"


def _mean(vals: list) -> float | None:
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def _mark(v: float) -> str:
    return "[green]✓[/]" if v else "[red]✗[/]"
