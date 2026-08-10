"""Query path: plan -> retrieve per modality -> RRF fuse -> merge into segments
-> verify/rerank -> threshold or abstain.

The planner and verifier are optional (config); with both off this degrades
gracefully to plain hybrid retrieval — which is exactly what the ablation
configs exercise.
"""

from __future__ import annotations

from collections import defaultdict

from .schema import Doc, Hit, Segment
from .system import System

MERGE_GAP_S = 20.0


def search(system: System, query: str, k: int = 5, plan: bool = True,
           verify: bool = True) -> tuple[list[Segment], dict]:
    system.retriever.index(system.docs.all())

    meta: dict = {"query": query}
    if plan and system.cfg.get("planner", {}).get("enabled", True):
        from .planner import plan_query

        qplan = plan_query(system, query)
        meta["plan"] = qplan.model_dump()
        hits_by_stream = _run_plan(system, qplan, k)
        fused = system.retriever.fuse(hits_by_stream, k * 4) if hasattr(
            system.retriever, "fuse") else _flatten(hits_by_stream, k * 4)
        candidates = _to_segments(system, fused, qplan.time_filter)
    else:
        hits = system.retriever.search(query, k * 4)
        candidates = _to_segments(system, hits, None)

    candidates = candidates[: k * 3]
    if verify and system.cfg.get("reranker", {}).get("impl", "noop") != "noop":
        plan_data = meta.get("plan", {})
        checks = list(plan_data.get("verifier_checks") or [])
        checks += [f"'{t}' must NOT be present" for t in plan_data.get("negated_terms") or []]
        if hasattr(system.reranker, "checks"):
            system.reranker.checks = checks
        candidates = system.reranker.rerank(query, candidates)
        threshold = system.cfg["reranker"].get("confidence_threshold", 0.5)
        confident = [s for s in candidates if (s.confidence or 0) >= threshold]
        meta["below_threshold"] = [
            _brief(s) for s in candidates if (s.confidence or 0) < threshold
        ][:3]
        candidates = confident
    return candidates[:k], meta


def _run_plan(system: System, qplan, k: int) -> dict[str, list[Hit]]:
    """Execute each sub-query against its modality's retriever stream."""
    from .planner import QueryPlan  # noqa: F401

    streams: dict[str, list[Hit]] = {}
    members = getattr(system.retriever, "retrievers", [system.retriever])
    by_name = {type(r).__name__: r for r in members}
    for i, sub in enumerate(qplan.subqueries):
        targets = {
            "visual": ["FrameRetriever"],
            "speech": ["BM25Retriever", "DenseTextRetriever"],
            "any": list(by_name),
        }.get(sub.modality, list(by_name))
        for t in targets:
            r = by_name.get(t)
            if r is None:
                continue
            streams[f"{i}:{t}"] = r.search(sub.text, k * 2)
    return streams


def _flatten(streams: dict[str, list[Hit]], k: int) -> list[Hit]:
    all_hits = [h for hits in streams.values() for h in hits]
    all_hits.sort(key=lambda h: h.rank)
    return all_hits[:k]


def _to_segments(system: System, hits: list[Hit], time_filter) -> list[Segment]:
    """Group hits by video, merge temporally adjacent ones into answer spans."""
    by_video: dict[str, list[tuple[Hit, Doc]]] = defaultdict(list)
    for hit in hits:
        doc = system.docs.get(hit.doc_id)
        if time_filter and not _passes_time_filter(doc, time_filter):
            continue
        by_video[doc.video_id].append((hit, doc))

    segments: list[Segment] = []
    for video_id, pairs in by_video.items():
        pairs.sort(key=lambda p: p[1].t_start)
        cluster: list[tuple[Hit, Doc]] = []
        for pair in pairs:
            if cluster and pair[1].t_start - max(d.t_end for _, d in cluster) > MERGE_GAP_S:
                segments.append(_make_segment(video_id, cluster))
                cluster = []
            cluster.append(pair)
        if cluster:
            segments.append(_make_segment(video_id, cluster))
    segments.sort(key=lambda s: -s.score)
    return segments


MIN_SEGMENT_S = 20.0


def _make_segment(video_id: str, cluster: list[tuple["Hit", "Doc"]]) -> Segment:
    t0 = min(d.t_start for _, d in cluster)
    t1 = max(d.t_end for _, d in cluster)
    # A 1-2s sliver (single frame/transcript hit) is a weak answer and starves the
    # verifier of context — pad to a minimum reviewable width.
    if t1 - t0 < MIN_SEGMENT_S:
        pad = (MIN_SEGMENT_S - (t1 - t0)) / 2
        t0, t1 = max(0.0, t0 - pad), t1 + pad
    return Segment(
        video_id=video_id,
        t_start=t0,
        t_end=t1,
        score=sum(h.score for h, _ in cluster),
        evidence=[d for _, d in sorted(cluster, key=lambda p: p[0].rank)][:8],
    )


def _passes_time_filter(doc: Doc, tf: dict) -> bool:
    lo, hi = tf.get("after", float("-inf")), tf.get("before", float("inf"))
    return doc.t_end > lo and doc.t_start < hi


def _brief(s: Segment) -> dict:
    return {"video": s.video_id, "span": s.timespan(),
            "confidence": s.confidence, "verdict": (s.verdict or "")[:160]}
