"""Deep search: an agentic loop over the same indexes the fast path uses.

For multi-hop or compositional queries ("the stop where the driver was
cooperative until asked to exit"), one-shot retrieval underfits. Here an LLM
gets the indexes as tools — search each modality, read context around a moment,
actually look at frames — and iterates until it can answer with evidence or
concludes nothing matches. This is the Deep Video Discovery pattern (NeurIPS'25)
on our index substrate.

Same output contract as fast search: Segments with timestamps + evidence, or
abstention. The agent never invents timestamps — every span it returns must come
from a tool result.
"""

from __future__ import annotations

import json

from .openrouter import chat, client, image_part
from .schema import Doc, Segment
from .system import System

MAX_STEPS = 20

SYSTEM_PROMPT = """\
You are an investigator searching a corpus of police body-worn camera videos.
Answer the user's query by finding the exact video segments that match.

Rules:
- Use the tools to search and inspect. Modalities have different strengths:
  transcript = what was said (verbatim); captions = what happened visually
  (machine descriptions); frames = raw visual similarity; look_at_moment = ground
  truth pixels for verification.
- ALWAYS verify a candidate with look_at_moment before including it in your answer,
  unless the transcript alone fully proves the match.
- Timestamps in your final answer MUST come from tool results, never from memory.
- Be strict: a look-alike is not a match. If nothing matches, return an empty list —
  that is a correct answer, not a failure.
- Iterate: broaden or reword sub-queries if a modality returns nothing useful.

When done, call finish() with your verified segments."""

TOOLS = [
    {"type": "function", "function": {
        "name": "search",
        "description": "Search one index. Returns top matches with video ids, timestamps, and text.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"},
            "index": {"type": "string", "enum": ["transcript", "captions", "frames", "audio_events"],
                      "description": "transcript=spoken words; captions=visual event descriptions; frames=visual similarity to a scene description; audio_events=non-speech sounds"},
            "k": {"type": "integer", "default": 8},
        }, "required": ["query", "index"]}}},
    {"type": "function", "function": {
        "name": "read_context",
        "description": "Read the transcript and captions around a moment in a video.",
        "parameters": {"type": "object", "properties": {
            "video_id": {"type": "string"},
            "t_start": {"type": "number"}, "t_end": {"type": "number"},
        }, "required": ["video_id", "t_start", "t_end"]}}},
    {"type": "function", "function": {
        "name": "look_at_moment",
        "description": "Look at actual video frames from a moment and answer a question about what is visible.",
        "parameters": {"type": "object", "properties": {
            "video_id": {"type": "string"},
            "t_start": {"type": "number"}, "t_end": {"type": "number"},
            "question": {"type": "string"},
        }, "required": ["video_id", "t_start", "t_end", "question"]}}},
    {"type": "function", "function": {
        "name": "finish",
        "description": "Return the final answer: verified matching segments (empty list if nothing matches).",
        "parameters": {"type": "object", "properties": {
            "segments": {"type": "array", "items": {"type": "object", "properties": {
                "video_id": {"type": "string"},
                "t_start": {"type": "number"}, "t_end": {"type": "number"},
                "confidence": {"type": "number"},
                "reason": {"type": "string", "description": "one sentence citing the evidence"},
            }, "required": ["video_id", "t_start", "t_end", "confidence", "reason"]}},
        }, "required": ["segments"]}}},
]


def deep_search(system: System, query: str, k: int = 5) -> tuple[list[Segment], dict]:
    system.retriever.index(system.docs.all())
    tools = _AgentTools(system)
    model = system.cfg.get("agent", {}).get("model", "google/gemini-3-flash-preview")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f'Query: "{query}"'},
    ]
    trace = []
    for _ in range(MAX_STEPS):
        resp = client().chat.completions.create(
            model=model, messages=messages, tools=TOOLS, temperature=0.0, max_tokens=2048,
        )
        msg = resp.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            # Model answered in prose without finish(); nudge it once, then stop.
            messages.append({"role": "user", "content": "Call finish() with your segments."})
            continue
        done = None
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments or "{}")
            name = call.function.name
            trace.append({"tool": name, "args": args})
            if name == "finish":
                done = args.get("segments", [])
                result = "ok"
            else:
                result = tools.run(name, args)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
        if done is not None:
            return _to_segments(done, k, tools), {"query": query, "steps": len(trace), "trace": trace}

    # Budget exhausted: force a conclusion from what was gathered rather than
    # silently abstaining — the agent must commit to its best-supported answer.
    messages.append({"role": "user", "content":
                     "You are out of investigation budget. Call finish() NOW with the segments "
                     "your evidence best supports (empty only if you truly found nothing)."})
    resp = client().chat.completions.create(
        model=model, messages=messages, tools=TOOLS, temperature=0.0, max_tokens=2048,
        tool_choice={"type": "function", "function": {"name": "finish"}},
    )
    for call in resp.choices[0].message.tool_calls or []:
        if call.function.name == "finish":
            done = json.loads(call.function.arguments or "{}").get("segments", [])
            trace.append({"tool": "finish", "args": {"forced": True}})
            return _to_segments(done, k, tools), {"query": query, "steps": len(trace),
                                                  "trace": trace, "note": "budget-forced finish"}
    return [], {"query": query, "steps": len(trace), "trace": trace, "note": "no conclusion"}


def _to_segments(done: list[dict], k: int, tools: "_AgentTools") -> list[Segment]:
    segments = [
        Segment(
            video_id=s["video_id"], t_start=float(s["t_start"]), t_end=float(s["t_end"]),
            score=float(s.get("confidence", 0.5)), confidence=float(s.get("confidence", 0.5)),
            verdict=s.get("reason", ""), evidence=tools.evidence_for(s),
        )
        for s in done[:k]
    ]
    segments.sort(key=lambda s: -(s.confidence or 0))
    return segments


class _AgentTools:
    def __init__(self, system: System):
        self.system = system

    def run(self, name: str, args: dict) -> str:
        try:
            if name == "search":
                return self._search(args["query"], args["index"], int(args.get("k", 8)))
            if name == "read_context":
                return self._read_context(args["video_id"], args["t_start"], args["t_end"])
            if name == "look_at_moment":
                return self._look(args["video_id"], args["t_start"], args["t_end"], args["question"])
            return f"unknown tool {name}"
        except Exception as e:
            return f"tool error: {e}"

    def _search(self, query: str, index: str, k: int) -> str:
        members = getattr(self.system.retriever, "retrievers", [self.system.retriever])
        by_name = {type(r).__name__: r for r in members}
        target = {"transcript": "BM25Retriever", "captions": "DenseTextRetriever",
                  "frames": "FrameRetriever", "audio_events": "BM25Retriever"}.get(index)
        retriever = by_name.get(target) or members[0]
        hits = retriever.search(query, k)
        if index in ("transcript", "captions", "audio_events"):
            wanted = {"transcript"} if index == "transcript" else (
                {"audio_event"} if index == "audio_events" else {"caption", "event"})
            hits = [h for h in hits if self.system.docs.get(h.doc_id).modality in wanted][:k]
        if not hits:
            return "no results"
        lines = []
        for h in hits:
            d = self.system.docs.get(h.doc_id)
            text = d.text[:200] if d.text else "(frame)"
            lines.append(f"{d.video_id} {d.t_start:.0f}-{d.t_end:.0f}s [{d.modality}] {text}")
        return "\n".join(lines)

    def _read_context(self, video_id: str, t0: float, t1: float) -> str:
        pad = 15.0
        docs = [d for d in self.system.docs.all()
                if d.video_id == video_id and d.modality in ("transcript", "caption")
                and d.t_end > t0 - pad and d.t_start < t1 + pad]
        docs.sort(key=lambda d: (d.t_start, d.modality))
        return "\n".join(
            f"{d.t_start:.0f}-{d.t_end:.0f}s [{d.modality}] {d.text[:220]}" for d in docs[:40]
        ) or "no context found"

    def _look(self, video_id: str, t0: float, t1: float, question: str) -> str:
        frames = self._frames_between(video_id, t0, t1, max_frames=6)
        if not frames:
            return "no frames available for that span"
        content = [{"type": "text", "text":
                    f"Frames from {video_id}, {t0:.0f}-{t1:.0f}s. Question: {question}\n"
                    "Answer factually from what is visible; say 'not visible' if it is not."}]
        content += [image_part(p) for p in frames]
        model = self.system.cfg.get("agent", {}).get("model", "google/gemini-3-flash-preview")
        return chat(model, [{"role": "user", "content": content}], max_tokens=300)

    def _frames_between(self, video_id: str, t0: float, t1: float, max_frames: int) -> list:
        from pathlib import Path

        docs = [d for d in self.system.docs.by_modality("frame")
                if d.video_id == video_id and t0 <= d.t_start <= t1 and "path" in d.extra]
        docs.sort(key=lambda d: d.t_start)
        paths = [Path(d.extra["path"]) for d in docs if Path(d.extra["path"]).exists()]
        if len(paths) > max_frames:
            step = len(paths) / max_frames
            paths = [paths[int(i * step)] for i in range(max_frames)]
        return paths

    def evidence_for(self, s: dict) -> list[Doc]:
        t0, t1 = float(s["t_start"]), float(s["t_end"])
        docs = [d for d in self.system.docs.all()
                if d.video_id == s["video_id"] and d.modality in ("transcript", "caption")
                and d.t_end > t0 and d.t_start < t1]
        docs.sort(key=lambda d: d.t_start)
        return docs[:6]
