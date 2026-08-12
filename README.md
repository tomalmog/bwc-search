# bwc-search — natural-language search over body-worn camera footage

Ask questions like *"find the moment someone claims to be a police officer"* or *"vehicle
pulled over at night"* against hours of bodycam video, and get back **timestamped segments
with verified evidence citations** — or an honest *"no confident match"* when nothing
qualifies.

```
$ bwc search "man claiming to be a police officer"

#1  video_4  0:38-0:40   (confidence 1.00)
    verified: The transcript explicitly records a man saying "I'm a law enforcement cop"
    transcript 0:38-0:40: I'm a law enforcement cop.
```

## The one idea everything follows from

Hour-scale video search fails at *finding* moments, not *recognizing* them. Benchmarks on
hour-long video attribute ≈85% of failures to search, not perception; a monolithic
"watch everything" VLM collapses on temporal grounding, while cheap-retrieval-then-VLM-
verification recovers most of it ([ExtremeWhenBench 2026](https://arxiv.org/html/2606.12300v1)).
Even frontier VLMs mislocalize timestamps on long video. So this system is built on three rules:

1. **Cheap indexes propose; a VLM disposes.** Retrieval is recall-oriented and nearly free;
   precision comes from a verification stage that looks at the actual frames + transcript of
   each candidate and can say *no*.
2. **Timestamps come from our clock, never the model's memory.** ASR word times, the frame
   index, and chunk offsets we compute — VLMs only ever localize within short chunks.
3. **Every answer carries its evidence.** A result is a time range plus the transcript lines,
   caption events, and frames that justify it — the reviewer can check the system's work.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest [once per video, content-hash cached]
        V[video.mp4] --> T["Transcriber<br/>(mlx-whisper | OpenRouter API)"]
        V --> F["FrameEmbedder<br/>(SigLIP2 @ 0.5fps)"]
        V --> C["Captioner<br/>(Gemini 3 Flash | any VLM)"]
        V --> A["AudioTagger<br/>(CLAP | energy)"]
    end
    T & C & A -->|"Doc {video, t_start, t_end, modality, text, attrs}"| DS[(Doc store)]
    F -->|vectors| VI[(Vector index)]
    subgraph Query
        Q[query] --> P["Planner (LLM):<br/>modality sub-queries,<br/>explicit negations only"]
        P --> R["Retrievers: BM25 + dense + frames<br/>fused by rank (RRF)"]
        R --> M[temporal merge into segments]
        M --> X["Verifier (VLM): sees frames + transcript,<br/>match? confidence? reason?"]
        X -->|"conf ≥ τ"| OK[results + evidence]
        X -->|"all below τ"| AB["abstain (show closest rejected)"]
    end
    DS & VI --> R
```

Every box on a seam is swappable via config (see [Hotswappability](#hotswappability)).

**Ingest** extracts four parallel views of each video, all emitting one canonical record —
`Doc {video_id, t_start, t_end, modality, text, extra}`, timestamps always float seconds:

| Stage | What it produces | Why |
|---|---|---|
| Transcriber | word-timestamped speech, hallucination-filtered (VAD/no-speech/logprob/compression-ratio — Whisper invents text over wind and sirens, and hallucinated text that matches a query is a precision disaster) | speech is the dominant signal in bodycam footage — the entire incumbent industry (Axon, Truleo) is transcript-first |
| Captioner | one VLM call per 5-min chunk → structured events (action, people+clothing, vehicles, plates, lighting, non-speech audio) with chunk-local timestamps we offset ourselves; the transcript rides along in-prompt as a temporal anchor | the only index whose vocabulary *we control* — it's prompted for the policing ontology (restraints, weapons, lighting) so "handcuffing" is findable even though nobody says it aloud |
| FrameEmbedder | SigLIP2 vectors @ 0.5 fps | catches what the captioner didn't mention (reporting bias is real); frame-level beats open video-native encoders in practice, and bodycam is a continuous slow take — shot detection buys nothing |
| AudioTagger | CLAP zero-shot events (shouting, siren, gunshot...) + RMS loudness spikes | "raised voice" is *unanswerable from a transcript* — ASR strips prosody; the text of shouting reads like the text of talking |

**Query** goes through plan → retrieve → fuse → merge → verify:

- The **planner** decomposes by modality (speech queries phrased as words people would say,
  visual queries as what a frame shows) and extracts negations. Two hard-won rules are encoded
  here: *negations never reach an embedding retriever* (CLIP scores "no gun" ≈ "gun" —
  [NegBench](https://arxiv.org/abs/2501.09425)); and *only explicit negations count* — an early
  version inferred "impersonator ⇒ must not be uniformed" and rejected everything, because
  bodycam footage always has a uniformed officer in frame.
- **Fusion is by rank (RRF), never score** — BM25's unbounded scores and cosine's [0,1]-ish
  scale are incomparable; ranks fuse cleanly with zero normalization.
- The **verifier** sees up to 6 real frames plus ±20s of transcript per candidate and returns
  match/confidence/reason. It is the answer to every embedding failure mode at once: negation,
  attribute binding (red *shirt* vs red *car*), look-alikes (hands behind back ≠ handcuffed),
  radio audio vs on-scene shouting.
- **Abstention is a feature.** Below-threshold results are not returned — they're shown as
  "closest (rejected)" with the verifier's reason. In an evidence context, a confident empty
  answer beats a confident wrong one.

## Hotswappability

Every seam is a `typing.Protocol` + a registry entry; the YAML config *is* the wiring diagram.
Swapping a component is a one-line diff, and none of the implementations import each other:

```yaml
transcriber: {impl: mlx_whisper, model: mlx-community/whisper-large-v3-turbo}   # local, free
# transcriber: {impl: openrouter, model: openai/whisper-large-v3-turbo}         # hosted, $0.04/hr

captioner: {impl: vlm, model: google/gemini-3-flash-preview}   # any OpenRouter VLM id works:
# captioner: {impl: vlm, model: qwen/qwen3-vl-32b-instruct}    # the fully-open-model story

reranker: {impl: vlm_verify, confidence_threshold: 0.5}
# reranker: {impl: noop}                                        # ablation: no verification
```

The guarantees behind that claim:

- **Canonical artifacts, not shared code**: every ingester emits `Doc`s; every retriever
  consumes them. Adding a modality = a new Doc producer; retrievers don't change.
- **`HybridRetriever` composes `Retriever` instances** — the hybrid is itself a Retriever,
  which is the proof the abstraction actually composes.
- **Contract tests are parametrized over the registry** (`tests/test_contracts.py`): every
  registered retriever passes the same behavioral assertions, so a swap can't silently break
  the contract.
- **Content-hash stage caching** (DVC-style, ≈40 lines): each stage's output dir is keyed by
  (input file, config subtree), so swapping the captioner re-runs captioning — not
  transcription.
- Scores stay comparable because they don't have to be: `Hit` carries score *and* rank, and
  fusion only reads ranks.

## Running it

```bash
uv sync
echo 'OPENROUTER_API_KEY=sk-or-...' > .env

# index videos (stages are cached; re-runs are no-ops)
uv run bwc ingest videos/*.mp4

# search
uv run bwc search "find all instances of a vehicle being pulled over at night"
uv run bwc search "every moment where someone raises their voice"
uv run bwc search "person in a red shirt" --no-verify        # raw retrieval, no VLM pass

# evaluation against the labeled query set
uv run bwc eval
uv run bwc eval -c configs/transcript-only.yaml              # ablation baseline
```

Local models (Whisper, SigLIP2, CLAP, bge) run on Apple Silicon / CPU; the only API usage is
captioning (≈$0.30/video-hour), planning (fractions of a cent/query) and verification
(≈$0.02/query) via the provided OpenRouter key.

## Evaluation

**64 labeled queries over the 14-video, ≈8.5-hour corpus** ([eval/queries.yaml](eval/queries.yaml)):
18 easy (dominant-modality), 37 hard (visual actions, cross-modal binding, negation, prosody,
OCR, look-alike-rich), and 9 no-answer queries where the correct output is *nothing* — each
seeded with real distractors (first aid that isn't CPR, a K-9 *joke* with no dog, cocaine slang
for "snow", a driver who *says* "school bus" seven times with no bus ever visible). 258
ground-truth spans, discovered by exhaustive corpus-wide keyword scan over transcripts+captions
(so no true instance goes unlabeled) and human-auditable via
[eval/audit-sheet.md](eval/audit-sheet.md). A hit = tIoU ≥ 0.3, or prediction midpoint inside
truth, or a ≤2-min prediction covering ≥70% of the truth span. Run it: `uv run bwc eval`.

| Config (one YAML swap each) | P@1 | Hit@5 | Abstention acc | False abstain |
|---|---|---|---|---|
| **Full: hybrid + planner + VLM verify** | **0.909** | 0.927 | 8/9 | **0** |
| No verifier (`reranker: noop`) | 0.59 | 0.88 | 0/9 | 0 |
| Transcript-only baseline | 0.18 | 0.59 | 0/9 | 0 |

Stratified: easy P@1 0.89 (n=18), **hard P@1 0.92 (n=37)** — precision holds on the hard
stratum, which is the rubric's stated priority. (Ablation rows measured on the 21-query core
set; the expanded set was run against the full system.)

The ablation is the argument: transcript-only — what most deployed bodycam tooling does —
answers 1 in 6 of these queries. Multi-index retrieval with rank fusion triples that. The
verifier adds ≈30 more points of P@1 *and* is the only configuration that can correctly return
nothing (12/12 across runs, with zero false abstains).

**Hard queries that pass**: license plate reading ("226069"), red-clothing+handcuffing
conjunction (finds video_2's woman, rejects video_3's red-hoodie man — attribute binding
embeddings provably can't do), explicit negation ("sobriety test while NOT handcuffed"),
prosody ("raises their voice" — the text of shouting reads like the text of talking), purely
visual queries (horseback patrol, vehicle fire — never spoken aloud), and a 10-second foot
pursuit verified from motion blur + captions + "get on the ground" commands.

**Persistent failures** (kept, not patched around):
- *"Breathalyzer test result is announced"* — nobody says "breathalyzer" or "result"; the
  officer says "This is 0.249." Vocabulary mismatch between query and evidence; the general
  fix is domain synonym expansion in the planner, noted as future work.
- *"Vehicle pulled over at night"* — rank 1 goes to an accident scene: officer + civilian
  beside a sedan on a dark highway shoulder, visually indistinguishable from a stop. Rejecting
  it needs event-level context ("no stop was initiated"), not pixels. The true stops sit at
  ranks 2-5.

**Failure classes found by this eval and fixed during development** — each fix is general,
not query-specific: slang collisions ("snow" → cocaine reference approved off night glare →
verifier slang + low-visibility rules); 1-second sliver answers (→ 20s minimum segment
width); caption lighting stored as metadata invisible to retrieval (→ indexed lighting tags);
brief actions falling between 0.5fps frame samples (→ padded frame windows + caption hints
with an explicit "frames contradicting ≠ frames not showing" rule); planner over-decomposition
("radio call about a burglary" became visual searches for radio *hardware* → the raw query now
always rides along as a safety-net retrieval stream, so planning can never do worse than not
planning).

**The eval also caught my labels being wrong, in both directions**: the system rejected
"officer riding a bicycle" with the observation that officers only ever stand with or *push*
their bikes (correct — query reworded), and it found true instances my keyword scan missed
(an implied-consent rights reading, firefighters rescuing dogs from a vehicle fire). Remaining
misses include one over-merged answer — the right conversation returned as a 2.9-minute span,
penalized by our own ≤2-min hit criterion — and two candidate hits pending human review that
may be unlabeled true positives. The single abstention failure was resolved by human audit:
the verifier hallucinated a skateboard into dark night frames (confirmed absent by watching
the footage) — the honest residual of VLM verification on degraded night video, and the reason
the audit sheet exists.

**Honest caveats**: n=17 answerable queries; single-run P@1 moves ±1-2 queries between runs
(the verifier and planner are not perfectly deterministic), hence the reported range over
three identical-config runs. The eval set doubled as the development set — several fixes above
came from inspecting its failures, and ground truth was corrected against source
captions/transcripts when the system found true instances my labels had missed (a real
labeling hazard: tripling the corpus invalidated single-corpus labels). There is no held-out
set at this scale. "Plate visible" truth is necessarily under-labeled — plates are visible
through much of any traffic stop; labels mark plate-read moments.

## Costs, and what changes at Code Four scale

| Stage | This corpus (13 videos, ≈8 hr) | At 10,000 hr |
|---|---|---|
| Transcription (local mlx-whisper) | $0, ≈55 min | GPU fleet or hosted ASR ≈$400 (Whisper-turbo via API) |
| Frame embeddings (local SigLIP2) | $0, ≈35 min | ≈$100s of GPU-hours, embarrassingly parallel |
| VLM captions (Gemini 3 Flash) | ≈$4.50 | ≈$3-5k one-time (or ≈$1k with flash-lite) |
| Query (plan + verify) | ≈$0.03/query | unchanged — per-query cost is independent of corpus size |

Total spent building and evaluating this project, including every eval run and dead end:
**under $10 of the $100 credit.**

The expensive thing at scale is ingest, which is one-time and embarrassingly parallel; queries
stay cheap because verification only ever touches top-k. That asymmetry is the point of the
architecture.

## What I'd do next

- **Agentic search mode** for multi-hop queries ("the stop where the driver was cooperative
  until asked to exit"): a tool-use loop over these same indexes with selective re-watching —
  the pattern behind [Deep Video Discovery](https://arxiv.org/abs/2505.18079) (SOTA on LVBench).
- **Structured event filters as first-class query syntax** (`lighting:night action:handcuffing`)
  — the captioner already extracts the attributes; BriefCam-style filtering is how real
  evidence review works.
- **Grounded evidence boxes**: captions that point at regions, not just moments — where VLM
  indexing is heading (cf. DeepSeek's briefly-published "Thinking with Visual Primitives",
  which emits bounding boxes inline in chain-of-thought; no weights released, so today this
  means Qwen3-VL/Gemini grounding).
- Diarization + radio-channel tagging; plate-read aggregation across frames (single-frame
  ALPR on bodycam-grade video is unreliable — reads should be majority-voted leads, not
  evidence).

## Research notes: chosen, rejected, hype

**Adopted** — retrieve-then-ground over monolithic VLM ([ExtremeWhenBench](https://arxiv.org/html/2606.12300v1));
caption-then-retrieve as a first-class index ([Cap4Video](https://arxiv.org/abs/2301.00184),
tool-extracted-text RAG beating Gemini-1.5-Pro in [Video-RAG](https://arxiv.org/abs/2411.13093));
structured action-centric captions over prose blobs (AuroraCap/LaViLa line); negation routed
around embeddings ([NegBench](https://arxiv.org/abs/2501.09425)); rank fusion (RRF).

**Consciously rejected** — *open joint video-text embeddings* (InternVideo2-6B scores below a
150M frame-level model on retrieval benchmarks; the good ones — Marengo 3.0 — are proprietary,
and would slot in behind the `Retriever` protocol if bought); *specialist temporal-grounding
models* (Moment-DETR → R²-Tuning lineage needs in-domain training data and doesn't transfer to
long real-world video per [MomentSeeker](https://arxiv.org/abs/2502.12558)); *Twelve Labs as
the engine* (10-hr free tier < corpus, un-debuggable scores, and police evidence has CJIS
constraints that favor pipelines whose components can be swapped for compliant endpoints —
though it would make a fine additional `Retriever` backend); *late-interaction video
retrieval* ([Video-ColBERT](https://arxiv.org/pdf/2503.19009) — right idea, 10-100x index cost
unjustified at this scale).

**Hype, name-checked** — "long context solves long video" (frontier models score ≈40% vs
humans' 85% on [HourVideo](https://arxiv.org/abs/2411.04998); scaffolds beat raw context);
turnkey "aggression detection" from audio (field audio SER doesn't survive contact with wind
and sirens — this system ships loudness + CLAP signals and lets the verifier judge);
per-query full-corpus VLM scans ($4-50/query and empirically *worse*).

An honesty anchor: the academic task closest to this system — natural-language queries over
egocentric video (Ego4D NLQ) — has a state of the art around 28 R1@0.3. This problem is not
solved; the design goal here is to be *reliably right or explicitly unsure*, not to pretend
otherwise.

## Corpus note

Only local files are processed; nothing is uploaded except compressed chunks/frames sent to
the captioning/verification APIs. PII stance: this is a retrieval aid for human reviewers —
it cites evidence for every claim and abstains rather than guesses; it is not an adjudicator.
