"""Unit tests for the pure logic: fusion, merging, scoring, caching, filters."""

import numpy as np
import pytest

from bwcsearch.cache import stage_key
from bwcsearch.evaluate import _matches, _tiou
from bwcsearch.registry import REGISTRY, build
from bwcsearch.retrievers.hybrid import HybridRetriever
from bwcsearch.schema import Doc, Hit, Modality, Segment
from bwcsearch.store import VectorIndex
from bwcsearch.transcribers.mlx_whisper_local import MlxWhisperTranscriber


def make_doc(i, video="v1", t0=0.0, t1=5.0, modality=Modality.TRANSCRIPT, text="hello"):
    return Doc(doc_id=f"{video}/x/{i}", video_id=video, t_start=t0, t_end=t1,
               modality=modality, text=text, source="test")


class TestRRF:
    def test_fuses_by_rank_not_score(self):
        # BM25-scale scores vs cosine-scale scores must not distort fusion
        h = HybridRetriever(retrievers=[])
        streams = {
            "a": [Hit(doc_id="d1", score=91.2, rank=1, retriever="bm25"),
                  Hit(doc_id="d2", score=44.0, rank=2, retriever="bm25")],
            "b": [Hit(doc_id="d2", score=0.71, rank=1, retriever="dense"),
                  Hit(doc_id="d3", score=0.70, rank=2, retriever="dense")],
        }
        fused = h.fuse(streams, k=3)
        assert fused[0].doc_id == "d2"  # appears in both streams -> wins
        assert fused[0].rank == 1
        assert "bm25" in fused[0].retriever and "dense" in fused[0].retriever

    def test_weights_scale_streams(self):
        h = HybridRetriever(retrievers=[None, None], weights=[10.0, 0.1])
        streams = {
            "r0": [Hit(doc_id="d1", score=1, rank=1, retriever="a")],
            "r1": [Hit(doc_id="d2", score=1, rank=1, retriever="b")],
        }
        fused = h.fuse(streams, k=2)
        assert fused[0].doc_id == "d1"

    def test_empty_streams(self):
        h = HybridRetriever(retrievers=[])
        assert h.fuse({}, k=5) == []


class TestSegmentMerge:
    def test_adjacent_hits_merge_across_gap(self):
        from bwcsearch.search import _to_segments

        class FakeSystem:
            class docs:
                _d = {
                    "v1/x/0": make_doc(0, t0=10, t1=15),
                    "v1/x/1": make_doc(1, t0=20, t1=25),   # within 20s gap -> same segment
                    "v1/x/2": make_doc(2, t0=100, t1=105),  # far -> new segment
                }

                @classmethod
                def get(cls, i):
                    return cls._d[i]

        hits = [Hit(doc_id=f"v1/x/{i}", score=1.0, rank=i + 1, retriever="t") for i in range(3)]
        segs = _to_segments(FakeSystem(), hits, None)
        assert len(segs) == 2
        spans = sorted((s.t_start, s.t_end) for s in segs)
        # Clusters are padded to the 20s minimum reviewable width
        assert spans == [(7.5, 27.5), (92.5, 112.5)]
        for t0, t1 in spans:
            assert t1 - t0 >= 20

    def test_videos_never_merge_together(self):
        from bwcsearch.search import _to_segments

        class FakeSystem:
            class docs:
                _d = {"v1/x/0": make_doc(0, video="v1"), "v2/x/0": make_doc(0, video="v2")}

                @classmethod
                def get(cls, i):
                    return cls._d[i]

        hits = [Hit(doc_id="v1/x/0", score=1, rank=1, retriever="t"),
                Hit(doc_id="v2/x/0", score=1, rank=2, retriever="t")]
        segs = _to_segments(FakeSystem(), hits, None)
        assert {s.video_id for s in segs} == {"v1", "v2"}


class TestEvalScoring:
    def test_tiou(self):
        assert _tiou(0, 10, 0, 10) == 1.0
        assert _tiou(0, 10, 5, 15) == pytest.approx(1 / 3)
        assert _tiou(0, 10, 20, 30) == 0.0

    def test_midpoint_rescues_wide_segment(self):
        # A 60s segment whose midpoint lands in a 10s truth span still counts:
        # the reviewer lands in the right place even though tIoU is low.
        seg = Segment(video_id="v1", t_start=100, t_end=160, score=1, evidence=[])
        truth = [{"video": "v1", "start": 125, "end": 135}]
        assert _matches(seg, truth)

    def test_wrong_video_never_matches(self):
        seg = Segment(video_id="v1", t_start=0, t_end=10, score=1, evidence=[])
        assert not _matches(seg, [{"video": "v2", "start": 0, "end": 10}])


class TestVectorIndex:
    def test_roundtrip_and_search(self, tmp_path):
        idx = VectorIndex(tmp_path / "v.npz")
        vecs = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])
        idx.add(["a", "b", "c"], vecs)
        reloaded = VectorIndex(tmp_path / "v.npz")
        results = reloaded.search(np.array([1.0, 0.05]), k=2)
        assert results[0][0] == "a"
        assert len(results) == 2

    def test_empty_index(self, tmp_path):
        idx = VectorIndex(tmp_path / "v.npz")
        assert idx.search(np.array([1.0, 0.0]), k=5) == []


class TestCache:
    def test_key_changes_with_config(self, tmp_path):
        f = tmp_path / "video.mp4"
        f.write_bytes(b"x" * 100)
        k1 = stage_key([f], {"impl": "mlx_whisper"})
        k2 = stage_key([f], {"impl": "openrouter"})
        assert k1 != k2
        assert stage_key([f], {"impl": "mlx_whisper"}) == k1


class TestHallucinationFilter:
    def test_silence_hallucination_dropped(self):
        t = MlxWhisperTranscriber()
        assert t._is_hallucination({"no_speech_prob": 0.9, "avg_logprob": -1.5})
        assert not t._is_hallucination({"no_speech_prob": 0.9, "avg_logprob": -0.2})

    def test_repetition_loop_dropped(self):
        t = MlxWhisperTranscriber()
        assert t._is_hallucination({"compression_ratio": 3.5})


class TestRegistry:
    def test_unknown_impl_lists_alternatives(self):
        with pytest.raises(KeyError, match="bm25"):
            build("retriever", {"impl": "nope"})

    def test_expected_seams_present(self):
        for seam in ("transcriber", "captioner", "retriever", "reranker",
                     "frame_embedder", "text_embedder", "audio_tagger"):
            assert REGISTRY[seam], f"no implementations registered for {seam}"


class TestContainmentCriterion:
    def test_bounded_containing_span_hits(self):
        seg = Segment(video_id="v1", t_start=8, t_end=93, score=1, evidence=[])
        assert _matches(seg, [{"video": "v1", "start": 0, "end": 30}])

    def test_unbounded_containing_span_misses(self):
        # Returning a 10-minute blob around the event must not count
        seg = Segment(video_id="v1", t_start=0, t_end=600, score=1, evidence=[])
        assert not _matches(seg, [{"video": "v1", "start": 100, "end": 130}])
