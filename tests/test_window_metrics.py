"""window_metrics (retrieve_candidates): hit-rate vs mean-recall, lát cắt dev."""

import importlib.util
import json
import zlib
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load():
    spec = importlib.util.spec_from_file_location("retrieve_mod", SCRIPTS / "retrieve_candidates.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_single_gold_hit_equals_recall():
    mod = _load()
    out = mod.window_metrics({"q1": ["a", "b", "c"]}, {"q1": {"b"}}, (3, 2))
    assert out[3] == {"recall": 1.0, "hit_rate": 1.0, "n": 1}
    assert out[2] == {"recall": 1.0, "hit_rate": 1.0, "n": 1}
    out = mod.window_metrics({"q1": ["a", "b", "c"]}, {"q1": {"z"}}, (3,))
    assert out[3] == {"recall": 0.0, "hit_rate": 0.0, "n": 1}


def test_multi_gold_hit_vs_recall_diverge():
    # 2 golds, lọt 1 → hit 1.0 nhưng recall 0.5 (đây là chỗ tên cũ gây nhầm).
    mod = _load()
    out = mod.window_metrics({"q1": ["a", "b", "c"]}, {"q1": {"b", "z"}}, (3,))
    assert out[3]["hit_rate"] == 1.0
    assert out[3]["recall"] == 0.5
    assert out[3]["n"] == 1


def test_empty_gold_skipped_and_cutoff_respected():
    mod = _load()
    out = mod.window_metrics(
        {"q1": ["a", "b", "c"], "q2": ["a", "b", "c"]},
        {"q1": set(), "q2": {"c"}},
        (2, 3),
    )
    assert out[2]["n"] == 1
    assert out[2]["hit_rate"] == 0.0  # c ngoài top-2
    assert out[3]["hit_rate"] == 1.0
    assert out[3]["recall"] == 1.0


def test_mean_over_questions():
    mod = _load()
    out = mod.window_metrics(
        {"q1": ["a", "x"], "q2": ["y", "b"], "q3": ["m", "n"]},
        {"q1": {"a", "b"}, "q2": {"b"}, "q3": {"z"}},
        (2,),
    )
    # q1: 1/2, q2: 1/1, q3: 0 → mean = (0.5+1+0)/3 = 0.5; hit 2/3.
    assert abs(out[2]["recall"] - 0.5) < 1e-9
    assert abs(out[2]["hit_rate"] - 2 / 3) < 1e-9
    assert out[2]["n"] == 3


class _FakeModel:
    dim = 16

    def encode(self, texts, **kwargs):
        vecs = []
        for text in texts:
            rng = np.random.RandomState(zlib.crc32(text.encode("utf-8")))
            vecs.append(rng.randn(self.dim).astype(np.float32))
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return np.asarray(vecs) / np.maximum(norms, 1e-12)


def _stub_retriever():
    from legal.indexing.dense import DenseRetriever

    retriever = DenseRetriever({"model": "fake", "embed_dim": 0})
    rng = np.random.RandomState(0)
    embeddings = rng.randn(9, _FakeModel.dim).astype(np.float32)
    embeddings /= np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
    retriever.embeddings = embeddings
    retriever.chunk_document_indices = np.asarray([0, 0, 1, 1, 1, 2, 2, 3, 4], dtype=np.int32)
    retriever.num_documents = 5
    retriever.index = None
    retriever._load_model = lambda: _FakeModel()
    return retriever


def test_score_all_batch_matches_singles():
    retriever = _stub_retriever()
    queries = ["câu hỏi một", "câu hỏi hai dài hơn", "q3"]
    batched = retriever.score_all_batch(queries, candidate_k=3, batch_size=2)
    assert len(batched) == 3
    for query, vec in zip(queries, batched):
        single = retriever.score_all(query, candidate_k=3)
        assert np.allclose(vec, single, atol=1e-6)
    assert retriever.score_all_batch([], candidate_k=3) == []


def test_pipeline_rank_accepts_dense_scores():
    # Khóa facade passthrough (từng crash kernel: HybridRanker có param mới
    # nhưng RetrievalPipeline.rank không chuyển tiếp).
    import inspect

    from legal.retrieval.pipeline import RetrievalPipeline

    assert "dense_scores" in inspect.signature(RetrievalPipeline.rank).parameters


def test_merge_parts_interleaves_shards(tmp_path):
    mod = _load()
    # shard 0 giữ questions[0::2], shard 1 giữ questions[1::2] → gộp stream ra
    # thứ tự gốc (JSONL, không giữ records trong RAM — fix OOM -9).
    questions = [f"q{i}" for i in range(5)]
    parts = []
    for shard in range(2):
        part = tmp_path / f"part{shard}.jsonl"
        with part.open("w", encoding="utf-8") as handle:
            for qid in questions[shard::2]:
                handle.write(json.dumps(
                    {"question_id": qid, "docs": [{"document_id": f"d{qid}"}],
                     "candidates": []}) + "\n")
        parts.append(part)
    out = tmp_path / "merged.jsonl"
    assert mod._merge_parts_to_file(parts, out) == 5
    merged = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [rec["question_id"] for rec in merged] == questions
    assert merged[0]["docs"][0]["document_id"] == "dq0"
    rankings = mod._read_rankings(out)
    assert rankings["q3"] == ["dq3"]


def test_cleanup_parts_removes_only_parts(tmp_path):
    import logging

    mod = _load()
    keep = tmp_path / "keep.jsonl"
    keep.write_text("{}\n", encoding="utf-8")
    parts = [tmp_path / f"part{i}.jsonl" for i in range(2)]
    for part in parts:
        part.write_text("{}\n", encoding="utf-8")
    mod._cleanup_parts(parts, logging.getLogger("test"))
    assert not parts[0].exists() and not parts[1].exists()
    assert keep.exists()
    mod._cleanup_parts([tmp_path / "missing.jsonl"], logging.getLogger("test"))
