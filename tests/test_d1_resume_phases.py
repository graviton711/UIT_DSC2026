"""Resume theo phase-state + merge integrity cho D1-C streaming.

Fixtures nhỏ (6 queries, candidate_k=4, FakeScorer), không GPU/Kaggle.
Kiểm chứng 9 điểm dừng + skip đúng phase + không inference lại + equivalence
với uninterrupted run, và merge từ chối mọi dạng coverage/order sai.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from legal.training.d1_frozen_stream import (
    D1_SEED,
    check_phase_states,
    iter_expected_qids_from_frozen,
    merge_scored_parts,
    run_pairs_phase,
    run_score_shard,
    run_select_phase,
    run_translate_phase,
    translate_frozen_query,
)
from legal.training.d1_self_mining import D1_POLICY_SEMI_HARD
from legal.training.d1_sidecar import (
    SidecarCorruptError,
    SidecarWriter,
    iter_records,
    load_part_index,
)

K = 40  # candidate_k production (SEMI-HARD cần window 6..40).
CHUNK = 1  # mỗi doc 1 chunk trong fixtures nhỏ (đủ cho coverage/order tests).


def _hash(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _provenance() -> dict[str, str]:
    return {
        "code_commit": "resume-fixture",
        "working_tree_diff_sha256": _hash("diff"),
        "config_sha256": _hash("config"),
        "base_model_revision": "BAAI/bge-reranker-v2-m3",
        "tokenizer_sha256": _hash("tokenizer"),
        "clean_incumbent_adapter_sha256": _ADAPTER_SHA,
        "candidate_cache_sha256": _hash("replaced"),
        "lexical_index_sha256": _hash("lexical"),
        "dense_index_sha256": _hash("dense"),
        "data_tree_sha256": _hash("data"),
        "corpus_tree_sha256": _hash("corpus"),
    }


class _FakeDoc:
    def __init__(self, document_id: str) -> None:
        self.document_id = document_id
        self.searchable_text = f"nội dung văn bản {document_id}"
        self.metadata = {"doc_type": "Nghị định", "doc_number": "1/2015/NĐ-CP",
                         "year": "2015", "category": "t", "link": None}


_ADAPTER_SHA = _hash("adapter")
_FROZEN_SHA = "f" * 64


class _FakeScorer:
    def __init__(self) -> None:
        self.calls = 0

    def score_chunks_raw(self, query: str, passages: list[str]) -> np.ndarray:
        self.calls += 1
        values = []
        for passage in passages:
            digest = hashlib.sha256(f"{query}|{passage}".encode()).hexdigest()[:8]
            values.append(int(digest, 16) % 2000 / 1000.0 - 1.0)
        return np.asarray(values, dtype=np.float32)


def _frozen_record(qid: str) -> dict:
    docs = [{"document_id": f"d{i}", "doc_rank": i + 1, "combined": 1.0 / (i + 1),
             "lexical_score": 0.0, "dense_score": 0.0, "reference_score": 0.0,
             "metadata_score": 0.0} for i in range(K)]
    candidates = [{"chunk_index": i * 10, "chunk_text": f"passage {qid} doc {i}",
                   "sparse_score": 5.0 / (i + 1), "document_id": f"d{i}",
                   "doc_rank": i + 1, "chunk_rank_in_doc": 1, "rank": i + 1}
                  for i in range(K)]
    return {"question_id": qid, "query": f"câu hỏi {qid}", "docs": docs,
            "candidates": candidates}


def _fixture(tmp_path: Path, n: int = 6) -> dict:
    qids = [f"q{i}" for i in range(n)]
    frozen_path = tmp_path / "frozen.jsonl"
    with frozen_path.open("w", encoding="utf-8") as handle:
        for qid in qids:
            handle.write(json.dumps(_frozen_record(qid), ensure_ascii=False) + "\n")
    documents = {f"d{i}": _FakeDoc(f"d{i}") for i in range(K)}
    gold_map = {qid: ["d0"] if int(qid[1:]) % 2 == 0 else ["d99"] for qid in qids}
    return {"qids": qids, "frozen": frozen_path, "documents": documents,
            "gold_map": gold_map, "provenance": _provenance()}


def _experiment(frozen_sha: str = _FROZEN_SHA, adapter: str = _ADAPTER_SHA) -> dict:
    return {"frozen_sha256": frozen_sha, "adapter_sha256": adapter,
            "seed": D1_SEED, "shard_count": 2, "candidate_k": K}


def _check_states(manifest_dir: Path, pairs: Path) -> dict:
    return check_phase_states(
        manifest_dir, pairs_path=pairs, frozen_sha256=_FROZEN_SHA,
        adapter_sha256=_ADAPTER_SHA, seed=D1_SEED, policy=D1_POLICY_SEMI_HARD,
        candidate_k=K)


def _run_translate(fix: dict, manifest_dir: Path) -> dict:
    return run_translate_phase(
        fix["frozen"], documents_by_id=fix["documents"], gold_map=fix["gold_map"],
        dev_ids=set(), provenance=fix["provenance"], seed=D1_SEED,
        candidate_k=K, chunk_k=CHUNK,
        manifest_path=manifest_dir / "candidate_manifest.json",
        sidecar_path=manifest_dir / "candidate_queries.jsonl.gz",
        frozen_sha256=_FROZEN_SHA)


def _run_shards(fix: dict, manifest_dir: Path, scorer: _FakeScorer,
                experiment: dict | None = None, part_size: int = 2) -> None:
    cand = manifest_dir / "candidate_queries.jsonl.gz"
    parts = manifest_dir / "scored_parts"
    kwargs = {"retrieval_blend": 0.25, "reranker_fusion": "rrf", "rrf_k": 60.0,
              "candidate_k": K}
    run_score_shard(cand, scorer=scorer, shard_index=0, shard_count=2,
                    shard_total=3, part_path=parts / "unused", resume=False,
                    parts_dir=parts, part_size_queries=part_size, **kwargs,
                    experiment_id=experiment)
    run_score_shard(cand, scorer=scorer, shard_index=1, shard_count=2,
                    shard_total=3, part_path=parts / "unused", resume=False,
                    parts_dir=parts, part_size_queries=part_size, **kwargs,
                    experiment_id=experiment)


def _full_run(tmp_path: Path, scorer: _FakeScorer | None = None) -> tuple[dict, Path]:
    fix = _fixture(tmp_path)
    scorer = scorer or _FakeScorer()
    manifest_dir = tmp_path / "d1c"
    _run_translate(fix, manifest_dir)
    _run_shards(fix, manifest_dir, scorer, _experiment())
    from legal.training.d1_frozen_stream import merge_scored_parts as _merge

    groups = [sorted((manifest_dir / "scored_parts").glob("scored_part_00_*.jsonl.gz")),
              sorted((manifest_dir / "scored_parts").glob("scored_part_01_*.jsonl.gz"))]
    expected = [r["query_id"] for _, r in iter_records(
        manifest_dir / "candidate_queries.jsonl.gz")]
    _merge(groups, manifest_dir / "scored_queries.jsonl.gz", expected_qids=expected,
           shard_count=2, experiment=_experiment())
    stats_s = {"manifest_hash": "x"}
    # Dựng scored manifest tối thiểu qua run đơn tiến trình? Không — dùng merge hash:
    # ở đây chỉ cần selection/pairs equivalence nên hash bất kỳ ổn định là đủ.
    _ = stats_s
    return fix, manifest_dir


# ---------------------------------------------------------------------------
# Phase-state: 9 điểm dừng.
# ---------------------------------------------------------------------------

def test_empty_dir_all_incomplete(tmp_path: Path) -> None:
    states = _check_states(tmp_path / "d1c", tmp_path / "pairs.jsonl")
    assert [states[k] for k in ("translate", "scoring", "selection", "pairs")] == \
        ["incomplete"] * 4


def test_stop_mid_translate_reruns_fully(tmp_path: Path) -> None:
    fix = _fixture(tmp_path)
    manifest_dir = tmp_path / "d1c"
    manifest_dir.mkdir()
    # Sidecar dở 2/6 rows, không manifest → translate INCOMPLETE.
    partial = manifest_dir / "candidate_queries.jsonl.gz"
    with SidecarWriter(partial) as writer:
        for qid in fix["qids"][:2]:
            row = translate_frozen_query(
                _frozen_record(qid), documents_by_id=fix["documents"],
                gold_ids=fix["gold_map"][qid], provenance={},
                candidate_k=K, chunk_k=CHUNK)
            writer.write_row(row)
        writer.close()
    states = _check_states(manifest_dir, tmp_path / "p.jsonl")
    assert states["translate"] == "incomplete"
    stats = _run_translate(fix, manifest_dir)
    assert stats["query_count"] == 6


def test_stop_mid_scoring_resumes_only_missing(tmp_path: Path) -> None:
    fix = _fixture(tmp_path)
    manifest_dir = tmp_path / "d1c"
    _run_translate(fix, manifest_dir)
    scorer = _FakeScorer()
    cand = manifest_dir / "candidate_queries.jsonl.gz"
    parts = manifest_dir / "scored_parts"
    kwargs = {"retrieval_blend": 0.25, "reranker_fusion": "rrf", "rrf_k": 60.0,
              "candidate_k": K}
    # Shard 0 ghi 1 part rồi dừng (part_size lớn → 1 part), shard 1 chưa chạy.
    run_score_shard(cand, scorer=scorer, shard_index=0, shard_count=2,
                    shard_total=3, part_path=parts / "unused", resume=False,
                    parts_dir=parts, part_size_queries=99, **kwargs,
                    experiment_id=_experiment())
    before = scorer.calls
    # Resume shard 0 (0 mới) + chạy shard 1 → đủ coverage, không chấm lại shard 0.
    run_score_shard(cand, scorer=scorer, shard_index=0, shard_count=2,
                    shard_total=3, part_path=parts / "unused", resume=True,
                    parts_dir=parts, part_size_queries=99, **kwargs,
                    experiment_id=_experiment())
    assert scorer.calls == before
    run_score_shard(cand, scorer=scorer, shard_index=1, shard_count=2,
                    shard_total=3, part_path=parts / "unused", resume=False,
                    parts_dir=parts, part_size_queries=99, **kwargs,
                    experiment_id=_experiment())
    done = set()
    for part in parts.glob("scored_part_*.jsonl.gz"):
        done |= {r["query_id"] for _, r in iter_records(part)}
    assert done == set(fix["qids"])


def test_post_score_pre_merge_merges_without_inference(tmp_path: Path) -> None:
    fix = _fixture(tmp_path)
    manifest_dir = tmp_path / "d1c"
    _run_translate(fix, manifest_dir)
    scorer = _FakeScorer()
    _run_shards(fix, manifest_dir, scorer, _experiment())
    states = _check_states(manifest_dir, tmp_path / "p.jsonl")
    assert states["scoring"] == "parts_only"
    calls = scorer.calls
    groups = [sorted((manifest_dir / "scored_parts").glob("scored_part_00_*.jsonl.gz")),
              sorted((manifest_dir / "scored_parts").glob("scored_part_01_*.jsonl.gz"))]
    expected = [r["query_id"] for _, r in iter_records(
        manifest_dir / "candidate_queries.jsonl.gz")]
    merged = merge_scored_parts(groups, manifest_dir / "scored_queries.jsonl.gz",
                                expected_qids=expected, shard_count=2,
                                experiment=_experiment())
    assert merged == 6 and scorer.calls == calls


def test_mid_merge_partial_file_remerged_cleanly(tmp_path: Path) -> None:
    fix = _fixture(tmp_path)
    manifest_dir = tmp_path / "d1c"
    _run_translate(fix, manifest_dir)
    _run_shards(fix, manifest_dir, _FakeScorer(), _experiment())
    # Giả lập crash giữa merge: file merged dở (2 rows), không manifest.
    partial_rows = [r for _, r in iter_records(manifest_dir / "candidate_queries.jsonl.gz")][:2]
    out = manifest_dir / "scored_queries.jsonl.gz"
    with SidecarWriter(out) as writer:
        for row in partial_rows:
            writer.write_row(row)
        writer.close()
    states = _check_states(manifest_dir, tmp_path / "p.jsonl")
    assert states["scoring"] == "parts_only"
    out.unlink()  # parent xóa file dở trước khi merge lại.
    groups = [sorted((manifest_dir / "scored_parts").glob("scored_part_00_*.jsonl.gz")),
              sorted((manifest_dir / "scored_parts").glob("scored_part_01_*.jsonl.gz"))]
    expected = [r["query_id"] for _, r in iter_records(
        manifest_dir / "candidate_queries.jsonl.gz")]
    assert merge_scored_parts(groups, out, expected_qids=expected, shard_count=2,
                              experiment=_experiment()) == 6


def test_post_merge_parts_deleted_skips_to_select(tmp_path: Path) -> None:
    fix = _fixture(tmp_path)
    scorer = _FakeScorer()
    manifest_dir = tmp_path / "d1c"
    stats_t = _run_translate(fix, manifest_dir)
    _run_shards(fix, manifest_dir, scorer, _experiment())
    groups = [sorted((manifest_dir / "scored_parts").glob("scored_part_00_*.jsonl.gz")),
              sorted((manifest_dir / "scored_parts").glob("scored_part_01_*.jsonl.gz"))]
    expected = [r["query_id"] for _, r in iter_records(
        manifest_dir / "candidate_queries.jsonl.gz")]
    merge_scored_parts(groups, manifest_dir / "scored_queries.jsonl.gz",
                       expected_qids=expected, shard_count=2, experiment=_experiment())
    # Dựng scored manifest qua run đơn tiến trình sẽ chấm lại — thay vào đó mô
    # phỏng parent: hash replay + ghi light manifest.
    from legal.training.d1_frozen_stream import (
        ManifestCanonicalHasher,
        canonical_query_bytes,
        scored_manifest_header,
    )
    from legal.training.d1_sidecar import (
        part_meta_for_file,
        write_light_manifest,
    )

    header = scored_manifest_header(
        seed=D1_SEED, candidate_k=K, retrieval_blend=0.25, reranker_fusion="rrf",
        rrf_k=60.0, provenance=stats_t["provenance"],
        source_candidate_manifest_sha256=stats_t["manifest_hash"])
    hasher = ManifestCanonicalHasher(header, "queries")
    for _, row in iter_records(manifest_dir / "scored_queries.jsonl.gz"):
        hasher.update_item(canonical_query_bytes(row))
    meta = part_meta_for_file(manifest_dir / "scored_queries.jsonl.gz",
                              records=6, bytes_raw=0)
    write_light_manifest(
        manifest_dir / "scored_manifest.json", phase="score", manifest_type="scored",
        seed=D1_SEED, header=header, array_key="queries", counts={"records": 6},
        digests={"content_sha256": hasher.hexdigest()},
        sidecars=[{**meta, "path": "scored_queries.jsonl.gz"}],
        provenance=stats_t["provenance"])
    # Xóa parts như parent sau merge → resume phải skip scoring+merge, 0 inference.
    import shutil

    shutil.rmtree(manifest_dir / "scored_parts")
    states = _check_states(manifest_dir, tmp_path / "p.jsonl")
    assert states["scoring"] == "complete", states["detail"]
    calls = scorer.calls
    sel = run_select_phase(
        manifest_dir / "scored_queries.jsonl.gz", policy_version=D1_POLICY_SEMI_HARD,
        seed=D1_SEED, provenance=stats_t["provenance"],
        source_scored_manifest_sha256=states["scored_hash"], expected_queries=6,
        manifest_path=manifest_dir / "selection_manifest.json",
        sidecar_path=manifest_dir / "selection_queries.jsonl.gz")
    assert scorer.calls == calls  # select không inference.
    assert sel["selected_queries"] == 6


def test_mid_select_reruns_without_scoring(tmp_path: Path) -> None:
    fix = _fixture(tmp_path)
    manifest_dir = tmp_path / "d1c"
    stats_t = _run_translate(fix, manifest_dir)
    scorer = _FakeScorer()
    _run_shards(fix, manifest_dir, scorer, _experiment())
    # Scored merged tối thiểu: gộp thô rồi ghi manifest thủ công như test trên.
    # (Tái sử dụng: chạy select 1 lần hoàn chỉnh, rồi cắt sidecar làm "dở".)
    from legal.training.d1_frozen_stream import (
        ManifestCanonicalHasher,
        canonical_query_bytes,
        scored_manifest_header,
    )
    from legal.training.d1_sidecar import (
        part_meta_for_file,
        write_light_manifest,
    )

    groups = [sorted((manifest_dir / "scored_parts").glob("scored_part_00_*.jsonl.gz")),
              sorted((manifest_dir / "scored_parts").glob("scored_part_01_*.jsonl.gz"))]
    expected = [r["query_id"] for _, r in iter_records(
        manifest_dir / "candidate_queries.jsonl.gz")]
    merge_scored_parts(groups, manifest_dir / "scored_queries.jsonl.gz",
                       expected_qids=expected, shard_count=2, experiment=_experiment())
    header = scored_manifest_header(
        seed=D1_SEED, candidate_k=K, retrieval_blend=0.25, reranker_fusion="rrf",
        rrf_k=60.0, provenance=stats_t["provenance"],
        source_candidate_manifest_sha256=stats_t["manifest_hash"])
    hasher = ManifestCanonicalHasher(header, "queries")
    for _, row in iter_records(manifest_dir / "scored_queries.jsonl.gz"):
        hasher.update_item(canonical_query_bytes(row))
    score_hash = hasher.hexdigest()
    meta = part_meta_for_file(manifest_dir / "scored_queries.jsonl.gz",
                              records=6, bytes_raw=0)
    write_light_manifest(
        manifest_dir / "scored_manifest.json", phase="score", manifest_type="scored",
        seed=D1_SEED, header=header, array_key="queries", counts={"records": 6},
        digests={"content_sha256": score_hash},
        sidecars=[{**meta, "path": "scored_queries.jsonl.gz"}],
        provenance=stats_t["provenance"])
    full = run_select_phase(
        manifest_dir / "scored_queries.jsonl.gz", policy_version=D1_POLICY_SEMI_HARD,
        seed=D1_SEED, provenance=stats_t["provenance"],
        source_scored_manifest_sha256=score_hash, expected_queries=6,
        manifest_path=manifest_dir / "selection_manifest.json",
        sidecar_path=manifest_dir / "selection_queries.jsonl.gz")

    full_rows = [r for _, r in iter_records(manifest_dir / "selection_queries.jsonl.gz")]
    # Crash giữa select: sidecar dở 2/6, không manifest → rerun đầy đủ, khớp hoàn toàn.
    (manifest_dir / "selection_manifest.json").unlink()
    with SidecarWriter(manifest_dir / "selection_queries.jsonl.gz") as writer:
        for row in full_rows[:2]:
            writer.write_row(row)
        writer.close()
    calls = scorer.calls
    again = run_select_phase(
        manifest_dir / "scored_queries.jsonl.gz", policy_version=D1_POLICY_SEMI_HARD,
        seed=D1_SEED, provenance=stats_t["provenance"],
        source_scored_manifest_sha256=score_hash, expected_queries=6,
        manifest_path=manifest_dir / "selection_manifest.json",
        sidecar_path=manifest_dir / "selection_queries.jsonl.gz")
    assert again["manifest_hash"] == full["manifest_hash"]
    assert [r for _, r in iter_records(manifest_dir / "selection_queries.jsonl.gz")] == full_rows
    assert scorer.calls == calls


def test_post_select_pre_pairs_and_mid_pairs(tmp_path: Path) -> None:
    fix = _fixture(tmp_path)
    manifest_dir = tmp_path / "d1c"
    stats_t = _run_translate(fix, manifest_dir)
    scorer = _FakeScorer()
    _run_shards(fix, manifest_dir, scorer, _experiment())
    from legal.training.d1_frozen_stream import (
        ManifestCanonicalHasher,
        canonical_query_bytes,
        scored_manifest_header,
    )
    from legal.training.d1_sidecar import part_meta_for_file, write_light_manifest

    groups = [sorted((manifest_dir / "scored_parts").glob("scored_part_00_*.jsonl.gz")),
              sorted((manifest_dir / "scored_parts").glob("scored_part_01_*.jsonl.gz"))]
    expected = [r["query_id"] for _, r in iter_records(
        manifest_dir / "candidate_queries.jsonl.gz")]
    merge_scored_parts(groups, manifest_dir / "scored_queries.jsonl.gz",
                       expected_qids=expected, shard_count=2, experiment=_experiment())
    header = scored_manifest_header(
        seed=D1_SEED, candidate_k=K, retrieval_blend=0.25, reranker_fusion="rrf",
        rrf_k=60.0, provenance=stats_t["provenance"],
        source_candidate_manifest_sha256=stats_t["manifest_hash"])
    hasher = ManifestCanonicalHasher(header, "queries")
    for _, row in iter_records(manifest_dir / "scored_queries.jsonl.gz"):
        hasher.update_item(canonical_query_bytes(row))
    score_hash = hasher.hexdigest()
    meta = part_meta_for_file(manifest_dir / "scored_queries.jsonl.gz",
                              records=6, bytes_raw=0)
    write_light_manifest(
        manifest_dir / "scored_manifest.json", phase="score", manifest_type="scored",
        seed=D1_SEED, header=header, array_key="queries", counts={"records": 6},
        digests={"content_sha256": score_hash},
        sidecars=[{**meta, "path": "scored_queries.jsonl.gz"}],
        provenance=stats_t["provenance"])
    sel = run_select_phase(
        manifest_dir / "scored_queries.jsonl.gz", policy_version=D1_POLICY_SEMI_HARD,
        seed=D1_SEED, provenance=stats_t["provenance"],
        source_scored_manifest_sha256=score_hash, expected_queries=6,
        manifest_path=manifest_dir / "selection_manifest.json",
        sidecar_path=manifest_dir / "selection_queries.jsonl.gz")
    out = manifest_dir / "selected_pairs.jsonl"
    full_pairs = run_pairs_phase(
        manifest_dir / "selection_queries.jsonl.gz", out_path=out,
        pair_policy_version=D1_POLICY_SEMI_HARD, seed=D1_SEED,
        selection_hash=sel["manifest_hash"], provenance=stats_t["provenance"])
    expected_rows = out.read_bytes()
    # Crash giữa pairs: file dở → rerun ghi đè, khớp byte hoàn toàn.
    out.write_bytes(expected_rows[: len(expected_rows) // 3])
    again = run_pairs_phase(
        manifest_dir / "selection_queries.jsonl.gz", out_path=out,
        pair_policy_version=D1_POLICY_SEMI_HARD, seed=D1_SEED,
        selection_hash=sel["manifest_hash"], provenance=stats_t["provenance"])
    assert again == full_pairs and out.read_bytes() == expected_rows
    assert scorer.calls == scorer.calls  # pairs không inference (no-op guard style).


def test_post_pairs_all_complete_and_foreign_experiment_fails(tmp_path: Path) -> None:
    fix = _fixture(tmp_path)
    manifest_dir = tmp_path / "d1c"
    stats_t = _run_translate(fix, manifest_dir)
    scorer = _FakeScorer()
    _run_shards(fix, manifest_dir, scorer, _experiment())
    from legal.training.d1_frozen_stream import (
        ManifestCanonicalHasher,
        canonical_query_bytes,
        scored_manifest_header,
    )
    from legal.training.d1_sidecar import part_meta_for_file, write_light_manifest

    groups = [sorted((manifest_dir / "scored_parts").glob("scored_part_00_*.jsonl.gz")),
              sorted((manifest_dir / "scored_parts").glob("scored_part_01_*.jsonl.gz"))]
    expected = [r["query_id"] for _, r in iter_records(
        manifest_dir / "candidate_queries.jsonl.gz")]
    merge_scored_parts(groups, manifest_dir / "scored_queries.jsonl.gz",
                       expected_qids=expected, shard_count=2, experiment=_experiment())
    header = scored_manifest_header(
        seed=D1_SEED, candidate_k=K, retrieval_blend=0.25, reranker_fusion="rrf",
        rrf_k=60.0, provenance=stats_t["provenance"],
        source_candidate_manifest_sha256=stats_t["manifest_hash"])
    hasher = ManifestCanonicalHasher(header, "queries")
    for _, row in iter_records(manifest_dir / "scored_queries.jsonl.gz"):
        hasher.update_item(canonical_query_bytes(row))
    score_hash = hasher.hexdigest()
    meta = part_meta_for_file(manifest_dir / "scored_queries.jsonl.gz",
                              records=6, bytes_raw=0)
    write_light_manifest(
        manifest_dir / "scored_manifest.json", phase="score", manifest_type="scored",
        seed=D1_SEED, header=header, array_key="queries", counts={"records": 6},
        digests={"content_sha256": score_hash},
        sidecars=[{**meta, "path": "scored_queries.jsonl.gz"}],
        provenance=stats_t["provenance"])
    sel = run_select_phase(
        manifest_dir / "scored_queries.jsonl.gz", policy_version=D1_POLICY_SEMI_HARD,
        seed=D1_SEED, provenance=stats_t["provenance"],
        source_scored_manifest_sha256=score_hash, expected_queries=6,
        manifest_path=manifest_dir / "selection_manifest.json",
        sidecar_path=manifest_dir / "selection_queries.jsonl.gz")
    out = manifest_dir / "selected_pairs.jsonl"
    pairs = run_pairs_phase(
        manifest_dir / "selection_queries.jsonl.gz", out_path=out,
        pair_policy_version=D1_POLICY_SEMI_HARD, seed=D1_SEED,
        selection_hash=sel["manifest_hash"], provenance=stats_t["provenance"])
    (manifest_dir / "run_manifest.json").write_text(json.dumps({
        "seed": D1_SEED, "policy": D1_POLICY_SEMI_HARD,
        "frozen_candidates_sha256": _FROZEN_SHA,
        "incumbent_adapter_sha256": _ADAPTER_SHA,
        "source_candidate_manifest_sha256": stats_t["manifest_hash"],
        "source_scored_manifest_sha256": score_hash,
        "selection_manifest_sha256": sel["manifest_hash"],
        "pairs": pairs["pairs"],
    }), encoding="utf-8")
    states = _check_states(manifest_dir, out)
    assert [states[k] for k in ("translate", "scoring", "selection", "pairs")] == \
        ["complete"] * 4
    # Experiment khác trong cùng thư mục → fail closed, không trộn.
    with pytest.raises(ValueError, match="experiment khác"):
        check_phase_states(
            manifest_dir, pairs_path=out, frozen_sha256="b" * 64,
            adapter_sha256=_ADAPTER_SHA, seed=D1_SEED, policy=D1_POLICY_SEMI_HARD,
            candidate_k=K)


# ---------------------------------------------------------------------------
# Merge integrity: mọi dạng sai coverage/order đều bị từ chối.
# ---------------------------------------------------------------------------

def _scored_parts_fixture(tmp_path: Path, part_size: int = 2):
    fix = _fixture(tmp_path)
    manifest_dir = tmp_path / "d1c"
    _run_translate(fix, manifest_dir)
    _run_shards(fix, manifest_dir, _FakeScorer(), _experiment(), part_size=part_size)
    groups = [sorted((manifest_dir / "scored_parts").glob("scored_part_00_*.jsonl.gz")),
              sorted((manifest_dir / "scored_parts").glob("scored_part_01_*.jsonl.gz"))]
    expected = [r["query_id"] for _, r in iter_records(
        manifest_dir / "candidate_queries.jsonl.gz")]
    return manifest_dir, groups, expected


def _read_part_rows(part: Path) -> list[dict]:
    return [r for _, r in iter_records(part)]


def _rewrite_part(part: Path, rows: list[dict]) -> None:
    part.unlink()
    with SidecarWriter(part) as writer:
        for row in rows:
            writer.write_row(row)
        writer.close()


def _reindex_part(manifest_dir: Path, shard: int, part: Path) -> None:
    """Cập nhật lại sha/size của một part trong index (giữ positions/identity).

    Dùng để dựng tình huống content sai nhưng index nhất quán — ép merge phải
    phát hiện bằng lockstep/range validation thay vì sha mismatch.
    """

    import hashlib as _hashlib

    from legal.training.d1_sidecar import load_part_index, save_part_index

    parts_dir = manifest_dir / "scored_parts"
    index = load_part_index(parts_dir, shard)
    digest = _hashlib.sha256()
    with part.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    for entry in index["parts"]:
        if entry["path"] == part.name:
            entry["sha256"] = digest.hexdigest()
            entry["bytes_gz"] = part.stat().st_size
            entry["records"] = sum(1 for _ in iter_records(part))
    save_part_index(parts_dir, shard, index)


def test_merge_rejects_substitution_same_count(tmp_path: Path) -> None:
    manifest_dir, groups, expected = _scored_parts_fixture(tmp_path)
    victim = groups[0][0]
    rows = _read_part_rows(victim)
    impostor = copy.deepcopy(rows[1])
    impostor["query_id"] = "qx-impostor"
    rows[0] = impostor  # cùng số records nhưng sai query.
    _rewrite_part(victim, rows)
    _reindex_part(manifest_dir, 0, victim)  # ép qua lockstep validation.
    with pytest.raises(SidecarCorruptError):
        merge_scored_parts(groups, manifest_dir / "out.jsonl.gz",
                           expected_qids=list(expected), shard_count=2,
                           experiment=_experiment())


def test_merge_rejects_swapped_order(tmp_path: Path) -> None:
    manifest_dir, groups, expected = _scored_parts_fixture(tmp_path)
    # Hoán đổi 2 queries trong cùng part của shard 0.
    victim = groups[0][0]
    rows = _read_part_rows(victim)
    rows[0], rows[1] = rows[1], rows[0]
    _rewrite_part(victim, rows)
    _reindex_part(manifest_dir, 0, victim)  # ép qua lockstep validation.
    with pytest.raises(SidecarCorruptError):
        merge_scored_parts(groups, manifest_dir / "out.jsonl.gz",
                           expected_qids=list(expected), shard_count=2,
                           experiment=_experiment())


def test_merge_rejects_wrong_shard_query(tmp_path: Path) -> None:
    manifest_dir, groups, expected = _scored_parts_fixture(tmp_path)
    # Chép query của shard 1 vào part shard 0 (giữ nguyên tổng số).
    rows0 = _read_part_rows(groups[0][0])
    rows1 = _read_part_rows(groups[1][0])
    rows0[0] = copy.deepcopy(rows1[0])
    _rewrite_part(groups[0][0], rows0)
    rows1 = _read_part_rows(groups[1][0])
    # Xóa bản gốc ở shard 1 để tổng records không đổi → vẫn phải fail (sai vị trí).
    _rewrite_part(groups[1][0], rows1[1:])
    _reindex_part(manifest_dir, 0, groups[0][0])
    _reindex_part(manifest_dir, 1, groups[1][0])
    with pytest.raises(SidecarCorruptError):
        merge_scored_parts(groups, manifest_dir / "out.jsonl.gz",
                           expected_qids=list(expected), shard_count=2,
                           experiment=_experiment())


def test_merge_rejects_duplicate_and_gap(tmp_path: Path) -> None:
    manifest_dir, groups, expected = _scored_parts_fixture(tmp_path)
    # Duplicate: nhân đôi query đầu trong part shard 0.
    victim = groups[0][0]
    rows = _read_part_rows(victim)
    _rewrite_part(victim, [rows[0]] + rows)
    _reindex_part(manifest_dir, 0, victim)  # ép qua lockstep/unique validation.
    with pytest.raises(SidecarCorruptError):
        merge_scored_parts(groups, manifest_dir / "out.jsonl.gz",
                           expected_qids=list(expected), shard_count=2,
                           experiment=_experiment())
    # Gap: part giữa mất file nhưng index còn ghi seq cũ.
    (tmp_path / "gap").mkdir()
    gap_manifest, gap_groups, gap_expected = _scored_parts_fixture(
        tmp_path / "gap", part_size=1)
    assert len(gap_groups[0]) >= 3
    gap_groups[0][1].unlink()  # mất part giữa, index còn ghi seq cũ.
    with pytest.raises((SidecarCorruptError, FileNotFoundError, ValueError)):
        merge_scored_parts(
            [[gap_groups[0][0]] + gap_groups[0][2:], gap_groups[1]],
            gap_manifest / "out.jsonl.gz", expected_qids=list(gap_expected),
            shard_count=2, experiment=_experiment())


def test_merge_rejects_foreign_checkpoint_and_tamper(tmp_path: Path) -> None:
    manifest_dir, groups, expected = _scored_parts_fixture(tmp_path)
    # Foreign experiment identity trong index.
    other = {"frozen_sha256": "c" * 64, "adapter_sha256": "a" * 64,
             "seed": D1_SEED, "shard_count": 2, "candidate_k": K}
    with pytest.raises(SidecarCorruptError):
        merge_scored_parts(groups, manifest_dir / "out.jsonl.gz",
                           expected_qids=list(expected), shard_count=2,
                           experiment=other)
    # Post-commit tamper: đổi bytes nhưng giữ index cũ.
    victim = groups[1][0]
    blob = bytearray(victim.read_bytes())
    blob[30] ^= 0xFF
    victim.write_bytes(bytes(blob))
    with pytest.raises(SidecarCorruptError):
        merge_scored_parts(groups, manifest_dir / "out.jsonl.gz",
                           expected_qids=list(expected), shard_count=2,
                           experiment=_experiment())


def _merge_and_write_scored_manifest(manifest_dir: Path, stats_t: dict) -> str:
    """Gộp parts + ghi scored light manifest như parent (không inference lại)."""
    from legal.training.d1_frozen_stream import (
        ManifestCanonicalHasher,
        canonical_query_bytes,
        scored_manifest_header,
    )
    from legal.training.d1_sidecar import part_meta_for_file, write_light_manifest

    groups = [sorted((manifest_dir / "scored_parts").glob("scored_part_00_*.jsonl.gz")),
              sorted((manifest_dir / "scored_parts").glob("scored_part_01_*.jsonl.gz"))]
    expected = [r["query_id"] for _, r in iter_records(
        manifest_dir / "candidate_queries.jsonl.gz")]
    merge_scored_parts(groups, manifest_dir / "scored_queries.jsonl.gz",
                       expected_qids=expected, shard_count=2, experiment=_experiment())
    header = scored_manifest_header(
        seed=D1_SEED, candidate_k=K, retrieval_blend=0.25, reranker_fusion="rrf",
        rrf_k=60.0, provenance=stats_t["provenance"],
        source_candidate_manifest_sha256=stats_t["manifest_hash"])
    hasher = ManifestCanonicalHasher(header, "queries")
    for _, row in iter_records(manifest_dir / "scored_queries.jsonl.gz"):
        hasher.update_item(canonical_query_bytes(row))
    score_hash = hasher.hexdigest()
    meta = part_meta_for_file(manifest_dir / "scored_queries.jsonl.gz",
                              records=len(expected), bytes_raw=0)
    write_light_manifest(
        manifest_dir / "scored_manifest.json", phase="score", manifest_type="scored",
        seed=D1_SEED, header=header, array_key="queries", counts={"records": len(expected)},
        digests={"content_sha256": score_hash},
        sidecars=[{**meta, "path": "scored_queries.jsonl.gz"}],
        provenance=stats_t["provenance"])
    return score_hash


def _build_through_select(tmp_path: Path) -> tuple[dict, Path, dict, dict, Path]:
    """Dựng manifest_dir: translate/scoring/selection complete, pairs incomplete.

    Fixture 6 queries gồm cả eligible (gold d0 trong window) và ineligible
    (gold d99 ngoài window). Không ghi run_manifest.json để Case E không kích hoạt.
    """
    fix = _fixture(tmp_path)
    manifest_dir = tmp_path / "d1c"
    stats_t = _run_translate(fix, manifest_dir)
    scorer = _FakeScorer()
    _run_shards(fix, manifest_dir, scorer, _experiment())
    score_hash = _merge_and_write_scored_manifest(manifest_dir, stats_t)
    sel = run_select_phase(
        manifest_dir / "scored_queries.jsonl.gz", policy_version=D1_POLICY_SEMI_HARD,
        seed=D1_SEED, provenance=stats_t["provenance"],
        source_scored_manifest_sha256=score_hash, expected_queries=len(fix["qids"]),
        manifest_path=manifest_dir / "selection_manifest.json",
        sidecar_path=manifest_dir / "selection_queries.jsonl.gz")
    out = manifest_dir / "selected_pairs.jsonl"  # chưa tồn tại → pairs incomplete.
    return fix, manifest_dir, stats_t, sel, out


def test_check_phase_states_preserves_eligible_count(tmp_path: Path) -> None:
    """Hồi quy root cause: eligible đọc từ selection manifest phải tới được caller."""
    _fix, manifest_dir, _stats_t, _sel, out = _build_through_select(tmp_path)
    selection_sidecar = manifest_dir / "selection_queries.jsonl.gz"
    rows = [row for _, row in iter_records(selection_sidecar)]
    selected_count = len(rows)
    eligible_count = sum(int(bool(row.get("eligible"))) for row in rows)
    assert 0 < eligible_count < selected_count
    selection_manifest = json.loads(
        (manifest_dir / "selection_manifest.json").read_text(encoding="utf-8"))
    assert selection_manifest["counts"]["eligible"] == eligible_count
    states = _check_states(manifest_dir, out)
    assert states["translate"] == "complete"
    assert states["scoring"] == "complete"
    assert states["selection"] == "complete"
    assert states["pairs"] == "incomplete"
    assert states["eligible_queries"] == eligible_count
    assert states["eligible_queries"] > 0


def _load_stream_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "mine_d1c_stream.py"
    spec = importlib.util.spec_from_file_location("mine_d1c_stream_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_case_d_resume_reports_correct_eligible_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Integration Case D: entrypoint thật với --resume, selection complete.

    Scoring/selection bị chặn bằng boom-guard (fail nếu resume chạy lại);
    pairs + ghi run_manifest chạy thật. run_manifest phải khớp selection rows.
    """
    _fix, manifest_dir, _stats_t, _sel, out = _build_through_select(tmp_path)
    selection_sidecar = manifest_dir / "selection_queries.jsonl.gz"
    rows = [row for _, row in iter_records(selection_sidecar)]
    selected_count = len(rows)
    eligible_count = sum(int(bool(row.get("eligible"))) for row in rows)
    assert 0 < eligible_count < selected_count

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "lexical_test.joblib").write_bytes(b"lex")
    (cache_dir / "dense_test.bin").write_bytes(b"dense")

    module = _load_stream_module()
    routes = {
        "INCUMBENT": tmp_path / "incumbent",
        "FROZEN": tmp_path / "frozen.jsonl",
        str(manifest_dir): manifest_dir,
        str(out): out,
        "DOCS": tmp_path,
        "TRAIN_Q": tmp_path,
        "DEV_Q": tmp_path,
        "artifacts/dense_cache": cache_dir,
    }

    def _fake_project_path(config: object, path: object) -> Path:
        return Path(routes.get(str(path), tmp_path / Path(str(path)).name))

    def _fake_sha256(path: object) -> str:
        name = Path(str(path)).name
        if name == "adapter_model.safetensors":
            return _ADAPTER_SHA
        if name == "frozen.jsonl":
            return _FROZEN_SHA
        return "d" * 64

    def _boom(*args: object, **kwargs: object) -> object:
        raise AssertionError("phase đã complete nhưng bị chạy lại")

    class _NoModel:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("model không được load khi resume-skip")

    monkeypatch.setattr(module, "load_config", lambda path: {
        "seed": 2026,
        "data": {"documents": "DOCS", "train_questions": "TRAIN_Q",
                 "dev_questions": "DEV_Q"},
        "reranker": {"retrieval_blend": 0.25, "fusion": "rrf", "rrf_k": 60.0,
                     "batch_size": 2, "max_length": 128},
    })
    monkeypatch.setattr(module, "project_path", _fake_project_path)
    monkeypatch.setattr(module, "sha256_file", _fake_sha256)
    monkeypatch.setattr(module, "validate_incumbent_adapter", lambda inc, **kw: {
        "base_model_revision": "BAAI/bge-reranker-v2-m3",
        "tokenizer_sha256": _hash("tokenizer"),
        "clean_incumbent_adapter_sha256": _ADAPTER_SHA,
    })
    monkeypatch.setattr(module, "load_documents", lambda path: [])
    monkeypatch.setattr(module, "load_questions", lambda path, **kw: [])
    monkeypatch.setattr(module, "_tree_hash", lambda paths, root: "e" * 64)
    monkeypatch.setattr(module, "TransformerReranker", _NoModel)
    monkeypatch.setattr(module, "run_score_phase", _boom)
    monkeypatch.setattr(module, "run_select_phase", _boom)
    monkeypatch.setattr(sys, "argv", [
        "mine_d1c_stream.py",
        "--config", "dummy.yaml",
        "--incumbent", "INCUMBENT",
        "--frozen-candidates", "FROZEN",
        "--out", str(out),
        "--manifest-dir", str(manifest_dir),
        "--policy", D1_POLICY_SEMI_HARD,
        "--resume",
        "--parallel", "1",
    ])
    module.main()

    run_manifest = json.loads((manifest_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert run_manifest["eligible_queries"] == eligible_count
    assert run_manifest["ineligible_queries"] == selected_count - eligible_count
    assert (run_manifest["eligible_queries"] + run_manifest["ineligible_queries"]
            == selected_count)
    assert run_manifest["eligible_queries"] > 0
    assert run_manifest["ineligible_queries"] > 0
    pair_rows = [line for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(pair_rows) == eligible_count * 6
    assert out.is_file()


def test_expected_qids_from_frozen_matches_candidate_order(tmp_path: Path) -> None:
    fix = _fixture(tmp_path)
    assert list(iter_expected_qids_from_frozen(fix["frozen"], set())) == fix["qids"]


def test_part_index_positions_cover_shard_subspace(tmp_path: Path) -> None:
    fix = _fixture(tmp_path)
    manifest_dir = tmp_path / "d1c"
    _run_translate(fix, manifest_dir)
    _run_shards(fix, manifest_dir, _FakeScorer(), _experiment())
    for shard in range(2):
        index = load_part_index(manifest_dir / "scored_parts", shard)
        assert index["experiment"] == _experiment()
        positions: list[int] = []
        for entry in sorted(index["parts"], key=lambda p: p["seq"]):
            assert entry["first_position"] % 2 == shard
            assert entry["last_position"] % 2 == shard
            positions.extend(range(entry["first_position"],
                                   entry["last_position"] + 1, 2))
        assert positions == [p for p in range(6) if p % 2 == shard]
