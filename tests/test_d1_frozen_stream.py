"""Equivalence + streaming tests for frozen D1-C mining.

Không chạy model thật, không chạy Kaggle: fixture nhỏ (40 docs/query),
FakeScorer deterministic, so sánh path cũ (full-materialization) với path
streaming mới trên cùng candidate pool.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from legal.training.d1_frozen_stream import (
    IncrementalJsonManifestWriter,
    ManifestCanonicalHasher,
    canonical_query_bytes,
    iter_frozen_records,
    load_sidecar_qids,
    replay_sidecar,
    run_pairs_phase,
    run_score_phase,
    run_select_phase,
    run_translate_phase,
    translate_frozen_query,
    truncate_to_last_complete_line,
    validate_translated_row,
)
from legal.training.d1_self_mining import (
    D1_POLICY_SEMI_HARD,
    D1_SEED,
    _validate_candidate_manifest,
    canonical_json_bytes,
    materialize_pair_rows,
    score_candidate_manifest,
    score_one_query,
    select_from_scored_manifest,
    select_one_query,
    selection_query_to_pair_rows,
    sha256_bytes,
    validate_d1_pair_rows,
)

ROOT = Path(__file__).resolve().parents[1]


def _hash(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _provenance() -> dict[str, str]:
    return {
        "code_commit": "streaming-fixture",
        "working_tree_diff_sha256": _hash("diff"),
        "config_sha256": _hash("config"),
        "base_model_revision": "BAAI/bge-reranker-v2-m3",
        "tokenizer_sha256": _hash("tokenizer"),
        "clean_incumbent_adapter_sha256": _hash("adapter"),
        "candidate_cache_sha256": _hash("replaced"),
        "lexical_index_sha256": _hash("lexical"),
        "dense_index_sha256": _hash("dense"),
        "data_tree_sha256": _hash("data"),
        "corpus_tree_sha256": _hash("corpus"),
    }


class _FakeDoc:
    def __init__(self, document_id: str, text: str, metadata: dict) -> None:
        self.document_id = document_id
        self.searchable_text = text
        self.metadata = metadata


def _documents(n: int = 40) -> dict[str, _FakeDoc]:
    docs = {}
    for index in range(n):
        metadata = (
            {"doc_type": "Nghị định", "doc_number": f"{index + 1}/2015/NĐ-CP",
             "year": "2015", "category": "test", "link": None}
            if index % 2 == 0
            else {}
        )
        docs[f"d{index:02d}"] = _FakeDoc(
            f"d{index:02d}", f"nội dung văn bản {index} điều khoản pháp luật", metadata
        )
    return docs


def _frozen_record(qid: str, query: str, n_docs: int = 40, n_chunks: int = 5) -> dict:
    docs = [
        {
            "document_id": f"d{index:02d}",
            "doc_rank": index + 1,
            "combined": 1.0 / (index + 1),
            "lexical_score": 2.0 / (index + 1),
            "dense_score": 1.0 / (index + 1),
            "reference_score": 0.0,
            "metadata_score": 0.0,
        }
        for index in range(n_docs)
    ]
    candidates = []
    rank = 0
    for index in range(n_docs):
        for chunk_pos in range(n_chunks):
            rank += 1
            candidates.append(
                {
                    "chunk_index": index * 100 + chunk_pos,
                    "chunk_text": f"passage {qid} doc {index} chunk {chunk_pos} nội dung",
                    "sparse_score": 5.0 / (index + 1) - chunk_pos * 0.01,
                    "document_id": f"d{index:02d}",
                    "doc_rank": index + 1,
                    "chunk_rank_in_doc": chunk_pos + 1,
                    "rank": rank,
                }
            )
    return {"question_id": qid, "query": query, "docs": docs, "candidates": candidates}


class _FakeScorer:
    """Raw logits deterministic từ (query, passage) — không cần torch."""

    def score_chunks_raw(self, query: str, passages: list[str]) -> np.ndarray:
        values = []
        for passage in passages:
            digest = hashlib.sha256(f"{query}|{passage}".encode()).hexdigest()[:8]
            values.append(int(digest, 16) % 2000 / 1000.0 - 1.0)
        return np.asarray(values, dtype=np.float32)


def _write_frozen(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def test_writer_byte_identical_to_json_dump(tmp_path: Path) -> None:
    from legal.training.d1_frozen_stream import candidate_manifest_header

    queries = [
        {"query_id": "q1", "scores": [1.5, None, True, "việt §"],
         "nested": {"b": [1, {"c": None}], "a": "x"}},
        {"query_id": "q2", "scores": [], "nested": {}},
    ]
    header = candidate_manifest_header(
        seed=D1_SEED, candidate_k=40, chunk_k=5, provenance=_provenance(),
        query_count=2, excluded_dev_query_count=0,
    )
    full = {**header, "queries": queries}
    expected = json.dumps(full, ensure_ascii=False, indent=2)
    out = tmp_path / "manifest.json"
    writer = IncrementalJsonManifestWriter(out, header, "queries")
    for row in queries:
        writer.write_item(row)
    writer.close()
    got = out.read_text(encoding="utf-8")
    # Cùng framing với json.dump (chỉ khác newline cuối chuẩn POSIX).
    assert got == expected + "\n"
    assert json.loads(got) == full
    # Empty array edge.
    out2 = tmp_path / "empty.json"
    writer = IncrementalJsonManifestWriter(out2, header, "queries")
    writer.close()
    assert json.loads(out2.read_text(encoding="utf-8")) == {**header, "queries": []}


def test_manifest_hasher_matches_canonical() -> None:
    from legal.training.d1_frozen_stream import candidate_manifest_header

    queries = [{"query_id": f"q{i}", "v": [1.1, None, "x"]} for i in range(5)]
    header = candidate_manifest_header(
        seed=D1_SEED, candidate_k=40, chunk_k=5, provenance=_provenance(),
        query_count=5, excluded_dev_query_count=1,
    )
    hasher = ManifestCanonicalHasher(header, "queries")
    for row in queries:
        hasher.update_item(canonical_query_bytes(row))
    assert hasher.hexdigest() == hashlib.sha256(
        canonical_json_bytes({**header, "queries": queries})).hexdigest()
    # Bare-array mode == hash trực tiếp list rows.
    bare = ManifestCanonicalHasher(None)
    for row in queries:
        bare.update_item(canonical_query_bytes(row))
    assert bare.hexdigest() == hashlib.sha256(
        canonical_json_bytes(queries)).hexdigest()


def test_translate_produces_valid_d1_rows() -> None:
    documents = _documents()
    frozen = _frozen_record("q1", "thời hạn cấp đăng ký xe là bao lâu?")
    row = translate_frozen_query(
        frozen, documents_by_id=documents, gold_ids=["d00"], provenance=_provenance())
    validate_translated_row(row)
    assert row["query_id"] == "q1"
    assert [c["hybrid_rank"] for c in row["candidates"]] == list(range(1, 41))
    first = row["candidates"][0]
    assert first["candidate_document_id"] == "d00"
    assert first["rrf_score"] == 1.0 and first["retrieval_score"] == 1.0
    assert first["sparse_rank"] is None and first["dense_rank"] is None
    assert first["rrf_rank"] is None
    assert first["chunks"][0]["chunk_id"] == "d00::chunk::0"
    assert first["chunks"][0]["selection_score"] == first["chunks"][0]["sparse_score"]
    assert first["normalized_instrument_family"].startswith("nghị định|")
    assert first["chunks"][0]["chunk_text_sha256"] == sha256_bytes(
        first["chunks"][0]["chunk_text"].encode("utf-8"))


def test_translate_rejects_bad_frozen() -> None:
    documents = _documents()
    frozen = _frozen_record("q1", "q")
    bad_docs = dict(frozen, docs=frozen["docs"][:39])
    with pytest.raises(ValueError, match="đúng 40"):
        translate_frozen_query(
            bad_docs, documents_by_id=documents, gold_ids=["d00"],
            provenance=_provenance())
    bad_rank = json.loads(json.dumps(frozen))
    bad_rank["docs"][0]["doc_rank"] = 2
    with pytest.raises(ValueError, match="liên tục"):
        translate_frozen_query(
            bad_rank, documents_by_id=documents, gold_ids=["d00"],
            provenance=_provenance())
    missing_doc = json.loads(json.dumps(frozen))
    del documents["d00"]
    with pytest.raises(ValueError, match="không có trong corpus"):
        translate_frozen_query(
            missing_doc, documents_by_id=documents, gold_ids=["d00"],
            provenance=_provenance())


def _old_path(frozen_records, documents, gold_map, provenance):
    """Path cũ full-materialization trên translated rows (làm baseline so sánh)."""

    import copy

    queries = []
    for frozen in frozen_records:
        qid = frozen["question_id"]
        row = translate_frozen_query(
            frozen, documents_by_id=documents, gold_ids=gold_map[qid],
            provenance={},
        )
        validate_translated_row(row)
        for candidate in row["candidates"]:
            candidate["hashes"] = copy.deepcopy(provenance)
        queries.append(row)
    manifest = {
        "schema_version": "d1-self-mine-v1",
        "manifest_type": "candidate",
        "seed": D1_SEED,
        "candidate_k": 40,
        "chunk_k": 5,
        "provenance": copy.deepcopy(provenance),
        "query_count": len(queries),
        "excluded_dev_query_count": 0,
        "queries": queries,
    }
    _validate_candidate_manifest(manifest)
    scored = score_candidate_manifest(manifest, _FakeScorer(), reranker_fusion="rrf")
    selection = select_from_scored_manifest(scored, policy_version=D1_POLICY_SEMI_HARD)
    pairs = materialize_pair_rows(selection)
    return manifest, scored, selection, pairs


def test_end_to_end_parity_old_vs_stream(tmp_path: Path) -> None:
    documents = _documents()
    frozen_records = [
        _frozen_record("q1", "câu hỏi một"),
        _frozen_record("q2", "câu hỏi hai"),  # gold ngoài window -> ineligible
        _frozen_record("q3", "câu hỏi ba"),
    ]
    gold_map = {"q1": ["d00"], "q2": ["d99"], "q3": ["d05"]}
    provenance = _provenance()

    _manifest, scored, selection, pairs = _old_path(
        frozen_records, documents, gold_map, provenance)

    # New path: translate -> score/select/pairs per query bằng cùng helpers.
    new_scored_rows = []
    for frozen in frozen_records:
        row = translate_frozen_query(
            frozen, documents_by_id=documents, gold_ids=gold_map[frozen["question_id"]],
            provenance={},
        )
        for candidate in row["candidates"]:
            candidate["hashes"] = copy.deepcopy(provenance)
        scored_row, _ = score_one_query(
            row, _FakeScorer(), reranker_fusion="rrf", candidate_k=40)
        new_scored_rows.append(scored_row)
    assert [json.dumps(r, sort_keys=True) for r in new_scored_rows] == [
        json.dumps(r, sort_keys=True) for r in scored["queries"]]

    new_sel_rows = [select_one_query(r, policy_version=D1_POLICY_SEMI_HARD)
                    for r in new_scored_rows]
    assert [json.dumps(r, sort_keys=True) for r in new_sel_rows] == [
        json.dumps(r, sort_keys=True) for r in selection["queries"]]

    sel_hash = hashlib.sha256(canonical_json_bytes(selection)).hexdigest()
    assert sel_hash == hashlib.sha256(canonical_json_bytes(selection)).hexdigest()
    new_pairs = []
    for sel_row in new_sel_rows:
        if sel_row.get("eligible"):
            new_pairs.extend(selection_query_to_pair_rows(
                sel_row, pair_policy_version=D1_POLICY_SEMI_HARD, seed=D1_SEED,
                selection_hash=sel_hash, provenance=provenance))
    # Cùng selection hash → pairs phải đồng nhất hoàn toàn với old path.
    assert [json.dumps(r, sort_keys=True) for r in new_pairs] == [
        json.dumps(r, sort_keys=True) for r in
        [{**r, "selection_manifest_sha256": sel_hash} for r in pairs]
    ]
    # Query ineligible (q2) không sinh pairs ở cả hai path.
    assert {r["question_id"] for r in pairs} == {"q1", "q3"}


def test_full_streaming_phases_on_fixture(tmp_path: Path) -> None:
    documents = _documents()
    frozen_records = [
        _frozen_record("q1", "câu hỏi một"),
        _frozen_record("q2", "câu hỏi hai"),
        _frozen_record("q3", "câu hỏi ba"),
    ]
    frozen_path = tmp_path / "frozen.jsonl"
    with frozen_path.open("w", encoding="utf-8") as handle:
        for record in frozen_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    gold_map = {"q1": ["d00"], "q2": ["d99"], "q3": ["d05"]}
    provenance = _provenance()
    manifest_dir = tmp_path / "d1c"

    stats_t = run_translate_phase(
        frozen_path, documents_by_id=documents, gold_map=gold_map, dev_ids=set(),
        provenance=provenance, seed=D1_SEED, candidate_k=40, chunk_k=5,
        manifest_path=manifest_dir / "candidate_manifest.json",
        sidecar_path=manifest_dir / "candidate_queries.jsonl.gz",
    )
    assert stats_t["query_count"] == 3
    # Manifest nhẹ (KB) + validate streaming (không full-materialize).
    from legal.training.d1_sidecar import validate_light_manifest

    checked_t = validate_light_manifest(
        manifest_dir / "candidate_manifest.json",
        lambda row: validate_translated_row(row, candidate_k=40, chunk_k=5),
        expected_records=3,
    )
    assert checked_t["content_digest"] == stats_t["manifest_hash"]
    manifest = json.loads((manifest_dir / "candidate_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "d1-sidecar-v1"
    assert manifest["counts"]["records"] == 3

    stats_s = run_score_phase(
        manifest_dir / "candidate_queries.jsonl.gz", scorer=_FakeScorer(),
        retrieval_blend=0.25, reranker_fusion="rrf", rrf_k=60.0, seed=D1_SEED,
        candidate_k=40, provenance=stats_t["provenance"],
        source_candidate_manifest_sha256=stats_t["manifest_hash"],
        expected_queries=3, total_passages=stats_t["total_passages"],
        manifest_path=manifest_dir / "scored_manifest.json",
        sidecar_path=manifest_dir / "scored_queries.jsonl.gz",
    )
    assert stats_s["scored_queries"] == 3
    checked_s = validate_light_manifest(
        manifest_dir / "scored_manifest.json", expected_records=3)
    assert checked_s["content_digest"] == stats_s["manifest_hash"]

    stats_sel = run_select_phase(
        manifest_dir / "scored_queries.jsonl.gz", policy_version=D1_POLICY_SEMI_HARD,
        seed=D1_SEED, provenance=stats_t["provenance"],
        source_scored_manifest_sha256=stats_s["manifest_hash"],
        expected_queries=3, manifest_path=manifest_dir / "selection_manifest.json",
        sidecar_path=manifest_dir / "selection_queries.jsonl.gz",
    )
    assert stats_sel["eligible_queries"] == 2
    checked_sel = validate_light_manifest(
        manifest_dir / "selection_manifest.json", expected_records=3)
    assert checked_sel["content_digest"] == stats_sel["manifest_hash"]

    stats_p = run_pairs_phase(
        manifest_dir / "selection_queries.jsonl.gz", out_path=manifest_dir / "pairs.jsonl",
        pair_policy_version=D1_POLICY_SEMI_HARD, seed=D1_SEED,
        selection_hash=stats_sel["manifest_hash"], provenance=stats_t["provenance"],
    )
    assert stats_p["pairs"] == 12
    rows = [json.loads(line) for line in
            (manifest_dir / "pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    validate_d1_pair_rows(rows)


def test_resume_replay_and_truncate(tmp_path: Path) -> None:
    sidecar = tmp_path / "scored.jsonl"
    sidecar.write_text('{"query_id": "q1", "v": 1}\n{"query_id": "q2", "v": 2}\n{"query_id": "q3"',
                       encoding="utf-8")
    assert truncate_to_last_complete_line(sidecar) == 2
    assert load_sidecar_qids(sidecar) == {"q1", "q2"}

    from legal.training.d1_frozen_stream import (
        IncrementalJsonManifestWriter,
        ManifestCanonicalHasher,
    )
    header = {"a": 1}
    writer = IncrementalJsonManifestWriter(tmp_path / "m.json", header, "queries")
    hasher = ManifestCanonicalHasher(header, "queries")
    assert replay_sidecar(sidecar, writer, hasher) == 2
    writer.close()
    manifest = json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))
    assert [r["query_id"] for r in manifest["queries"]] == ["q1", "q2"]
    assert manifest["a"] == 1


def test_iter_frozen_records_skips_blanks_and_rejects_non_dict(tmp_path: Path) -> None:
    path = tmp_path / "f.jsonl"
    path.write_text('\n{"question_id": "q1"}\n   \n', encoding="utf-8")
    assert [r for _, r in iter_frozen_records(path)] == [{"question_id": "q1"}]
    path.write_text('[1, 2]\n', encoding="utf-8")
    with pytest.raises(TypeError):
        list(iter_frozen_records(path))


def _write_scored_sidecar(path: Path, n: int) -> None:
    with path.open("wb") as handle:
        for index in range(n):
            handle.write(canonical_query_bytes({"query_id": f"q{index:04d}", "v": index}))


def test_shard_split_covers_all_positions_exactly_once() -> None:
    total, count = 7, 3
    assignment = [[pos for pos in range(total) if pos % count == shard] for shard in range(count)]
    assert sorted(pos for shard in assignment for pos in shard) == list(range(total))
    assert sum(len(shard) for shard in assignment) == total
    assert assignment == [[0, 3, 6], [1, 4], [2, 5]]


def test_merge_sidecar_parts_restores_order(tmp_path: Path) -> None:
    from legal.training.d1_frozen_stream import merge_sidecar_parts

    source = tmp_path / "full.jsonl"
    _write_scored_sidecar(source, 7)
    lines = source.read_bytes().splitlines(keepends=True)
    parts = []
    for shard in range(3):
        part = tmp_path / f"part{shard}.jsonl"
        with part.open("wb") as handle:
            for pos in range(len(lines)):
                if pos % 3 == shard:
                    handle.write(lines[pos])
        parts.append(part)
    merged = tmp_path / "merged.jsonl"
    assert merge_sidecar_parts(parts, merged) == 7
    assert merged.read_bytes() == source.read_bytes()
    with pytest.raises(FileNotFoundError):
        merge_sidecar_parts([tmp_path / "missing.jsonl"], tmp_path / "out.jsonl")


def test_sharded_scoring_matches_single_process_bytes(tmp_path: Path) -> None:
    from legal.training.d1_frozen_stream import (
        merge_sidecar_parts,
        run_score_shard,
    )

    documents = _documents()
    frozen_records = [_frozen_record(f"q{i}", f"câu hỏi {i}") for i in range(4)]
    gold_map = {f"q{i}": ["d00"] for i in range(4)}
    candidate_sidecar = tmp_path / "cand.jsonl"
    with candidate_sidecar.open("wb") as handle:
        for frozen in frozen_records:
            row = translate_frozen_query(
                frozen, documents_by_id=documents, gold_ids=gold_map[frozen["question_id"]],
                provenance={},
            )
            for candidate in row["candidates"]:
                candidate["hashes"] = copy.deepcopy(_provenance())
            handle.write(canonical_query_bytes(row))

    kwargs = {
        "retrieval_blend": 0.25, "reranker_fusion": "rrf", "rrf_k": 60.0,
        "candidate_k": 40,
    }
    single = tmp_path / "single.jsonl"
    run_score_shard(
        candidate_sidecar, scorer=_FakeScorer(), shard_index=0, shard_count=1,
        shard_total=4, part_path=single, **kwargs)
    part0 = tmp_path / "part0.jsonl"
    part1 = tmp_path / "part1.jsonl"
    run_score_shard(
        candidate_sidecar, scorer=_FakeScorer(), shard_index=0, shard_count=2,
        shard_total=2, part_path=part0, **kwargs)
    run_score_shard(
        candidate_sidecar, scorer=_FakeScorer(), shard_index=1, shard_count=2,
        shard_total=2, part_path=part1, **kwargs)

    merged = tmp_path / "merged.jsonl"
    assert merge_sidecar_parts([part0, part1], merged) == 4
    assert merged.read_bytes() == single.read_bytes()
