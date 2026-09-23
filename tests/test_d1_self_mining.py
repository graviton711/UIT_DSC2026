from __future__ import annotations

import copy
import hashlib
import json
import logging
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from legal.retrieval.ranking import blend_reranker_scores, stable_descending_ranks
from legal.retrieval.rerank import TransformerReranker, _sigmoid
from legal.training.d1_self_mining import (
    D1_PAIR_CONTRACT,
    D1_POLICY_C,
    D1_POLICY_SEMI_HARD,
    build_candidate_manifest,
    canonical_json_bytes,
    materialize_pair_rows,
    pair_jsonl_bytes,
    replay_pair_jsonl,
    score_candidate_manifest,
    select_from_scored_manifest,
    sha256_bytes,
    sha256_canonical_stream,
    validate_d1_pair_rows,
    validate_incumbent_adapter,
    validate_scored_manifest,
)
from legal.training.d1_v2 import (
    D1_POOL80_POLICY,
    D1_V2_PAIR_CONTRACT,
    D1_V2_POLICY,
    apply_risk_model,
    audit_adjudications,
    choose_threshold_grid,
    derive_feature_manifest,
    evaluate_phase_a_grid,
    fit_risk_model,
    materialize_v2_pairs,
    replay_v2_pair_jsonl,
    select_safe_band,
)
from legal.training.reranker import _cap_pairs_per_question
from legal.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def _hash(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _provenance() -> dict[str, str]:
    return {
        "code_commit": "aaf5834ee8572b4c9ab641a8115d2421ec6ad842",
        "working_tree_diff_sha256": _hash("diff"),
        "config_sha256": _hash("config"),
        "base_model_revision": "BAAI/bge-reranker-v2-m3",
        "tokenizer_sha256": _hash("tokenizer"),
        "clean_incumbent_adapter_sha256": _hash("adapter"),
        "candidate_cache_sha256": _hash("replaced-by-builder"),
        "lexical_index_sha256": _hash("lexical"),
        "dense_index_sha256": _hash("dense"),
        "data_tree_sha256": _hash("data"),
        "corpus_tree_sha256": _hash("corpus"),
    }


def _questions() -> list[dict]:
    return [
        {
            "question_id": "q_multi",
            "query": "multi gold",
            "all_gold_document_ids": ["q_multi-gold-a", "q_multi-gold-b"],
        },
        {
            "question_id": "q_blocker",
            "query": "top five blocker",
            "all_gold_document_ids": ["q_blocker-gold"],
        },
        {
            "question_id": "q_backfill",
            "query": "needs backfill",
            "all_gold_document_ids": ["q_backfill-gold"],
        },
        {
            "question_id": "q_duplicate",
            "query": "duplicate guard",
            "all_gold_document_ids": ["q_duplicate-gold"],
        },
        {
            "question_id": "q_family",
            "query": "same family legal contrast",
            "all_gold_document_ids": ["q_family-gold"],
        },
        {
            "question_id": "q_missing",
            "query": "missing metadata",
            "all_gold_document_ids": ["q_missing-gold"],
        },
        {
            "question_id": "q_tie",
            "query": "maxp tie",
            "all_gold_document_ids": ["q_tie-gold"],
        },
        {
            "question_id": "q_regular",
            "query": "regular",
            "all_gold_document_ids": ["q_regular-gold"],
        },
        {
            "question_id": "q_dev",
            "query": "must never be called",
            "all_gold_document_ids": ["q_dev-gold"],
        },
    ]


def _provider(calls: list[str]):
    def provide(question: dict) -> list[dict]:
        qid = question["question_id"]
        calls.append(qid)
        candidates: list[dict] = []
        for rank in range(1, 41):
            if qid == "q_multi" and rank == 19:
                document_id = "q_multi-gold-a"
            elif qid == "q_multi" and rank == 20:
                document_id = "q_multi-gold-b"
            elif rank == 20:
                document_id = f"{qid}-gold"
            else:
                document_id = f"{qid}-d{rank:02d}"
            family = f"family-{rank}"
            ambiguity = False
            ambiguity_reasons: list[str] = []
            if qid == "q_family" and rank <= 6:
                family = "same-observed-family"
            if qid == "q_missing" and rank == 1:
                family = f"unknown:{document_id}"
                ambiguity = True
                ambiguity_reasons = ["missing_instrument_family_metadata"]
            chunks: list[dict] = []
            base_logit = 8.0 - rank * 0.2
            for chunk_rank in range(1, 6):
                logit = base_logit - (chunk_rank - 1) * 0.1
                if qid == "q_tie" and rank == 1 and chunk_rank in (1, 2):
                    logit = base_logit
                text = f"{qid}|{document_id}|c{chunk_rank}|logit={logit:.6f}"
                chunks.append(
                    {
                        "chunk_id": f"{document_id}::c{chunk_rank}",
                        "chunk_text": text,
                        "chunk_text_sha256": sha256_bytes(text.encode()),
                        "sparse_chunk_rank": chunk_rank,
                        "sparse_score": float(100 - rank - chunk_rank / 10),
                    }
                )
            candidate = {
                "candidate_document_id": document_id,
                "hybrid_rank": rank,
                "sparse_rank": rank,
                "dense_rank": 41 - rank,
                "rrf_rank": rank,
                "rrf_score": float(1.0 / (60 + rank) + 1.0 / (101 - rank)),
                "retrieval_score": float(1.0 / (60 + rank) + 1.0 / (101 - rank)),
                "document_text_sha256": _hash(document_id),
                "exact_duplicate_of_gold": qid in {"q_duplicate", "q_backfill"}
                and rank in ({1} if qid == "q_duplicate" else set(range(1, 8))),
                "confirmed_duplicate_of_gold": False,
                "confirmed_alias_of_gold": qid == "q_duplicate" and rank == 2,
                "alias_provenance": "fixture" if qid == "q_duplicate" and rank == 2 else None,
                "near_duplicate_score": None,
                "normalized_instrument_family": family,
                "family_provenance": {"source": "fixture"},
                "relation_flags": ["wrong_vintage", "parent_child"]
                if qid == "q_family" and rank == 3
                else [],
                "vintage_flags": ["wrong_vintage"]
                if qid == "q_family" and rank == 3
                else [],
                "metadata_provenance": (
                    {"source": "fixture"}
                    if qid == "q_missing" and rank == 1
                    else {
                        "source": "fixture",
                        "doc_type": "fixture",
                        "doc_number": f"{rank}/2026/FX",
                        "year": 2026,
                    }
                ),
                "ambiguous": ambiguity,
                "ambiguity_reasons": ambiguity_reasons,
                "chunks": chunks,
            }
            candidates.append(candidate)
        return candidates

    return provide


class FixtureScorer:
    def __init__(self):
        self.queries: list[str] = []

    def score_chunks_raw(self, query: str, passages: list[str]) -> np.ndarray:
        self.queries.append(query)
        return np.asarray(
            [float(passage.rsplit("logit=", 1)[1]) for passage in passages],
            dtype=np.float32,
        )


@pytest.fixture
def manifests():
    candidate_calls: list[str] = []
    candidates = build_candidate_manifest(
        _questions(),
        {"q_dev"},
        _provider(candidate_calls),
        _provenance(),
    )
    scorer = FixtureScorer()
    scored = score_candidate_manifest(candidates, scorer)
    selection = select_from_scored_manifest(scored)
    return candidate_calls, scorer, candidates, scored, selection


class _RawFixtureReranker(TransformerReranker):
    def __init__(self, values: list[float]):
        self.values = np.asarray(values, dtype=np.float32)

    def _score_passages_raw(self, query: str, passages: list[str]) -> np.ndarray:
        del query
        return self.values[: len(passages)].copy()


def test_raw_logit_sigmoid_parity_and_input_order() -> None:
    reranker = _RawFixtureReranker([2.5, -1.0, 0.0])
    passages = ["first", "second", "third"]
    batch = reranker.score_chunks_with_logits("q", passages)
    assert batch.raw_logits.tolist() == pytest.approx([2.5, -1.0, 0.0])
    assert batch.sigmoid_scores == pytest.approx(reranker.score_chunks("q", passages))
    assert batch.sigmoid_scores == pytest.approx(_sigmoid(batch.raw_logits))


def test_dev_is_removed_before_candidate_and_scorer_calls(manifests) -> None:
    candidate_calls, scorer, candidates, _, _ = manifests
    assert candidate_calls == [question["question_id"] for question in _questions()[:-1]]
    assert all("must never be called" != query for query in scorer.queries)
    assert {query["query_id"] for query in candidates["queries"]}.isdisjoint({"q_dev"})


def test_candidate_manifest_accepts_real_serving_one_to_five_chunks() -> None:
    source_provider = _provider([])

    def mixed_chunk_provider(question: dict) -> list[dict]:
        candidates = source_provider(question)
        candidates[0]["chunks"] = candidates[0]["chunks"][:1]
        candidates[1]["chunks"] = candidates[1]["chunks"][:3]
        return candidates

    candidate_manifest = build_candidate_manifest(
        [_questions()[0]], set(), mixed_chunk_provider, _provenance()
    )
    scored = score_candidate_manifest(candidate_manifest, FixtureScorer())
    assert [
        len(candidate["chunks"])
        for candidate in scored["queries"][0]["candidates"][:2]
    ] == [1, 3]


def test_scored_manifest_logs_query_passage_progress(caplog) -> None:
    manifest = build_candidate_manifest(
        [_questions()[0]], set(), _provider([]), _provenance()
    )
    with caplog.at_level(logging.INFO, logger="legal.training.d1_self_mining"):
        score_candidate_manifest(
            manifest,
            FixtureScorer(),
            progress_label="fixture MaxP",
        )
    messages = "\n".join(record.message for record in caplog.records)
    assert "fixture MaxP started: queries=1, passages=200" in messages
    assert "fixture MaxP: 1/1 (100.0%" in messages
    assert "query_id=q_multi" in messages
    assert "passages=200/200" in messages


def test_canonical_stream_hash_matches_canonical_bytes() -> None:
    payloads = [
        {"b": [3, 1.5, None, True], "a": "tiếng Việt pháp luật §123"},
        {"queries": [{"id": f"q{i}", "scores": [float(j) for j in range(5)]} for i in range(50)]},
        [],
        {},
    ]
    for payload in payloads:
        assert sha256_canonical_stream(payload) == hashlib.sha256(
            canonical_json_bytes(payload)
        ).hexdigest()


def test_retrieval_candidate_loop_logs_progress(caplog) -> None:
    questions = [_questions()[0], {**_questions()[0], "question_id": "q_second"}]
    with caplog.at_level(logging.INFO, logger="legal.training.d1_self_mining"):
        manifest = build_candidate_manifest(questions, set(), _provider([]), _provenance())
    messages = "\n".join(record.message for record in caplog.records)
    assert "D1 retrieval candidates started: queries=2" in messages
    assert "D1 retrieval candidates: 1/2" in messages
    assert "query_id=q_second" in messages
    assert manifest["query_count"] == 2


def test_pool80_manifest_and_scoring_are_dynamic_without_changing_production() -> None:
    source_provider = _provider([])

    def pool80_provider(question: dict) -> list[dict]:
        candidates = source_provider(question)
        qid = str(question["question_id"])
        for rank in range(41, 81):
            candidate = copy.deepcopy(candidates[-1])
            document_id = f"{qid}-d{rank:02d}"
            candidate.update(
                {
                    "candidate_document_id": document_id,
                    "hybrid_rank": rank,
                    "sparse_rank": rank,
                    "dense_rank": rank,
                    "rrf_rank": rank,
                    "rrf_score": 2.0 / (60 + rank),
                    "retrieval_score": 2.0 / (60 + rank),
                    "document_text_sha256": sha256_bytes(document_id.encode()),
                    "normalized_instrument_family": f"family-{rank}",
                    "metadata_provenance": {
                        "source": "fixture",
                        "doc_type": "fixture",
                        "doc_number": f"{rank}/2026/FX",
                        "year": 2026,
                    },
                }
            )
            for chunk_rank, chunk in enumerate(candidate["chunks"], start=1):
                logit = 6.0 - rank * 0.15 - chunk_rank * 0.01
                text = f"{qid}|{document_id}|{chunk_rank}|logit={logit:.6f}"
                chunk.update(
                    {
                        "chunk_id": f"{document_id}::c{chunk_rank}",
                        "chunk_text": text,
                        "chunk_text_sha256": sha256_bytes(text.encode()),
                    }
                )
            candidates.append(candidate)
        return candidates

    manifest = build_candidate_manifest(
        [_questions()[0]],
        set(),
        pool80_provider,
        _provenance(),
        candidate_k=80,
    )
    scored = score_candidate_manifest(manifest, FixtureScorer())
    assert manifest["candidate_k"] == 80
    assert scored["candidate_k"] == 80
    assert len(scored["queries"][0]["candidates"]) == 80
    assert sorted(
        candidate["candidate_pre_ltr_rank"]
        for candidate in scored["queries"][0]["candidates"]
    ) == list(range(1, 81))
    with pytest.raises(ValueError, match="P10/C selectors khóa candidate_k=40"):
        select_from_scored_manifest(scored)
    features = derive_feature_manifest(
        scored, policy_version=D1_POOL80_POLICY
    )
    assert features["policy_version"] == D1_POOL80_POLICY
    assert features["coverage"]["rows"] == 80


def test_selector_is_deterministic_and_exact_one_to_five(manifests) -> None:
    _, _, _, scored, selection = manifests
    assert select_from_scored_manifest(scored) == selection
    rows = materialize_pair_rows(selection)
    validate_d1_pair_rows(rows)
    assert len(rows) == 8 * 6
    assert all(row["pair_contract"] == D1_PAIR_CONTRACT for row in rows)


def test_all_known_golds_and_duplicate_aliases_are_guarded(manifests) -> None:
    _, _, _, _, selection = manifests
    multi = next(query for query in selection["queries"] if query["query_id"] == "q_multi")
    selected_ids = {row["candidate_document_id"] for row in multi["selected_negatives"]}
    assert selected_ids.isdisjoint({"q_multi-gold-a", "q_multi-gold-b"})
    duplicate = next(
        query for query in selection["queries"] if query["query_id"] == "q_duplicate"
    )
    statuses = {
        row["candidate_document_id"]: row["guard_status"]
        for row in duplicate["guarded_candidates"]
    }
    assert statuses["q_duplicate-d01"] == "quarantine"
    assert statuses["q_duplicate-d02"] == "quarantine"
    assert {row["candidate_document_id"] for row in duplicate["selected_negatives"]}.isdisjoint(
        {"q_duplicate-d01", "q_duplicate-d02"}
    )


def test_legal_contrasts_are_retained_and_family_cap_holds(manifests) -> None:
    _, _, _, _, selection = manifests
    query = next(item for item in selection["queries"] if item["query_id"] == "q_family")
    contrast = next(
        row for row in query["guarded_candidates"] if row["candidate_document_id"] == "q_family-d03"
    )
    assert contrast["guard_status"] == "safe"
    families = [row["normalized_instrument_family"] for row in query["selected_negatives"]]
    assert max(families.count(family) for family in set(families)) <= 2


def test_top10_shortage_uses_deterministic_top40_backfill(manifests) -> None:
    _, _, _, _, selection = manifests
    query = next(item for item in selection["queries"] if item["query_id"] == "q_backfill")
    buckets = [row["selection_bucket"] for row in query["selected_negatives"]]
    assert "backfill_top40" in buckets
    assert all(row["candidate_document_id"] not in {f"q_backfill-d{i:02d}" for i in range(1, 8)} for row in query["selected_negatives"])


def test_top5_blocker_can_be_selected(manifests) -> None:
    _, _, _, _, selection = manifests
    query = next(item for item in selection["queries"] if item["query_id"] == "q_blocker")
    assert query["selected_negatives"][0]["candidate_document_id"] == "q_blocker-d01"


def test_maxp_tie_uses_first_stable_chunk(manifests) -> None:
    _, _, _, scored, _ = manifests
    query = next(item for item in scored["queries"] if item["query_id"] == "q_tie")
    candidate = next(row for row in query["candidates"] if row["candidate_document_id"] == "q_tie-d01")
    assert candidate["maxp_argmax_chunk_id"] == "q_tie-d01::c1"


def test_row_order_does_not_change_selected_pairs(manifests) -> None:
    _, _, _, scored, selection = manifests
    shuffled = copy.deepcopy(scored)
    rng = random.Random(99)
    for query in shuffled["queries"]:
        rng.shuffle(query["candidates"])
    selected_again = select_from_scored_manifest(shuffled)
    before = {
        query["query_id"]: [row["candidate_document_id"] for row in query["selected_negatives"]]
        for query in selection["queries"]
    }
    after = {
        query["query_id"]: [row["candidate_document_id"] for row in query["selected_negatives"]]
        for query in selected_again["queries"]
    }
    assert before == after


def test_replay_is_byte_identical(manifests) -> None:
    _, _, _, _, selection = manifests
    assert pair_jsonl_bytes(selection) == replay_pair_jsonl(selection)


def test_manifest_hash_validation_fails_loud(manifests) -> None:
    _, _, _, scored, _ = manifests
    broken = copy.deepcopy(scored)
    del broken["provenance"]["dense_index_sha256"]
    with pytest.raises(ValueError, match="dense_index_sha256"):
        validate_scored_manifest(broken)


def test_scoring_exception_propagates_without_sparse_fallback(manifests) -> None:
    _, _, candidates, _, _ = manifests

    class BrokenScorer:
        def score_chunks_raw(self, query: str, passages: list[str]) -> np.ndarray:
            raise RuntimeError(f"scoring failed for {query}/{len(passages)}")

    with pytest.raises(RuntimeError, match="scoring failed"):
        score_candidate_manifest(candidates, BrokenScorer())


def test_adapter_preflight_rejects_missing_and_wrong_hash(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        validate_incumbent_adapter(tmp_path / "missing", expected_adapter_sha256=_hash("x"))
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps(
            {
                "base_model_name_or_path": "BAAI/bge-reranker-v2-m3",
                "r": 16,
                "lora_alpha": 32,
                "lora_dropout": 0.05,
                "target_modules": ["query", "key", "value"],
            }
        ),
        encoding="utf-8",
    )
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    (adapter / "tokenizer.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA mismatch"):
        validate_incumbent_adapter(adapter, expected_adapter_sha256=_hash("wrong"))


def test_trainer_preserves_d1_documents_passages_and_order(manifests) -> None:
    _, _, _, _, selection = manifests
    rows = materialize_pair_rows(selection)
    before = [
        (row["question_id"], row["document_id"], row["chunk_id"], row["passage"])
        for row in rows
    ]
    kept = _cap_pairs_per_question(rows, 1, 5, 0)
    after = [
        (row["question_id"], row["document_id"], row["chunk_id"], row["passage"])
        for row in kept
    ]
    assert before == after
    with pytest.raises(ValueError, match="exact 1:5"):
        _cap_pairs_per_question(rows, 1, 4, 0)


def test_serving_blend_and_order_parity() -> None:
    reranker = np.asarray([0.7, 0.7, 0.2], dtype=np.float32)
    retrieval = np.asarray([0.1, 0.2, 0.9], dtype=np.float32)
    shared = blend_reranker_scores(reranker, retrieval, 0.25)
    expected = 0.75 * reranker + 0.25 * retrieval
    assert shared == pytest.approx(expected)
    assert stable_descending_ranks(shared).tolist() == [2, 1, 3]


def test_conservative_comparator_is_diagnostic_only(manifests) -> None:
    _, _, _, scored, _ = manifests
    comparator = select_from_scored_manifest(scored, policy_version=D1_POLICY_C)
    assert comparator["policy_version"] == D1_POLICY_C
    for query in comparator["queries"]:
        assert all(
            6 <= row["candidate_pre_ltr_rank"] <= 30
            for row in query["selected_negatives"]
        )


def test_semi_hard_policy_samples_uniformly_from_serving_ranks_6_to_40(manifests) -> None:
    _, _, _, scored, _ = manifests
    first = select_from_scored_manifest(
        scored, policy_version=D1_POLICY_SEMI_HARD
    )
    replay = select_from_scored_manifest(
        scored, policy_version=D1_POLICY_SEMI_HARD
    )
    assert first == replay
    assert first["policy_version"] == D1_POLICY_SEMI_HARD
    for query in first["queries"]:
        assert query["eligible"] is True
        assert len(query["selected_negatives"]) == 5
        assert all(
            6 <= row["candidate_pre_ltr_rank"] <= 40
            for row in query["selected_negatives"]
        )
        assert {
            row["selection_bucket"] for row in query["selected_negatives"]
        } == {"uniform_rank_6_40"}


def test_frozen_production_controls_remain_unchanged() -> None:
    config = load_config(ROOT / "configs/production.yaml")
    assert config["seed"] == 2026
    assert config["training"]["base_model"] == "BAAI/bge-reranker-v2-m3"
    assert config["training"]["max_steps"] == 2351
    assert config["training"]["max_length"] == 2048
    assert config["training"]["pos_per_question"] == 1
    assert config["training"]["neg_hard_per_question"] == 5
    assert config["reranker"]["candidate_k"] == 40
    assert config["reranker"]["chunk_k"] == 5
    assert config["reranker"]["retrieval_blend"] == 0.25
    assert config["ltr"]["cross_variant"] == "v3"
    assert config["ltr"]["folds"] == 5


def test_v2_features_persist_maxp_passage_and_conservative_guards(manifests) -> None:
    _, _, _, scored, _ = manifests
    features = derive_feature_manifest(scored)
    assert features["policy_version"] == D1_V2_POLICY
    duplicate = next(
        row
        for row in features["rows"]
        if row["query_id"] == "q_duplicate" and row["document_id"] == "q_duplicate-d01"
    )
    assert duplicate["guard_status"] == "hard_excluded"
    assert "exact_normalized_duplicate_of_gold" in duplicate["guard_reasons"]
    missing = next(
        row
        for row in features["rows"]
        if row["query_id"] == "q_missing" and row["document_id"] == "q_missing-d01"
    )
    assert missing["guard_status"] == "quarantine"
    assert missing["maxp_chunk_id"] == "q_missing-d01::c1"
    assert "q_missing-d01" in missing["maxp_passage"]
    assert missing["maxp_provenance"]["raw_logit"] == missing["maxp_raw_logit"]


def test_v2_label_audit_blocks_without_human_ground_truth() -> None:
    review = {
        "calibration": [
            {"query_id": f"q{index}", "document_id": f"d{index}"}
            for index in range(300)
        ],
        "certification_reserve": [
            {"query_id": f"qc{index}", "document_id": f"dc{index}"}
            for index in range(480)
        ],
    }
    audit = audit_adjudications(review, [])
    assert audit["complete"] is False
    assert audit["calibration_complete"] is False
    assert audit["certification_complete"] is False
    assert audit["missing_calibration_count"] == 300
    assert audit["missing_certification_count"] == 480
    assert audit["verdict"] == "BLOCKED_MISSING_GROUND_TRUTH"


def test_v2_label_audit_rejects_llm_reviewer_and_requires_human_attestation() -> None:
    review = {
        "calibration": [{"query_id": "q1", "document_id": "d1"}],
        "certification_reserve": [{"query_id": "q2", "document_id": "d2"}],
    }
    base = [
        {
            "query_id": "q1",
            "document_id": "d1",
            "adjudication_label": "clearly_nonrelevant_legal_contrast",
        },
        {
            "query_id": "q2",
            "document_id": "d2",
            "adjudication_label": "confirmed_relevant",
        },
    ]
    llm_rows = [
        {**row, "reviewer_1_id": "chatgpt-gpt-5.6-sol", "reviewer_1_type": "model"}
        for row in base
    ]
    rejected = audit_adjudications(review, llm_rows)
    assert rejected["complete"] is False
    assert {row["reason"] for row in rejected["invalid_rows"]} == {
        "non_human_reviewer"
    }
    human_rows = [
        {**row, "reviewer_1_id": "reviewer-a", "reviewer_1_type": "human"}
        for row in base
    ]
    accepted = audit_adjudications(review, human_rows)
    assert accepted["complete"] is True
    assert accepted["verdict"] == "READY_FOR_RISK_CALIBRATION"
    user_adjudicated = [
        {
            **row,
            "reviewer_1_id": "chatgpt-gpt-5.6-sol",
            "reviewer_1_type": "model",
            "adjudicator_id": "repository-user",
            "adjudicator_type": "human",
            "adjudicated_at": "2026-09-18T04:46:23+07:00",
            "adjudication_attestation": "Repository user personally re-reviewed row.",
        }
        for row in base
    ]
    accepted_adjudication = audit_adjudications(review, user_adjudicated)
    assert accepted_adjudication["complete"] is True
    missing_attestation = [
        {
            key: value
            for key, value in row.items()
            if key not in {"adjudicated_at", "adjudication_attestation"}
        }
        for row in user_adjudicated
    ]
    rejected_attestation = audit_adjudications(review, missing_attestation)
    assert rejected_attestation["complete"] is False
    assert {row["reason"] for row in rejected_attestation["invalid_rows"]} == {
        "missing_human_adjudication_attestation"
    }


def test_v2_label_audit_allows_calibration_before_certification() -> None:
    review = {
        "calibration": [{"query_id": "q1", "document_id": "d1"}],
        "certification_reserve": [{"query_id": "q2", "document_id": "d2"}],
    }
    audit = audit_adjudications(
        review,
        [
            {
                "query_id": "q1",
                "document_id": "d1",
                "adjudication_label": "clearly_nonrelevant_legal_contrast",
                "reviewer_1_id": "reviewer-a",
                "reviewer_1_type": "human",
            }
        ],
    )
    assert audit["calibration_complete"] is True
    assert audit["certification_complete"] is False
    assert audit["complete"] is False
    assert audit["verdict"] == "CALIBRATION_READY_CERTIFICATION_PENDING"


def test_v2_safe_band_is_deterministic_exact_and_replayable(manifests) -> None:
    _, _, _, scored, _ = manifests
    features = derive_feature_manifest(scored)
    risks = {
        "rows": [
            {
                "query_id": row["query_id"],
                "document_id": row["document_id"],
                "calibrated_unsafe_risk": 0.01,
            }
            for row in features["rows"]
        ]
    }
    threshold = {"chosen": {"risk_threshold": 0.05, "delta_upper": 4.0}}
    d0_ids = {
        qid: [
            f"{qid}-d{rank:02d}"
            for rank in range(26, 31)
        ]
        for qid in features["query_context"]
    }
    # q_multi has the same fixture naming for non-gold ranks 26..30.
    first = select_safe_band(features, risks, threshold, d0_ids)
    second = select_safe_band(features, risks, threshold, d0_ids)
    assert first == second
    assert all(query["eligible"] for query in first["queries"])
    assert all(len(query["selected_negatives"]) == 5 for query in first["queries"])
    pairs = materialize_v2_pairs(first)
    assert len(pairs) == 8 * 6
    assert all(row["pair_contract"] == D1_V2_PAIR_CONTRACT for row in pairs)
    assert replay_v2_pair_jsonl(first) == b"".join(
        canonical_json_bytes(row) for row in pairs
    )
    for query in first["queries"]:
        families = [
            row["normalized_instrument_family"] for row in query["selected_negatives"]
        ]
        assert max(Counter(families).values()) <= 2


def test_v2_phase_a_grid_requires_joint_coverage_and_hardness(manifests) -> None:
    _, _, _, scored, _ = manifests
    features = derive_feature_manifest(scored)
    risks = {
        "rows": [
            {
                "query_id": row["query_id"],
                "document_id": row["document_id"],
                "calibrated_unsafe_risk": 0.01,
            }
            for row in features["rows"]
        ]
    }
    d0_ids = {
        qid: [f"{qid}-d{rank:02d}" for rank in range(26, 31)]
        for qid in features["query_context"]
    }
    decision = {
        "risk_threshold": 0.05,
        "delta_upper": 4.0,
        "selected_labels": 300,
        "weighted_unsafe_point_estimate": 0.01,
        "familywise_one_sided_ucb": 0.04,
        "passes_safety": True,
    }
    feasible = evaluate_phase_a_grid(
        features, risks, {"grid": [decision]}, d0_ids
    )
    assert feasible["status"] == "FEASIBLE"
    assert feasible["joint_feasible_points"] == 1
    assert feasible["chosen"]["coverage_pass"] is True

    impossible = copy.deepcopy(decision)
    impossible["delta_upper"] = -999.0
    killed = evaluate_phase_a_grid(
        features, risks, {"grid": [impossible]}, d0_ids
    )
    assert killed["status"] == "NO_JOINT_FEASIBLE_OPERATING_POINT"
    assert killed["joint_feasible_points"] == 0
    assert killed["chosen"]["coverage_pass"] is False


def test_v2_risk_model_reports_cross_fitted_calibration(manifests) -> None:
    pytest.importorskip("sklearn")
    _, _, _, scored, _ = manifests
    features = derive_feature_manifest(scored)
    calibration_rows = [
        row for row in features["rows"] if not row["is_known_positive"]
    ][:300]
    synthetic_fixture_labels = [
        {
            "query_id": row["query_id"],
            "document_id": row["document_id"],
            "adjudication_label": (
                "likely_relevant"
                if index % 10 == 0
                else "clearly_nonrelevant_legal_contrast"
            ),
            "sampling_weight": 1.0,
        }
        for index, row in enumerate(calibration_rows)
    ]
    model = fit_risk_model(features["rows"], synthetic_fixture_labels)
    assert model["model_type"] == "L2LogisticRegression+IsotonicRegression"
    assert model["sample_count"] == 300
    assert 0.0 <= model["cross_fitted_brier"] <= 1.0
    assert model["calibration_bins"]
    assert model["precision_recall"]["precision"]
    risks = apply_risk_model(features, model)
    assert len(risks["rows"]) == len(features["rows"])
    assert all(0.0 <= row["calibrated_unsafe_risk"] <= 1.0 for row in risks["rows"])
    grid = choose_threshold_grid(model)
    assert grid["grid"]
    assert grid["status"] in {"FROZEN", "NO_SAFE_OPERATING_POINT"}
