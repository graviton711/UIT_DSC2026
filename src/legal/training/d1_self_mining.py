"""Opt-in Direction 1 incumbent-aware self-mining.

The module is deliberately separate from the production miner.  It builds
immutable, hash-checked manifests, scores only frozen serving candidates, and
selects exact 1:5 groups without calling a retriever or model during replay.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
import random
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from legal.retrieval.ranking import (
    HybridRanker,
    blend_reranker_scores,
    rrf_fuse,
    stable_descending_ranks,
)
from legal.retrieval.rerank import _sigmoid
from legal.utils.logging import log_progress, memory_extra
from legal.utils.models import Document, Question
from legal.utils.text import normalize_text

D1_SCHEMA_VERSION = "d1-self-mine-v1"
D1_POLICY_P10 = "D1-P10-v1"
D1_POLICY_C = "D1-C-v1"
D1_POLICY_SEMI_HARD = "D1-C-SH6-40-v1"
D1_POLICIES = frozenset({D1_POLICY_P10, D1_POLICY_C, D1_POLICY_SEMI_HARD})
D1_PAIR_CONTRACT = "d1-exact-1-positive-5-negatives-v1"
D1_SEED = 2026
D1_CANDIDATE_WINDOWS = frozenset({40, 80})

logger = logging.getLogger("legal.training.d1_self_mining")

REQUIRED_PROVENANCE_HASHES = (
    "code_commit",
    "working_tree_diff_sha256",
    "config_sha256",
    "base_model_revision",
    "tokenizer_sha256",
    "clean_incumbent_adapter_sha256",
    "candidate_cache_sha256",
    "lexical_index_sha256",
    "dense_index_sha256",
    "data_tree_sha256",
    "corpus_tree_sha256",
)

_HEX_64 = re.compile(r"^[0-9a-f]{64}$")


class RawChunkScorer(Protocol):
    def score_chunks_raw(self, query: str, passages: list[str]) -> np.ndarray: ...


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_canonical_stream(value: Any) -> str:
    """SHA-256 trên cùng byte stream với :func:`canonical_json_bytes`.

    Dùng ``JSONEncoder.iterencode`` với đúng tham số của ``canonical_json_bytes``
    nên digest đồng nhất bit, nhưng peak memory O(chunk) thay vì O(toàn payload)
    — tránh spike GB khi hash manifest retrieval ~6500 query.
    """

    encoder = json.JSONEncoder(
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    digest = hashlib.sha256()
    for piece in encoder.iterencode(value):
        digest.update(piece.encode("utf-8"))
    digest.update(b"\n")
    return digest.hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_incumbent_adapter(
    model_path: str | Path,
    *,
    expected_adapter_sha256: str,
    expected_base_model: str = "BAAI/bge-reranker-v2-m3",
) -> dict[str, str]:
    """Fail before scoring when the frozen LoRA adapter is absent or wrong."""

    root = Path(model_path)
    config_path = root / "adapter_config.json"
    weights_path = root / "adapter_model.safetensors"
    tokenizer_path = root / "tokenizer.json"
    missing = [
        str(path.name)
        for path in (config_path, weights_path, tokenizer_path)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Incumbent adapter thiếu: {', '.join(missing)}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("base_model_name_or_path") != expected_base_model:
        raise ValueError(
            "Incumbent base model mismatch: "
            f"{config.get('base_model_name_or_path')} != {expected_base_model}"
        )
    expected_targets = {"query", "key", "value"}
    actual_targets = set(config.get("target_modules") or [])
    frozen = (
        int(config.get("r", -1)) == 16
        and int(config.get("lora_alpha", -1)) == 32
        and math.isclose(float(config.get("lora_dropout", -1)), 0.05, abs_tol=1e-12)
        and expected_targets <= actual_targets
    )
    if not frozen:
        raise ValueError("Incumbent LoRA config drift (r/alpha/dropout/targets)")
    actual_adapter_sha256 = sha256_file(weights_path)
    if actual_adapter_sha256 != expected_adapter_sha256:
        raise ValueError(
            "Incumbent adapter SHA mismatch: "
            f"{actual_adapter_sha256} != {expected_adapter_sha256}"
        )
    return {
        "base_model_revision": expected_base_model,
        "clean_incumbent_adapter_sha256": actual_adapter_sha256,
        "tokenizer_sha256": sha256_file(tokenizer_path),
    }


def split_bucket(question_id: str, seed: int = D1_SEED) -> int:
    value = hashlib.sha256(f"D1|{seed}|{question_id}".encode()).hexdigest()[:8]
    return int(value, 16) % 20


def _validate_hash(value: Any, field: str) -> None:
    if field in {"code_commit", "base_model_revision"}:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Thiếu provenance bắt buộc: {field}")
        return
    if not isinstance(value, str) or _HEX_64.fullmatch(value) is None:
        raise ValueError(f"{field} phải là SHA-256 lowercase 64 ký tự")


def validate_provenance(provenance: Mapping[str, Any]) -> None:
    for field in REQUIRED_PROVENANCE_HASHES:
        if field not in provenance:
            raise ValueError(f"Thiếu provenance bắt buộc: {field}")
        _validate_hash(provenance[field], field)


def _query_id(question: Question | Mapping[str, Any]) -> str:
    if isinstance(question, Question):
        return question.question_id
    return str(question["question_id"])


def _query_text(question: Question | Mapping[str, Any]) -> str:
    if isinstance(question, Question):
        return question.text
    return str(question["query"])


def _gold_ids(question: Question | Mapping[str, Any]) -> tuple[str, ...]:
    if isinstance(question, Question):
        return tuple(question.positive_document_ids)
    values = question.get("all_gold_document_ids", ())
    return tuple(str(value) for value in values)


def filter_dev_before_calls(
    questions: Iterable[Question | Mapping[str, Any]], dev_ids: set[str]
) -> list[Question | Mapping[str, Any]]:
    """Set-subtract dev IDs before any provider, retriever, or scorer call."""

    source = list(questions)
    if not dev_ids:
        return source
    return [question for question in source if _query_id(question) not in dev_ids]


def _normalization_hash(text: str) -> str:
    return sha256_bytes(normalize_text(text).encode("utf-8"))


def normalized_instrument_family(document: Document) -> tuple[str, dict[str, Any]]:
    """Build a redundancy key from observed fields without inferring legal truth."""

    metadata = document.metadata
    doc_type = str(metadata.get("doc_type") or "").strip().lower()
    doc_number = str(metadata.get("doc_number") or "").strip().upper()
    number_match = re.search(r"\d+(?:-\d+)*", doc_number)
    issuer_matches = re.findall(r"[A-ZĐ]{2,}(?:-[A-ZĐ]{2,})*", doc_number)
    number_stem = number_match.group(0) if number_match else ""
    issuer = issuer_matches[-1] if issuer_matches else ""
    observed = {
        "doc_type": bool(doc_type),
        "number_stem": bool(number_stem),
        "issuer": bool(issuer),
        "source": "document.metadata(parse_link_metadata)",
    }
    if not all((doc_type, number_stem, issuer)):
        return f"unknown:{document.document_id}", observed
    return f"{doc_type}|{number_stem}|{issuer}", observed


def make_serving_candidate_provider(
    ranker: HybridRanker,
    documents: list[Document],
    *,
    candidate_k: int = 40,
    chunk_k: int = 5,
) -> Callable[[Question | Mapping[str, Any]], list[dict[str, Any]]]:
    """Return a provider that reuses exact serving RRF and sparse chunk helpers."""

    if candidate_k not in D1_CANDIDATE_WINDOWS or chunk_k != 5:
        raise ValueError(
            f"D1 candidate_k phải thuộc {sorted(D1_CANDIDATE_WINDOWS)} và chunk_k=5"
        )
    by_id = {document.document_id: document for document in documents}

    def provide(question: Question | Mapping[str, Any]) -> list[dict[str, Any]]:
        query = _query_text(question)
        gold_ids = set(_gold_ids(question))
        bundle = ranker.retrieval_score_bundle(query)
        if bundle.fusion != "rrf":
            raise ValueError(f"D1 cần fusion=rrf, nhận {bundle.fusion}")
        initial_order = np.argsort(-bundle.combined, kind="stable")[:candidate_k]
        if len(initial_order) != candidate_k:
            raise ValueError(f"D1 cần đúng {candidate_k} candidate documents")
        sparse_ranks = stable_descending_ranks(bundle.sparse_combined)
        dense_ranks = stable_descending_ranks(bundle.dense)
        rrf_ranks = stable_descending_ranks(bundle.combined)
        sparse_chunk_scores = ranker.lexical.score_chunks(query)
        # Older/frozen D1 test doubles predate the production chunk-selection
        # switch.  Treat a missing attribute as the historical sparse mode.
        if getattr(ranker, "chunk_selection", "sparse") == "dense":
            if ranker.dense is None:
                raise RuntimeError(
                    "D1 chunk_selection=dense cần retrieval.dense.enabled=true"
                )
            chunk_scores = ranker.dense.chunk_scores(query)
        else:
            chunk_scores = sparse_chunk_scores
        ordered_docs = [documents[int(index)] for index in initial_order]
        groups = ranker.lexical.best_chunk_indices(
            query, ordered_docs, k=chunk_k, scores=chunk_scores
        )
        gold_hashes = {
            _normalization_hash(by_id[document_id].searchable_text)
            for document_id in gold_ids
            if document_id in by_id
        }
        candidates: list[dict[str, Any]] = []
        for hybrid_rank, (document_index, document, indices) in enumerate(
            zip(initial_order, ordered_docs, groups), start=1
        ):
            if not 1 <= len(indices) <= chunk_k:
                raise ValueError(
                    f"{document.document_id} có {len(indices)} chunks; D1 cần 1..{chunk_k} "
                    "production-selected chunks"
                )
            family, family_provenance = normalized_instrument_family(document)
            document_hash = _normalization_hash(document.searchable_text)
            chunks = []
            for chunk_rank, chunk_index in enumerate(indices, start=1):
                chunk = ranker.lexical.chunks[int(chunk_index)]
                chunk_text = f"{chunk.title}\n{chunk.content}".strip()
                chunks.append(
                    {
                        "chunk_id": f"{document.document_id}::chunk::{int(chunk_index)}",
                        "chunk_index": int(chunk_index),
                        "chunk_text": chunk_text,
                        "chunk_text_sha256": sha256_bytes(chunk_text.encode("utf-8")),
                        "sparse_chunk_rank": chunk_rank,
                        "selection_score": float(chunk_scores[int(chunk_index)]),
                        "sparse_score": float(sparse_chunk_scores[int(chunk_index)]),
                    }
                )
            metadata_observed = {
                key: document.metadata.get(key)
                for key in ("doc_type", "doc_number", "year", "category", "link")
            }
            candidates.append(
                {
                    "candidate_document_id": document.document_id,
                    "hybrid_rank": hybrid_rank,
                    "sparse_rank": int(sparse_ranks[int(document_index)]),
                    "dense_rank": int(dense_ranks[int(document_index)]),
                    "rrf_rank": int(rrf_ranks[int(document_index)]),
                    "rrf_score": float(bundle.combined[int(document_index)]),
                    "retrieval_score": float(bundle.combined[int(document_index)]),
                    "document_text_sha256": document_hash,
                    "exact_duplicate_of_gold": bool(
                        document.document_id not in gold_ids and document_hash in gold_hashes
                    ),
                    "confirmed_duplicate_of_gold": False,
                    "confirmed_alias_of_gold": False,
                    "alias_provenance": None,
                    "near_duplicate_score": None,
                    "normalized_instrument_family": family,
                    "family_provenance": family_provenance,
                    "relation_flags": [],
                    "vintage_flags": [],
                    "metadata_provenance": metadata_observed,
                    "ambiguous": family.startswith("unknown:"),
                    "ambiguity_reasons": (
                        ["missing_instrument_family_metadata"]
                        if family.startswith("unknown:")
                        else []
                    ),
                    "chunk_count": len(chunks),
                    "chunk_k_limit": chunk_k,
                    "chunks": chunks,
                }
            )
        return candidates

    return provide


def build_candidate_manifest(
    questions: Iterable[Question | Mapping[str, Any]],
    dev_ids: set[str],
    candidate_provider: Callable[[Question | Mapping[str, Any]], list[dict[str, Any]]],
    provenance: Mapping[str, Any],
    *,
    candidate_k: int = 40,
    chunk_k: int = 5,
    seed: int = D1_SEED,
) -> dict[str, Any]:
    """Build a serving-aligned manifest after pre-call dev subtraction."""

    if seed != D1_SEED:
        raise ValueError(f"D1 seed phải là {D1_SEED}")
    if candidate_k not in D1_CANDIDATE_WINDOWS or chunk_k != 5:
        raise ValueError(
            f"D1 candidate_k phải thuộc {sorted(D1_CANDIDATE_WINDOWS)} và chunk_k=5"
        )
    source_questions = list(questions)
    filtered = filter_dev_before_calls(source_questions, dev_ids)
    total_filtered = len(filtered)
    retrieval_started = time.perf_counter()
    logger.info(
        "D1 retrieval candidates started: queries=%d (dev excluded=%d)",
        total_filtered,
        len(source_questions) - total_filtered,
    )
    rows: list[dict[str, Any]] = []
    for query_position, question in enumerate(filtered, start=1):
        # candidate_provider đã build structures mới hoàn toàn mỗi lần gọi
        # nên không cần deepcopy thêm (tiết kiệm ~2x transient mỗi query).
        candidates = candidate_provider(question)
        qid = _query_id(question)
        document_ids = [str(row["candidate_document_id"]) for row in candidates]
        if len(candidates) != candidate_k or len(set(document_ids)) != candidate_k:
            raise ValueError(f"{qid}: candidate window phải có đúng {candidate_k} docs unique")
        for expected_rank, candidate in enumerate(candidates, start=1):
            if int(candidate.get("hybrid_rank", -1)) != expected_rank:
                raise ValueError(f"{qid}: hybrid rank/order không liên tục")
            chunks = candidate.get("chunks")
            if not isinstance(chunks, list) or not 1 <= len(chunks) <= chunk_k:
                raise ValueError(
                    f"{qid}/{document_ids[expected_rank - 1]}: cần 1..{chunk_k} chunks"
                )
            chunk_ids = [str(chunk["chunk_id"]) for chunk in chunks]
            if len(set(chunk_ids)) != len(chunks):
                raise ValueError(f"{qid}/{document_ids[expected_rank - 1]}: chunk IDs trùng")
        rows.append(
            {
                "query_id": qid,
                "query": _query_text(question),
                "query_text_sha256": sha256_bytes(_query_text(question).encode("utf-8")),
                "split_bucket": split_bucket(qid, seed),
                "all_gold_document_ids": list(_gold_ids(question)),
                "dev_overlap": False,
                "candidates": candidates,
            }
        )
        if query_position == 1 or query_position % 50 == 0 or query_position == total_filtered:
            log_progress(
                logger,
                "D1 retrieval candidates",
                query_position,
                total_filtered,
                retrieval_started,
                extra=f"query_id={qid}, {memory_extra()}",
            )
    query_ids = [row["query_id"] for row in rows]
    if len(set(query_ids)) != len(query_ids):
        raise ValueError("Candidate manifest có query ID trùng")
    if set(query_ids) & dev_ids:
        raise AssertionError("Dev leakage trong candidate manifest")

    complete_provenance = dict(provenance)
    # Hash streaming: cùng digest với canonical_json_bytes nhưng không
    # materialize toàn bộ JSON string (~GB) trong RAM.
    payload_hash = sha256_canonical_stream(rows)
    complete_provenance["candidate_cache_sha256"] = payload_hash
    validate_provenance(complete_provenance)
    for query in rows:
        for candidate in query["candidates"]:
            candidate["hashes"] = copy.deepcopy(complete_provenance)
    return {
        "schema_version": D1_SCHEMA_VERSION,
        "manifest_type": "candidate",
        "seed": seed,
        "candidate_k": candidate_k,
        "chunk_k": chunk_k,
        "provenance": complete_provenance,
        "query_count": len(rows),
        "excluded_dev_query_count": len(source_questions) - len(rows),
        "queries": rows,
    }


def _validate_candidate_manifest(manifest: Mapping[str, Any]) -> None:
    if manifest.get("schema_version") != D1_SCHEMA_VERSION:
        raise ValueError("Sai candidate schema_version")
    if manifest.get("manifest_type") != "candidate":
        raise ValueError("Không phải candidate manifest")
    if int(manifest.get("seed", -1)) != D1_SEED:
        raise ValueError("Candidate manifest sai seed")
    candidate_k = int(manifest.get("candidate_k", -1))
    if candidate_k not in D1_CANDIDATE_WINDOWS or int(manifest.get("chunk_k", -1)) != 5:
        raise ValueError("Candidate manifest drift candidate_k/chunk_k")
    validate_provenance(manifest.get("provenance", {}))
    for query in manifest.get("queries", []):
        if query.get("dev_overlap") is not False:
            raise ValueError(f"{query.get('query_id')}: dev overlap")
        candidates = query.get("candidates", [])
        if len(candidates) != candidate_k:
            raise ValueError(
                f"{query.get('query_id')}: không đủ {candidate_k} candidates"
            )
        if len({row.get("candidate_document_id") for row in candidates}) != candidate_k:
            raise ValueError(f"{query.get('query_id')}: candidate docs không unique")
        for row in candidates:
            if not 1 <= len(row.get("chunks", [])) <= 5:
                raise ValueError(f"{query.get('query_id')}: candidate cần 1..5 chunks")


def rebind_candidate_manifest_provenance(
    candidate_manifest: Mapping[str, Any], provenance: Mapping[str, Any]
) -> dict[str, Any]:
    """Attach a newly frozen incumbent to an already retrieved candidate cache."""

    rebound = copy.deepcopy(candidate_manifest)
    for query in rebound.get("queries", []):
        for candidate in query.get("candidates", []):
            candidate.pop("hashes", None)
    complete = dict(provenance)
    complete["candidate_cache_sha256"] = sha256_canonical_stream(
        rebound.get("queries", [])
    )
    validate_provenance(complete)
    rebound["provenance"] = complete
    for query in rebound.get("queries", []):
        for candidate in query.get("candidates", []):
            candidate["hashes"] = copy.deepcopy(complete)
    _validate_candidate_manifest(rebound)
    return rebound


def _raw_scores(scorer: RawChunkScorer, query: str, passages: list[str]) -> np.ndarray:
    method = getattr(scorer, "score_chunks_raw", None)
    if method is None:
        raise TypeError("D1 scorer phải expose score_chunks_raw; không reconstruct từ sigmoid")
    values = np.asarray(method(query, passages), dtype=np.float32)
    if values.shape != (len(passages),):
        raise ValueError(f"Scorer trả shape {values.shape}, cần {(len(passages),)}")
    if not np.all(np.isfinite(values)):
        raise ValueError("Scorer trả raw logit không finite")
    return values


def _best_positive(scored_candidates: list[dict[str, Any]], gold_ids: set[str]) -> dict[str, Any] | None:
    best: tuple[float, int, int, dict[str, Any], dict[str, Any]] | None = None
    for candidate_order, candidate in enumerate(scored_candidates):
        if candidate["candidate_document_id"] not in gold_ids:
            continue
        for chunk_order, chunk in enumerate(candidate["chunks"]):
            key = (float(chunk["sparse_score"]), -candidate_order, -chunk_order)
            if best is None or key > best[:3]:
                best = (*key, candidate, chunk)
    if best is None:
        return None
    candidate, chunk = best[3], best[4]
    return {
        "document_id": candidate["candidate_document_id"],
        "chunk_id": chunk["chunk_id"],
        "passage": chunk["chunk_text"],
        "passage_sha256": chunk["chunk_text_sha256"],
        "raw_logit": float(chunk["raw_logit"]),
        "sigmoid_score": float(chunk["sigmoid_score"]),
        "policy": "production_sparse_best",
    }


def build_d0_pair_rows(
    candidate_manifest: Mapping[str, Any],
    *,
    query_ids: set[str] | None = None,
    perc_pos: float = 0.95,
) -> tuple[list[dict[str, Any]], list[str], dict[str, int]]:
    """Materialize the isolated production-style D0 mini baseline.

    The policy mirrors the live document-level miner: production sparse-best
    positive, skip hybrid ranks 1--5, apply the sparse PercPos guard, then take
    five deterministic semi-hard samples. It is intentionally not a D1 pair
    contract because D0 passages are sparse-best rather than incumbent MaxP.
    """

    _validate_candidate_manifest(candidate_manifest)
    if int(candidate_manifest["candidate_k"]) != 40:
        raise ValueError("D0 baseline khóa candidate_k=40; Pool80 chỉ được score")
    rows: list[dict[str, Any]] = []
    eligible_ids: list[str] = []
    stats = {"gold_outside_candidate_window": 0, "insufficient_negatives": 0}
    for query in candidate_manifest["queries"]:
        qid = str(query["query_id"])
        if query_ids is not None and qid not in query_ids:
            continue
        gold_ids = {str(value) for value in query["all_gold_document_ids"]}
        positive_options: list[tuple[float, int, dict[str, Any], dict[str, Any]]] = []
        for candidate_order, candidate in enumerate(query["candidates"]):
            if candidate["candidate_document_id"] not in gold_ids:
                continue
            chunk = max(
                candidate["chunks"],
                key=lambda row: float(row["sparse_score"]),
            )
            positive_options.append(
                (float(chunk["sparse_score"]), -candidate_order, candidate, chunk)
            )
        if not positive_options:
            stats["gold_outside_candidate_window"] += 1
            continue
        _, _, positive_candidate, positive_chunk = max(
            positive_options, key=lambda value: value[:2]
        )
        positive_score = float(positive_chunk["sparse_score"])
        negative_options: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for candidate in query["candidates"]:
            if candidate["candidate_document_id"] in gold_ids:
                continue
            if int(candidate["hybrid_rank"]) <= 5:
                continue
            best_chunk = max(
                candidate["chunks"], key=lambda row: float(row["sparse_score"])
            )
            if positive_score > 1e-6 and float(best_chunk["sparse_score"]) > perc_pos * positive_score:
                continue
            negative_options.append((candidate, best_chunk))
        if len(negative_options) < 5:
            stats["insufficient_negatives"] += 1
            continue
        rng = random.Random(_selection_seed(qid, D1_SEED, "D0-production-mini-v1"))
        picked = rng.sample(negative_options, 5)
        eligible_ids.append(qid)
        common = {"question_id": qid, "query": query["query"], "baseline_policy": "D0-v1"}
        rows.append(
            {
                **common,
                "document_id": positive_candidate["candidate_document_id"],
                "chunk_id": positive_chunk["chunk_id"],
                "passage": positive_chunk["chunk_text"],
                "label": 1,
                "retrieval_score": positive_score,
            }
        )
        for candidate, chunk in picked:
            rows.append(
                {
                    **common,
                    "document_id": candidate["candidate_document_id"],
                    "chunk_id": chunk["chunk_id"],
                    "passage": chunk["chunk_text"],
                    "label": 0,
                    "retrieval_score": float(chunk["sparse_score"]),
                }
            )
    return rows, eligible_ids, stats


def score_one_query(
    query: Mapping[str, Any],
    scorer: RawChunkScorer,
    *,
    retrieval_blend: float = 0.25,
    reranker_fusion: str = "weighted",
    rrf_k: float = 60.0,
    candidate_k: int = 40,
) -> tuple[dict[str, Any], int]:
    """Score một query row, trả về (scored_query_row, passage_count).

    Body dùng chung cho cả path full-materialization
    (:func:`score_candidate_manifest`) và path streaming — cùng bytes output.
    """

    flat_passages = [
        str(chunk["chunk_text"])
        for candidate in query["candidates"]
        for chunk in candidate["chunks"]
    ]
    # Match serving: score the complete frozen candidate chunk window in one
    # ordered stream, with batching owned by TransformerReranker.
    flat_raw_logits = _raw_scores(scorer, str(query["query"]), flat_passages)
    scored_candidates: list[dict[str, Any]] = []
    offset = 0
    for source_candidate in query["candidates"]:
        candidate = copy.deepcopy(source_candidate)
        chunk_count = len(candidate["chunks"])
        raw_logits = flat_raw_logits[offset : offset + chunk_count]
        offset += chunk_count
        sigmoid_scores = _sigmoid(raw_logits)
        for chunk, raw_logit, sigmoid_score in zip(
            candidate["chunks"], raw_logits, sigmoid_scores
        ):
            chunk["raw_logit"] = float(raw_logit)
            chunk["sigmoid_score"] = float(sigmoid_score)
        argmax = int(np.argmax(raw_logits))
        max_chunk = candidate["chunks"][argmax]
        candidate["maxp_argmax_chunk_id"] = max_chunk["chunk_id"]
        candidate["maxp_argmax_chunk_text_sha256"] = max_chunk["chunk_text_sha256"]
        candidate["maxp_raw_logit"] = float(raw_logits[argmax])
        candidate["maxp_sigmoid_score"] = float(sigmoid_scores[argmax])
        scored_candidates.append(candidate)
    if offset != len(flat_raw_logits):
        raise AssertionError("D1 flat chunk-score offsets không khớp manifest")
    maxp_scores = np.asarray(
        [candidate["maxp_sigmoid_score"] for candidate in scored_candidates],
        dtype=np.float32,
    )
    retrieval_scores = np.asarray(
        [candidate["rrf_score"] for candidate in scored_candidates],
        dtype=np.float32,
    )
    if reranker_fusion == "rrf":
        serving_scores = rrf_fuse(maxp_scores, retrieval_scores, k=rrf_k)
    else:
        serving_scores = blend_reranker_scores(
            maxp_scores, retrieval_scores, retrieval_blend
        )
    for candidate, serving_score in zip(scored_candidates, serving_scores):
        candidate["serving_score"] = float(serving_score)
    serving_ranks = stable_descending_ranks(serving_scores)
    for candidate, rank in zip(scored_candidates, serving_ranks):
        candidate["candidate_pre_ltr_rank"] = int(rank)
    gold_ids = {str(value) for value in query["all_gold_document_ids"]}
    positive = _best_positive(scored_candidates, gold_ids)
    gold_candidates = [
        candidate
        for candidate in scored_candidates
        if candidate["candidate_document_id"] in gold_ids
    ]
    if positive is None:
        eligible = False
        ineligible_reason = f"gold_not_in_frozen_top{candidate_k}"
        best_gold = None
    else:
        eligible = True
        ineligible_reason = None
        best_gold_candidate = max(
            gold_candidates,
            key=lambda row: (row["maxp_raw_logit"], -row["hybrid_rank"]),
        )
        best_gold = {
            "document_id": best_gold_candidate["candidate_document_id"],
            "raw_logit": best_gold_candidate["maxp_raw_logit"],
        }
    return (
        {
            **{key: copy.deepcopy(value) for key, value in query.items() if key != "candidates"},
            "eligible_in_baseline": eligible,
            "ineligible_reason": ineligible_reason,
            "selected_positive": positive,
            "best_gold": best_gold,
            "candidates": scored_candidates,
        },
        len(flat_passages),
    )


def score_candidate_manifest(
    candidate_manifest: Mapping[str, Any],
    scorer: RawChunkScorer,
    *,
    retrieval_blend: float = 0.25,
    reranker_fusion: str = "weighted",
    rrf_k: float = 60.0,
    progress_label: str = "D1 raw MaxP scoring",
) -> dict[str, Any]:
    """Score five frozen chunks/doc and persist MaxP plus exact pre-LTR order."""

    _validate_candidate_manifest(candidate_manifest)
    if not math.isclose(float(retrieval_blend), 0.25, abs_tol=1e-12):
        raise ValueError("D1 khóa retrieval_blend=0.25")
    if reranker_fusion not in {"weighted", "rrf"}:
        raise ValueError("D1 reranker_fusion phải là weighted hoặc rrf")
    scored_queries: list[dict[str, Any]] = []
    total_queries = len(candidate_manifest["queries"])
    total_passages = sum(
        len(candidate["chunks"])
        for query in candidate_manifest["queries"]
        for candidate in query["candidates"]
    )
    processed_passages = 0
    started = time.perf_counter()
    logger.info(
        "%s started: queries=%d, passages=%d, candidate_k=%d, chunk_k=%d",
        progress_label,
        total_queries,
        total_passages,
        int(candidate_manifest["candidate_k"]),
        int(candidate_manifest["chunk_k"]),
    )
    for query_index, query in enumerate(candidate_manifest["queries"], start=1):
        scored_query, passage_count = score_one_query(
            query,
            scorer,
            retrieval_blend=retrieval_blend,
            reranker_fusion=reranker_fusion,
            rrf_k=rrf_k,
            candidate_k=int(candidate_manifest["candidate_k"]),
        )
        processed_passages += passage_count
        scored_queries.append(scored_query)
        if query_index == 1 or query_index % 10 == 0 or query_index == total_queries:
            log_progress(
                logger,
                progress_label,
                query_index,
                total_queries,
                started,
                extra=(
                    f"query_id={query['query_id']}, "
                    f"passages={processed_passages}/{total_passages}, "
                    f"{memory_extra()}"
                ),
            )
    result = {
        "schema_version": D1_SCHEMA_VERSION,
        "manifest_type": "scored",
        "policy_version": D1_POLICY_P10,
        "seed": D1_SEED,
        "candidate_k": int(candidate_manifest["candidate_k"]),
        "chunk_k": 5,
        "retrieval_blend": retrieval_blend,
        "reranker_fusion": reranker_fusion,
        "rrf_k": rrf_k if reranker_fusion == "rrf" else None,
        "provenance": copy.deepcopy(candidate_manifest["provenance"]),
        "source_candidate_manifest_sha256": sha256_bytes(
            canonical_json_bytes(candidate_manifest)
        ),
        "queries": scored_queries,
    }
    validate_scored_manifest(result)
    return result


def validate_scored_row(
    query: Mapping[str, Any], *, candidate_k: int
) -> None:
    """Per-query checks của :func:`validate_scored_manifest` — dùng khi streaming."""

    if query.get("dev_overlap") is not False:
        raise ValueError(f"{query.get('query_id')}: dev overlap")
    candidates = query.get("candidates", [])
    if len(candidates) != candidate_k:
        raise ValueError(
            f"{query.get('query_id')}: scored window không đủ {candidate_k}"
        )
    ranks = sorted(int(row["candidate_pre_ltr_rank"]) for row in candidates)
    if ranks != list(range(1, candidate_k + 1)):
        raise ValueError(
            f"{query.get('query_id')}: pre-LTR ranks không phải 1..{candidate_k}"
        )
    for candidate in candidates:
        chunks = candidate.get("chunks", [])
        if not 1 <= len(chunks) <= 5:
            raise ValueError(f"{query.get('query_id')}: scored candidate cần 1..5 chunks")
        raw = np.asarray([chunk["raw_logit"] for chunk in chunks], dtype=np.float32)
        argmax = int(np.argmax(raw))
        if candidate["maxp_argmax_chunk_id"] != chunks[argmax]["chunk_id"]:
            raise ValueError(f"{query.get('query_id')}: MaxP argmax provenance sai")


def validate_scored_manifest(manifest: Mapping[str, Any]) -> None:
    if manifest.get("schema_version") != D1_SCHEMA_VERSION:
        raise ValueError("Sai scored schema_version")
    if manifest.get("manifest_type") != "scored":
        raise ValueError("Không phải scored manifest")
    if int(manifest.get("seed", -1)) != D1_SEED:
        raise ValueError("Scored manifest sai seed")
    if not math.isclose(float(manifest.get("retrieval_blend", -1)), 0.25, abs_tol=1e-12):
        raise ValueError("Scored manifest sai retrieval blend")
    reranker_fusion = str(manifest.get("reranker_fusion", "weighted"))
    if reranker_fusion not in {"weighted", "rrf"}:
        raise ValueError("Scored manifest sai reranker fusion")
    validate_provenance(manifest.get("provenance", {}))
    _validate_hash(manifest.get("source_candidate_manifest_sha256"), "candidate_cache_sha256")
    candidate_k = int(manifest.get("candidate_k", -1))
    if candidate_k not in D1_CANDIDATE_WINDOWS:
        raise ValueError(f"Scored manifest candidate_k không hỗ trợ: {candidate_k}")
    if int(manifest.get("chunk_k", -1)) != 5:
        raise ValueError("Scored manifest chunk_k phải bằng 5")
    for query in manifest.get("queries", []):
        validate_scored_row(query, candidate_k=candidate_k)


def _guard_candidates(query: Mapping[str, Any]) -> list[dict[str, Any]]:
    gold_ids = {str(value) for value in query["all_gold_document_ids"]}
    seen_docs: set[str] = set()
    guarded: list[dict[str, Any]] = []
    for source in query["candidates"]:
        candidate = copy.deepcopy(source)
        document_id = str(candidate["candidate_document_id"])
        reasons: list[str] = []
        status = "safe"
        if document_id in gold_ids:
            status = "excluded"
            reasons.append("known_positive")
        elif document_id in seen_docs:
            status = "excluded"
            reasons.append("same_document_duplicate")
        elif candidate.get("exact_duplicate_of_gold"):
            status = "quarantine"
            reasons.append("exact_duplicate_of_gold")
        elif candidate.get("confirmed_duplicate_of_gold"):
            status = "quarantine"
            reasons.append("confirmed_duplicate_of_gold")
        elif candidate.get("confirmed_alias_of_gold"):
            status = "quarantine"
            reasons.append("confirmed_alias_of_gold")
        seen_docs.add(document_id)
        candidate["guard_status"] = status
        candidate["guard_reasons"] = reasons
        guarded.append(candidate)
    return guarded


def _selection_seed(question_id: str, seed: int, policy_version: str) -> int:
    digest = hashlib.sha256(f"{seed}|{question_id}|{policy_version}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _family(candidate: Mapping[str, Any]) -> str:
    return str(
        candidate.get("normalized_instrument_family")
        or f"unknown:{candidate['candidate_document_id']}"
    )


def _weighted_pick(
    candidates: list[dict[str, Any]], rng: random.Random
) -> tuple[dict[str, Any], float, float]:
    logits = [float(candidate["maxp_raw_logit"]) for candidate in candidates]
    offset = max(logits)
    weights = [math.exp(value - offset) for value in logits]
    total = sum(weights)
    draw = rng.random()
    cumulative = 0.0
    for candidate, weight in zip(candidates, weights):
        probability = weight / total
        cumulative += probability
        if draw <= cumulative:
            return candidate, probability, draw
    return candidates[-1], weights[-1] / total, draw


def _selection_row(
    candidate: Mapping[str, Any],
    index: int,
    bucket: str,
    *,
    rng_seed: int,
    pool_size: int | None = None,
    probability: float | None = None,
    draw: float | None = None,
    family_cap_applied: bool = True,
) -> dict[str, Any]:
    row = copy.deepcopy(candidate)
    maxp_chunk = next(
        chunk for chunk in row["chunks"] if chunk["chunk_id"] == row["maxp_argmax_chunk_id"]
    )
    row.update(
        {
            "selected": True,
            "selection_index": index,
            "selection_bucket": bucket,
            "sampling_pool_size": pool_size,
            "sampling_probability": probability,
            "rng_seed": rng_seed,
            "rng_draw": draw,
            "family_cap_applied": family_cap_applied,
            "training_chunk_id": row["maxp_argmax_chunk_id"],
            "training_passage": maxp_chunk["chunk_text"],
            "training_passage_sha256": maxp_chunk["chunk_text_sha256"],
        }
    )
    return row


def _p10_selection(query: Mapping[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
    guarded = _guard_candidates(query)
    safe = [candidate for candidate in guarded if candidate["guard_status"] == "safe"]
    safe.sort(
        key=lambda row: (
            -float(row["maxp_raw_logit"]),
            int(row["candidate_pre_ltr_rank"]),
            str(row["candidate_document_id"]),
        )
    )
    if len(safe) < 5:
        return [], "fewer_than_five_safe_unique_documents"
    rng_seed = _selection_seed(str(query["query_id"]), D1_SEED, D1_POLICY_P10)
    rng = random.Random(rng_seed)
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    family_counts: Counter[str] = Counter()

    def add(candidate: dict[str, Any], bucket: str, **metadata: Any) -> None:
        document_id = str(candidate["candidate_document_id"])
        if document_id in selected_ids:
            return
        selected_ids.add(document_id)
        family_counts[_family(candidate)] += 1
        selected.append(
            _selection_row(
                candidate,
                len(selected) + 1,
                bucket,
                rng_seed=rng_seed,
                **metadata,
            )
        )

    add(safe[0], "hardest")
    top10 = [candidate for candidate in safe if int(candidate["candidate_pre_ltr_rank"]) <= 10]
    sample_pool = [
        candidate
        for candidate in top10
        if candidate["candidate_document_id"] not in selected_ids
    ]
    while len(selected) < 5:
        eligible = [
            candidate
            for candidate in sample_pool
            if candidate["candidate_document_id"] not in selected_ids
            and family_counts[_family(candidate)] < 2
        ]
        if not eligible:
            break
        chosen, probability, draw = _weighted_pick(eligible, rng)
        add(
            chosen,
            "sample_top10",
            pool_size=len(eligible),
            probability=probability,
            draw=draw,
        )
        sample_pool = [
            candidate
            for candidate in sample_pool
            if candidate["candidate_document_id"] != chosen["candidate_document_id"]
        ]

    ranks_11_40 = [
        candidate for candidate in safe if int(candidate["candidate_pre_ltr_rank"]) >= 11
    ]
    for bucket, candidates in (("backfill_top10", top10), ("backfill_top40", ranks_11_40)):
        for candidate in candidates:
            if len(selected) >= 5:
                break
            if candidate["candidate_document_id"] in selected_ids:
                continue
            if family_counts[_family(candidate)] >= 2:
                continue
            add(candidate, bucket)

    if len(selected) < 5:
        for candidate in safe:
            if len(selected) >= 5:
                break
            if candidate["candidate_document_id"] in selected_ids:
                continue
            add(candidate, "family_relax", family_cap_applied=False)
    if len(selected) != 5:
        return [], "fewer_than_five_safe_unique_documents_after_family_relax"
    return selected, None


def _uniform_rank_window_selection(
    query: Mapping[str, Any],
    *,
    policy_version: str,
    rank_min: int,
    rank_max: int,
    selection_bucket: str,
) -> tuple[list[dict[str, Any]], str | None]:
    guarded = _guard_candidates(query)
    safe = [
        candidate
        for candidate in guarded
        if candidate["guard_status"] == "safe"
        and rank_min <= int(candidate["candidate_pre_ltr_rank"]) <= rank_max
    ]
    safe.sort(
        key=lambda row: (
            int(row["candidate_pre_ltr_rank"]),
            str(row["candidate_document_id"]),
        )
    )
    if len(safe) < 5:
        return [], f"fewer_than_five_safe_documents_in_rank_{rank_min}_{rank_max}"
    rng_seed = _selection_seed(str(query["query_id"]), D1_SEED, policy_version)
    rng = random.Random(rng_seed)
    indices = rng.sample(range(len(safe)), 5)
    selected = [
        _selection_row(
            safe[index],
            position,
            selection_bucket,
            rng_seed=rng_seed,
            pool_size=len(safe),
            probability=1.0 / len(safe),
            draw=None,
            family_cap_applied=False,
        )
        for position, index in enumerate(indices, start=1)
    ]
    return selected, None


def _conservative_selection(
    query: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], str | None]:
    """Historical D1-C comparator; preserve its frozen ranks 6--30 semantics."""

    return _uniform_rank_window_selection(
        query,
        policy_version=D1_POLICY_C,
        rank_min=6,
        rank_max=30,
        selection_bucket="uniform_rank_6_30",
    )


def _semi_hard_selection(
    query: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], str | None]:
    """Uniform semi-hard sample from serving ranks 6--40 without risk filtering."""

    return _uniform_rank_window_selection(
        query,
        policy_version=D1_POLICY_SEMI_HARD,
        rank_min=6,
        rank_max=40,
        selection_bucket="uniform_rank_6_40",
    )


def select_one_query(
    source_query: Mapping[str, Any],
    *,
    policy_version: str = D1_POLICY_P10,
) -> dict[str, Any]:
    """Select negatives cho một scored query row — dùng chung cho cả path
    full-materialization (:func:`select_from_scored_manifest`) và streaming."""

    query = copy.deepcopy(source_query)
    guarded = _guard_candidates(query)
    if not query.get("eligible_in_baseline"):
        selected: list[dict[str, Any]] = []
        ineligible_reason = query.get("ineligible_reason") or "baseline_ineligible"
    elif policy_version == D1_POLICY_P10:
        selected, ineligible_reason = _p10_selection(query)
    elif policy_version == D1_POLICY_C:
        selected, ineligible_reason = _conservative_selection(query)
    else:
        selected, ineligible_reason = _semi_hard_selection(query)
    return {
        **{key: copy.deepcopy(value) for key, value in query.items() if key != "candidates"},
        "eligible": ineligible_reason is None,
        "ineligible_reason": ineligible_reason,
        "guarded_candidates": guarded,
        "selected_negatives": selected,
    }


def select_from_scored_manifest(
    scored_manifest: Mapping[str, Any],
    *,
    policy_version: str = D1_POLICY_P10,
) -> dict[str, Any]:
    """Pure selector: no retriever/model access and no input mutation."""

    validate_scored_manifest(scored_manifest)
    if int(scored_manifest["candidate_k"]) != 40:
        raise ValueError("Historical P10/C selectors khóa candidate_k=40")
    if policy_version not in D1_POLICIES:
        raise ValueError(f"Policy không hỗ trợ: {policy_version}")
    selected_queries: list[dict[str, Any]] = []
    for source_query in scored_manifest["queries"]:
        selected_queries.append(
            select_one_query(source_query, policy_version=policy_version)
        )
    result = {
        "schema_version": D1_SCHEMA_VERSION,
        "manifest_type": "selection",
        "policy_version": policy_version,
        "seed": D1_SEED,
        "provenance": copy.deepcopy(scored_manifest["provenance"]),
        "source_scored_manifest_sha256": sha256_bytes(
            canonical_json_bytes(scored_manifest)
        ),
        "queries": selected_queries,
    }
    validate_selection_manifest(result)
    return result


def validate_selection_row(query: Mapping[str, Any]) -> None:
    """Per-query checks của :func:`validate_selection_manifest` — dùng khi streaming."""

    selected = query.get("selected_negatives", [])
    if not query.get("eligible"):
        if selected:
            raise ValueError(f"{query.get('query_id')}: ineligible nhưng có selection")
        return
    if len(selected) != 5:
        raise ValueError(f"{query.get('query_id')}: D1 cần đúng 5 negatives")
    document_ids = [str(row["candidate_document_id"]) for row in selected]
    if len(set(document_ids)) != 5:
        raise ValueError(f"{query.get('query_id')}: selected docs không unique")
    gold_ids = {str(value) for value in query["all_gold_document_ids"]}
    if gold_ids & set(document_ids):
        raise ValueError(f"{query.get('query_id')}: selected known positive")
    for expected_index, row in enumerate(selected, start=1):
        if int(row["selection_index"]) != expected_index:
            raise ValueError(f"{query.get('query_id')}: selection order sai")
        if row.get("guard_status") != "safe":
            raise ValueError(f"{query.get('query_id')}: selected guard violation")
        if row["training_chunk_id"] != row["maxp_argmax_chunk_id"]:
            raise ValueError(f"{query.get('query_id')}: passage không phải MaxP argmax")


def validate_selection_manifest(manifest: Mapping[str, Any]) -> None:
    if manifest.get("schema_version") != D1_SCHEMA_VERSION:
        raise ValueError("Sai selection schema_version")
    if manifest.get("manifest_type") != "selection":
        raise ValueError("Không phải selection manifest")
    if manifest.get("policy_version") not in D1_POLICIES:
        raise ValueError("Selection policy/version không hợp lệ")
    if int(manifest.get("seed", -1)) != D1_SEED:
        raise ValueError("Selection manifest sai seed")
    validate_provenance(manifest.get("provenance", {}))
    _validate_hash(manifest.get("source_scored_manifest_sha256"), "candidate_cache_sha256")
    for query in manifest.get("queries", []):
        validate_selection_row(query)


def selection_query_to_pair_rows(
    query: Mapping[str, Any],
    *,
    pair_contract: str = D1_PAIR_CONTRACT,
    pair_policy_version: str,
    seed: int = D1_SEED,
    selection_hash: str,
    provenance: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Materialize 6 pair rows cho một eligible selection query row.

    Body dùng chung cho :func:`materialize_pair_rows` và pipeline streaming —
    cùng keys, cùng thứ tự rows.
    """

    positive = query.get("selected_positive")
    if not positive:
        raise ValueError(f"{query.get('query_id')}: thiếu selected positive")
    common = {
        "question_id": query["query_id"],
        "query": query["query"],
        "pair_contract": pair_contract,
        "pair_policy_version": pair_policy_version,
        "seed": seed,
        "selection_manifest_sha256": selection_hash,
        "provenance": copy.deepcopy(provenance),
    }
    rows = [
        {
            **common,
            "document_id": positive["document_id"],
            "chunk_id": positive["chunk_id"],
            "passage": positive["passage"],
            "passage_sha256": positive["passage_sha256"],
            "label": 1,
            "retrieval_score": float(positive["sigmoid_score"]),
            "selection_index": 0,
            "selection_bucket": "positive_production_sparse_best",
        }
    ]
    for negative in query["selected_negatives"]:
        rows.append(
            {
                **common,
                "document_id": negative["candidate_document_id"],
                "chunk_id": negative["training_chunk_id"],
                "passage": negative["training_passage"],
                "passage_sha256": negative["training_passage_sha256"],
                "maxp_argmax_chunk_id": negative["maxp_argmax_chunk_id"],
                "label": 0,
                "retrieval_score": float(negative["serving_score"]),
                "maxp_raw_logit": float(negative["maxp_raw_logit"]),
                "selection_index": int(negative["selection_index"]),
                "selection_bucket": negative["selection_bucket"],
            }
        )
    return rows


def materialize_pair_rows(selection_manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    validate_selection_manifest(selection_manifest)
    selection_hash = sha256_bytes(canonical_json_bytes(selection_manifest))
    rows: list[dict[str, Any]] = []
    for query in selection_manifest["queries"]:
        if not query.get("eligible"):
            continue
        rows.extend(
            selection_query_to_pair_rows(
                query,
                pair_contract=D1_PAIR_CONTRACT,
                pair_policy_version=selection_manifest["policy_version"],
                seed=D1_SEED,
                selection_hash=selection_hash,
                provenance=selection_manifest["provenance"],
            )
        )
    validate_d1_pair_rows(rows)
    return rows


def pair_jsonl_bytes(selection_manifest: Mapping[str, Any]) -> bytes:
    rows = materialize_pair_rows(selection_manifest)
    return b"".join(canonical_json_bytes(row) for row in rows)


def replay_pair_jsonl(selection_manifest: Mapping[str, Any]) -> bytes:
    """Manifest-only replay; intentionally identical to materialization."""

    return pair_jsonl_bytes(selection_manifest)


def validate_d1_pair_row(row: Mapping[str, Any]) -> None:
    """Per-row checks của :func:`validate_d1_pair_rows` — dùng được khi streaming."""

    if row.get("pair_contract") != D1_PAIR_CONTRACT:
        raise ValueError("Pair thiếu/sai D1 contract")
    if row.get("pair_policy_version") not in D1_POLICIES:
        raise ValueError("Pair thiếu/sai policy version")
    if int(row.get("seed", -1)) != D1_SEED:
        raise ValueError("Pair sai seed")
    _validate_hash(row.get("selection_manifest_sha256"), "candidate_cache_sha256")
    validate_provenance(row.get("provenance", {}))
    passage = str(row.get("passage", ""))
    if sha256_bytes(passage.encode("utf-8")) != row.get("passage_sha256"):
        raise ValueError("Pair passage hash mismatch")


def validate_d1_pair_group(question_id: str, group: list[dict[str, Any]]) -> None:
    """Per-group checks của :func:`validate_d1_pair_rows` — dùng được khi streaming."""

    positives = [row for row in group if int(row["label"]) == 1]
    negatives = [row for row in group if int(row["label"]) == 0]
    if len(positives) != 1 or len(negatives) != 5 or len(group) != 6:
        raise ValueError(f"{question_id}: D1 group phải đúng 1:5")
    if [int(row["selection_index"]) for row in group] != list(range(6)):
        raise ValueError(f"{question_id}: D1 row order phải là 0..5")
    negative_ids = [str(row["document_id"]) for row in negatives]
    if len(set(negative_ids)) != 5:
        raise ValueError(f"{question_id}: negative document IDs trùng")
    if positives[0]["document_id"] in set(negative_ids):
        raise ValueError(f"{question_id}: positive document bị dùng làm negative")
    for row in negatives:
        if row.get("chunk_id") != row.get("maxp_argmax_chunk_id"):
            raise ValueError(f"{question_id}: negative passage không phải MaxP argmax")


def validate_d1_pair_rows(rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("D1 pairs rỗng")
    by_question: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        validate_d1_pair_row(row)
        by_question.setdefault(str(row["question_id"]), []).append(row)
    for question_id, group in by_question.items():
        validate_d1_pair_group(question_id, group)


def build_hash_manifest(files: Mapping[str, bytes]) -> dict[str, dict[str, Any]]:
    return {
        name: {"sha256": sha256_bytes(content), "bytes": len(content)}
        for name, content in sorted(files.items())
    }


def write_artifact_bundle_atomic(
    final_root: str | Path,
    files: Mapping[str, bytes],
) -> dict[str, dict[str, Any]]:
    """Write a complete challenger directory, then atomically publish it."""

    destination = Path(final_root)
    normalized = destination.as_posix().lower()
    if "/artifacts/challengers/d1-local-20260917-" not in normalized:
        raise ValueError(f"D1 output phải ở challenger-only root: {destination}")
    if destination.exists():
        raise FileExistsError(f"D1 run root đã tồn tại: {destination}")
    staging = destination.with_name(destination.name + ".tmp")
    if staging.exists():
        raise FileExistsError(f"D1 staging root đã tồn tại: {staging}")
    staging.mkdir(parents=True)
    for relative, content in files.items():
        target = staging / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    hashes = build_hash_manifest(files)
    hash_bytes = canonical_json_bytes(hashes)
    (staging / "hashes.json").write_bytes(hash_bytes)
    for relative, expected in hashes.items():
        actual = sha256_file(staging / relative)
        if actual != expected["sha256"]:
            raise ValueError(f"Hash verify fail trước publish: {relative}")
    os.replace(staging, destination)
    return {**hashes, "hashes.json": {"sha256": sha256_bytes(hash_bytes), "bytes": len(hash_bytes)}}
