"""Streaming D1-C mining over frozen V5 retrieval candidates (bounded RAM).

Thay thế retrieval rebuild trong ``mine_d1c.py`` bằng translation từ frozen
``train_candidates/candidates.jsonl`` (đã xác minh: 6500 query, 40 docs/query,
doc_rank 1..40, chunk_rank_in_doc liên tục 1..k) + pipeline streaming:

    frozen line -> translate -> score -> select -> pairs (O(1) RAM/query)

Không materialize ``rows``/``scored``/``selection`` toàn cục. Mọi per-query
body (score/select/materialize/validate) tái dùng từ
:mod:`legal.training.d1_self_mining` nên bytes output tương đương path cũ
(trừ provenance/hash tươi của run mới).
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from legal.training.d1_self_mining import (
    D1_POLICY_P10,
    D1_SCHEMA_VERSION,
    D1_SEED,
    sha256_bytes,
    split_bucket,
)
from legal.utils.logging import log_progress, memory_extra

logger = logging.getLogger("legal.training.d1_frozen_stream")

FROZEN_CANDIDATE_K = 40
FROZEN_CHUNK_K = 5

# Tên artifact chuẩn của mine-d1c-stream (dùng chung cho checker + parent).
CANDIDATE_MANIFEST_NAME = "candidate_manifest.json"
CANDIDATE_SIDECAR_NAME = "candidate_queries.jsonl.gz"
SCORED_MANIFEST_NAME = "scored_manifest.json"
SCORED_SIDECAR_NAME = "scored_queries.jsonl.gz"
SELECTION_MANIFEST_NAME = "selection_manifest.json"
SELECTION_SIDECAR_NAME = "selection_queries.jsonl.gz"
SCORED_PARTS_DIRNAME = "scored_parts"
RUN_MANIFEST_NAME = "run_manifest.json"


def _canonical_dumps(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def iter_frozen_records(path: str | Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield (line_no, record) từng dòng frozen JSONL — O(1) RAM."""

    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise TypeError(f"Frozen line {line_no} không phải object JSON")
            yield line_no, record


def translate_frozen_query(
    frozen: Mapping[str, Any],
    *,
    documents_by_id: Mapping[str, Any],
    gold_ids: list[str],
    provenance: Mapping[str, Any],
    candidate_k: int = FROZEN_CANDIDATE_K,
    chunk_k: int = FROZEN_CHUNK_K,
    seed: int = D1_SEED,
) -> dict[str, Any]:
    """Translate một frozen record về đúng D1 candidate-query row.

    Giữ nguyên: thứ tự query/doc/passage (doc_rank, chunk_rank_in_doc),
    chunk sets (top-k dense đã chọn sẵn trong frozen), scores
    (``sparse_score`` trong frozen chính là dense chunk score vì
    ``chunk_selection=dense``), gold exclusion inputs. Ba field rank
    toàn-corpus (sparse/dense/rrf) không khôi phục được nên đặt None —
    không code nào đọc chúng ở policy SEMI-HARD (xác minh bằng grep).
    Thứ tự keys trong dict mirror đúng ``make_serving_candidate_provider``.
    """

    qid = str(frozen.get("question_id", ""))
    if not qid:
        raise ValueError("Frozen record thiếu question_id")
    query_text = str(frozen.get("query", ""))
    docs = frozen.get("docs") or []
    if len(docs) != candidate_k:
        raise ValueError(f"{qid}: frozen window phải có đúng {candidate_k} docs")
    doc_ids = [str(row.get("document_id", "")) for row in docs]
    if len(set(doc_ids)) != candidate_k:
        raise ValueError(f"{qid}: frozen docs không unique")
    if [int(row.get("doc_rank", -1)) for row in docs] != list(range(1, candidate_k + 1)):
        raise ValueError(f"{qid}: frozen doc_rank không liên tục 1..{candidate_k}")

    flat = frozen.get("candidates") or []
    by_doc: dict[str, list[dict[str, Any]]] = {}
    for row in flat:
        by_doc.setdefault(str(row.get("document_id", "")), []).append(row)
    for doc_id, rows in by_doc.items():
        rows.sort(key=lambda row: int(row.get("chunk_rank_in_doc", 0)))
        expected = list(range(1, len(rows) + 1))
        if [int(row.get("chunk_rank_in_doc", -1)) for row in rows] != expected:
            raise ValueError(f"{qid}/{doc_id}: chunk_rank_in_doc không liên tục")

    gold_set = {str(value) for value in gold_ids}
    gold_hashes = set()
    for document_id in gold_set:
        document = documents_by_id.get(document_id)
        if document is not None:
            gold_hashes.add(_normalization_hash(str(document.searchable_text)))

    candidates: list[dict[str, Any]] = []
    for hybrid_rank, doc in enumerate(docs, start=1):
        document_id = str(doc.get("document_id"))
        document = documents_by_id.get(document_id)
        if document is None:
            raise ValueError(f"{qid}: document {document_id} không có trong corpus")
        rows = by_doc.get(document_id)
        if not rows or not 1 <= len(rows) <= chunk_k:
            raise ValueError(f"{qid}/{document_id}: cần 1..{chunk_k} chunks")
        chunk_indices = [int(row.get("chunk_index", -1)) for row in rows]
        if len(set(chunk_indices)) != len(rows):
            raise ValueError(f"{qid}/{document_id}: chunk index trùng")
        metadata = getattr(document, "metadata", {}) or {}
        family, family_provenance = _instrument_family(document_id, metadata)
        document_hash = _normalization_hash(str(document.searchable_text))
        chunks = []
        for row in rows:
            chunk_text = str(row.get("chunk_text", ""))
            chunks.append(
                {
                    "chunk_id": f"{document_id}::chunk::{int(row.get('chunk_index'))}",
                    "chunk_index": int(row.get("chunk_index")),
                    "chunk_text": chunk_text,
                    "chunk_text_sha256": sha256_bytes(chunk_text.encode("utf-8")),
                    "sparse_chunk_rank": int(row.get("chunk_rank_in_doc")),
                    "selection_score": float(row.get("sparse_score", 0.0)),
                    "sparse_score": float(row.get("sparse_score", 0.0)),
                }
            )
        metadata_observed = {
            key: metadata.get(key)
            for key in ("doc_type", "doc_number", "year", "category", "link")
        }
        candidates.append(
            {
                "candidate_document_id": document_id,
                "hybrid_rank": hybrid_rank,
                "sparse_rank": None,
                "dense_rank": None,
                "rrf_rank": None,
                "rrf_score": float(doc.get("combined", 0.0)),
                "retrieval_score": float(doc.get("combined", 0.0)),
                "document_text_sha256": document_hash,
                "exact_duplicate_of_gold": bool(
                    document_id not in gold_set and document_hash in gold_hashes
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
    return {
        "query_id": qid,
        "query": query_text,
        "query_text_sha256": sha256_bytes(query_text.encode("utf-8")),
        "split_bucket": split_bucket(qid, seed),
        "all_gold_document_ids": [str(value) for value in gold_ids],
        "dev_overlap": False,
        "candidates": candidates,
    }


def _normalization_hash(text: str) -> str:
    from legal.utils.text import normalize_text

    return sha256_bytes(normalize_text(text).encode("utf-8"))


def _instrument_family(document_id: str, metadata: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """Bản sao logic ``normalized_instrument_family`` nhưng không cần Document."""

    import re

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
        return f"unknown:{document_id}", observed
    return f"{doc_type}|{number_stem}|{issuer}", observed


class ManifestCanonicalHasher:
    """Incremental SHA-256 tương đương ``sha256(canonical_json_bytes(...))``.

    Hai chế độ:
    - ``header=None``: hash của bare array (``[item,...]\\n``) — dùng cho
      ``candidate_cache_sha256`` vốn hash trực tiếp list rows.
    - ``header=dict``: hash của manifest object ``{**header, array_key: [...]}``
      với canonical framing (sort keys, separators compact).
    """

    def __init__(
        self, header: Mapping[str, Any] | None, array_key: str = "queries"
    ) -> None:
        def enc(value: Any) -> str:
            return json.dumps(
                value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            )

        if header is None:
            self._bare = True
            self._after: list[str] = []
            prefix = "["
        else:
            if array_key in header:
                raise ValueError("array_key không được nằm trong header")
            self._bare = False
            keys = sorted(header)
            before = [key for key in keys if key < array_key]
            self._after = [f"{enc(key)}:{enc(header[key])}" for key in keys if key > array_key]
            prefix = "{" + ",".join(f"{enc(key)}:{enc(header[key])}" for key in before)
            if before:
                prefix += ","
            prefix += f"{enc(array_key)}:["
        self._digest = hashlib.sha256()
        self._digest.update(prefix.encode("utf-8"))
        self._first = True

    def update_item(self, item_canonical: bytes) -> None:
        # Canonical item bytes kết thúc bằng "\n" (quy ước canonical_json_bytes);
        # framing của array không chứa newline nên strip ở đây để digest khớp.
        if item_canonical.endswith(b"\n"):
            item_canonical = item_canonical[:-1]
        if not self._first:
            self._digest.update(b",")
        self._first = False
        self._digest.update(item_canonical)

    def hexdigest(self) -> str:
        digest = self._digest.copy()
        digest.update(b"]")
        if not self._bare:
            if self._after:
                digest.update(("," + ",".join(self._after)).encode("utf-8"))
            digest.update(b"}")
        digest.update(b"\n")
        return digest.hexdigest()


class IncrementalJsonManifestWriter:
    """Ghi single-JSON manifest theo từng item, byte-identical với ``json.dump(indent=2)``.

    Header keys giữ đúng insertion order như dict truyền vào (phải mirror
    đúng thứ tự build của path cũ). Items append từng cái, O(1) RAM.
    """

    def __init__(self, path: str | Path, header: Mapping[str, Any], array_key: str) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._array_key = array_key
        self._handle = self._path.open("w", encoding="utf-8")
        self._handle.write("{\n")
        items = list(header.items())
        for index, (key, value) in enumerate(items):
            text = json.dumps(value, ensure_ascii=False, indent=2)
            lines = text.split("\n")
            self._handle.write(f"  {json.dumps(key)}: {lines[0]}")
            for line in lines[1:]:
                self._handle.write(f"\n  {line}")
            self._handle.write(",\n")
        self._handle.write(f"  {json.dumps(array_key)}: [")
        self._first = True
        self._count = 0

    def write_item(self, item: Mapping[str, Any]) -> None:
        text = json.dumps(item, ensure_ascii=False, indent=2)
        if self._first:
            self._handle.write("\n")
            self._first = False
        else:
            self._handle.write(",\n")
        lines = text.split("\n")
        self._handle.write("    " + lines[0])
        for line in lines[1:]:
            self._handle.write("\n    " + line)
        self._count += 1

    def close(self) -> int:
        if self._first:
            self._handle.write("]")
        else:
            self._handle.write("\n  ]")
        self._handle.write("\n}\n")
        self._handle.close()
        return self._count


def write_canonical_line(handle: Any, value: Mapping[str, Any]) -> bytes:
    """Append một canonical JSON line cho sidecar, trả về bytes đã ghi."""

    data = _canonical_dumps(value)
    handle.write(data)
    return data


def canonical_query_bytes(row: Mapping[str, Any]) -> bytes:
    """Canonical bytes của một query row — dùng cho sidecar và incremental hash."""

    return _canonical_dumps(row)


def validate_translated_row(
    row: Mapping[str, Any],
    *,
    candidate_k: int = FROZEN_CANDIDATE_K,
    chunk_k: int = FROZEN_CHUNK_K,
) -> None:
    """Per-row checks mirror ``_validate_candidate_manifest`` (streaming)."""

    if row.get("dev_overlap") is not False:
        raise ValueError(f"{row.get('query_id')}: dev overlap")
    candidates = row.get("candidates", [])
    if len(candidates) != candidate_k:
        raise ValueError(f"{row.get('query_id')}: không đủ {candidate_k} candidates")
    if len({item.get("candidate_document_id") for item in candidates}) != candidate_k:
        raise ValueError(f"{row.get('query_id')}: candidate docs không unique")
    for item in candidates:
        if not 1 <= len(item.get("chunks", [])) <= chunk_k:
            raise ValueError(f"{row.get('query_id')}: candidate cần 1..{chunk_k} chunks")


def run_translate_phase(
    frozen_path: str | Path,
    *,
    documents_by_id: Mapping[str, Any],
    gold_map: Mapping[str, list[str]],
    dev_ids: set[str],
    provenance: Mapping[str, Any],
    seed: int,
    candidate_k: int,
    chunk_k: int,
    manifest_path: str | Path,
    sidecar_path: str | Path,
    log: logging.Logger | None = None,
    frozen_sha256: str | None = None,
) -> dict[str, Any]:
    """Pass 1: translate frozen (2 lượt đọc) + write candidate manifest + sidecar.

    Lượt 1 hash rows CHƯA gắn hashes (đúng scheme ``candidate_cache_sha256``);
    lượt 2 gắn complete provenance rồi ghi manifest (single-JSON,
    byte-identical) + sidecar canonical. O(1) RAM/query.

    ``frozen_sha256`` (nếu có) được lưu vào manifest ``extra`` để resume kiểm
    chứng experiment identity mà không cần re-translate.
    """

    from legal.utils.logging import log_progress, memory_extra

    log = log or logger
    frozen_path = Path(frozen_path)

    def translate(qid_frozen: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
        qid = str(qid_frozen.get("question_id", ""))
        row = translate_frozen_query(
            qid_frozen, documents_by_id=documents_by_id,
            gold_ids=list(gold_map.get(qid, [])), provenance={},
            candidate_k=candidate_k, chunk_k=chunk_k,
        )
        validate_translated_row(row, candidate_k=candidate_k, chunk_k=chunk_k)
        return qid, row

    started = time.perf_counter()
    payload_hasher = ManifestCanonicalHasher(None)
    translated = 0
    skipped_dev = 0
    total_passages = 0
    for _line_no, frozen in iter_frozen_records(frozen_path):
        qid = str(frozen.get("question_id", ""))
        if qid in dev_ids:
            skipped_dev += 1
            continue
        _qid, row = translate(frozen)
        payload_hasher.update_item(canonical_query_bytes(row))
        translated += 1
        total_passages += sum(len(c["chunks"]) for c in row["candidates"])
        if translated == 1 or translated % 500 == 0:
            log_progress(log, "D1 translate", translated, 0, started,
                         extra=f"query_id={qid}, {memory_extra()}")
    if not translated:
        raise ValueError("Frozen candidates rỗng sau dev exclusion")
    payload_hash = payload_hasher.hexdigest()
    complete_provenance = copy.deepcopy(provenance)
    complete_provenance["candidate_cache_sha256"] = payload_hash

    started = time.perf_counter()
    header = candidate_manifest_header(
        seed=seed, candidate_k=candidate_k, chunk_k=chunk_k,
        provenance=complete_provenance, query_count=translated,
        excluded_dev_query_count=skipped_dev,
    )
    from legal.training.d1_sidecar import (
        SidecarWriter,
        validate_light_manifest,
        write_light_manifest,
    )

    sidecar_path = Path(sidecar_path)
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    writer = SidecarWriter(sidecar_path)
    manifest_hasher = ManifestCanonicalHasher(header, "queries")
    written = 0
    for _line_no, frozen in iter_frozen_records(frozen_path):
        qid = str(frozen.get("question_id", ""))
        if qid in dev_ids:
            continue
        _qid, row = translate(frozen)
        for candidate in row["candidates"]:
            candidate["hashes"] = copy.deepcopy(complete_provenance)
        writer.write_row(row)
        manifest_hasher.update_item(canonical_query_bytes(row))
        written += 1
        if written == 1 or written % 500 == 0 or written == translated:
            log_progress(log, "D1 write-candidates", written, translated, started,
                         extra=f"query_id={qid}, {memory_extra()}")
    sidecar_meta = {"path": Path(sidecar_path).name, **writer.close()}
    extra = {"frozen_candidates_sha256": frozen_sha256} if frozen_sha256 else None
    light = write_light_manifest(
        manifest_path, phase="translate", manifest_type="candidate",
        seed=seed, header=header, array_key="queries",
        counts={"records": written, "skipped_dev": skipped_dev,
                "total_passages": total_passages},
        digests={"content_sha256": manifest_hasher.hexdigest()},
        sidecars=[sidecar_meta], provenance=complete_provenance,
        extra=extra,
    )
    validate_light_manifest(
        manifest_path,
        lambda row: validate_translated_row(
            row, candidate_k=candidate_k, chunk_k=chunk_k),
        expected_records=written,
    )
    if written != translated:
        raise AssertionError(f"Translate ghi {written} != hash {translated}")
    return {
        "query_count": translated,
        "excluded_dev_query_count": skipped_dev,
        "total_passages": total_passages,
        "payload_hash": payload_hash,
        "manifest_hash": light["digests"]["content_sha256"],
        "provenance": complete_provenance,
    }


def candidate_manifest_header(
    *,
    seed: int,
    candidate_k: int,
    chunk_k: int,
    provenance: Mapping[str, Any],
    query_count: int,
    excluded_dev_query_count: int,
) -> dict[str, Any]:
    """Header đúng thứ tự keys của ``build_candidate_manifest``."""

    return {
        "schema_version": D1_SCHEMA_VERSION,
        "manifest_type": "candidate",
        "seed": seed,
        "candidate_k": candidate_k,
        "chunk_k": chunk_k,
        "provenance": copy.deepcopy(provenance),
        "query_count": query_count,
        "excluded_dev_query_count": excluded_dev_query_count,
    }


def scored_manifest_header(
    *,
    seed: int,
    candidate_k: int,
    retrieval_blend: float,
    reranker_fusion: str,
    rrf_k: float,
    provenance: Mapping[str, Any],
    source_candidate_manifest_sha256: str,
) -> dict[str, Any]:
    """Header đúng thứ tự keys của ``score_candidate_manifest``."""

    return {
        "schema_version": D1_SCHEMA_VERSION,
        "manifest_type": "scored",
        "policy_version": D1_POLICY_P10,
        "seed": seed,
        "candidate_k": candidate_k,
        "chunk_k": 5,
        "retrieval_blend": retrieval_blend,
        "reranker_fusion": reranker_fusion,
        "rrf_k": rrf_k if reranker_fusion == "rrf" else None,
        "provenance": copy.deepcopy(provenance),
        "source_candidate_manifest_sha256": source_candidate_manifest_sha256,
    }


def selection_manifest_header(
    *,
    seed: int,
    policy_version: str,
    provenance: Mapping[str, Any],
    source_scored_manifest_sha256: str,
) -> dict[str, Any]:
    """Header đúng thứ tự keys của ``select_from_scored_manifest``."""

    return {
        "schema_version": D1_SCHEMA_VERSION,
        "manifest_type": "selection",
        "policy_version": policy_version,
        "seed": seed,
        "provenance": copy.deepcopy(provenance),
        "source_scored_manifest_sha256": source_scored_manifest_sha256,
    }


def run_score_phase(
    candidate_sidecar: str | Path,
    *,
    scorer: Any,
    retrieval_blend: float,
    reranker_fusion: str,
    rrf_k: float,
    seed: int,
    candidate_k: int,
    provenance: Mapping[str, Any],
    source_candidate_manifest_sha256: str,
    expected_queries: int,
    total_passages: int,
    manifest_path: str | Path,
    sidecar_path: str | Path,
    resume: bool = False,
    log: logging.Logger | None = None,
    disk_guard: Any | None = None,
) -> dict[str, Any]:
    """Pass score: stream candidate sidecar -> score -> scored manifest + sidecar.

    Model load một lần ngoài hàm; mỗi query chấm xong ghi ngay. ``resume=True``
    replay scored sidecar đã có (sau truncate dòng dở) rồi chỉ chấm queries
    còn thiếu. O(1) RAM/query ngoài set qids. ``disk_guard`` (optional) được
    kiểm tra mỗi heartbeat cùng nhịp log (chia sẻ reserve toàn job với shards).
    """

    from legal.training.d1_self_mining import score_one_query, validate_scored_row
    from legal.training.d1_sidecar import (
        SidecarWriter,
        iter_records,
        repair_gz_part,
        validate_light_manifest,
        write_light_manifest,
    )

    def _validate_row(row: dict[str, Any]) -> None:
        validate_scored_row(row, candidate_k=candidate_k)

    log = log or logger
    header = scored_manifest_header(
        seed=seed, candidate_k=candidate_k, retrieval_blend=retrieval_blend,
        reranker_fusion=reranker_fusion, rrf_k=rrf_k, provenance=provenance,
        source_candidate_manifest_sha256=source_candidate_manifest_sha256,
    )
    hasher = ManifestCanonicalHasher(header, "queries")
    sidecar_path = Path(sidecar_path)
    done_qids: set[str] = set()
    scored_count = 0
    scored_passages = 0
    if resume and sidecar_path.is_file():
        if str(sidecar_path).endswith(".gz"):
            repair_gz_part(sidecar_path)
        else:
            truncate_to_last_complete_line(sidecar_path)
        done_qids = load_sidecar_qids(sidecar_path)
        for _index, row in iter_records(sidecar_path):
            _validate_row(row)
            hasher.update_item(canonical_query_bytes(row))
            scored_count += 1
            scored_passages += sum(len(c["chunks"]) for c in row["candidates"])
        if scored_count != len(done_qids):
            raise ValueError("Scored sidecar không nhất quán — xóa và chạy lại không --resume")
        log.info("Resume scoring: %d queries đã xong", scored_count)
    elif sidecar_path.exists():
        sidecar_path.unlink()
    started = time.perf_counter()
    writer = SidecarWriter(sidecar_path, mode="ab" if done_qids else "wb")
    for _index, query_row in iter_records(candidate_sidecar):
        qid = str(query_row.get("query_id", ""))
        if qid in done_qids:
            continue
        scored_row, passage_count = score_one_query(
            query_row, scorer, retrieval_blend=retrieval_blend,
            reranker_fusion=reranker_fusion, rrf_k=rrf_k,
            candidate_k=candidate_k,
        )
        validate_scored_row(scored_row, candidate_k=candidate_k)
        writer.write_row(scored_row)
        hasher.update_item(canonical_query_bytes(scored_row))
        scored_count += 1
        scored_passages += passage_count
        if scored_count == 1 or scored_count % 10 == 0 or scored_count == expected_queries:
            if disk_guard is not None:
                disk_guard.require(256 << 20, "scoring đơn tiến trình")
            log_progress(log, "D1-C full incumbent MaxP scoring",
                         scored_count, expected_queries, started,
                         extra=(f"query_id={qid}, "
                                f"passages={scored_passages}/{total_passages}, "
                                f"{memory_extra()}"))
    sidecar_meta = writer.close()
    light = write_light_manifest(
        manifest_path, phase="score", manifest_type="scored", seed=seed,
        header=header, array_key="queries",
        counts={"records": scored_count, "passages": scored_passages},
        digests={"content_sha256": hasher.hexdigest()},
        sidecars=[{**sidecar_meta, "path": Path(sidecar_path).name}],
        provenance=provenance,
    )
    validate_light_manifest(manifest_path, _validate_row, expected_records=scored_count)
    if scored_count != expected_queries:
        raise AssertionError(f"Scored {scored_count} != expected {expected_queries}")
    return {
        "scored_queries": scored_count,
        "scored_passages": scored_passages,
        "manifest_hash": light["digests"]["content_sha256"],
    }


def run_select_phase(
    scored_sidecar: str | Path,
    *,
    policy_version: str,
    seed: int,
    provenance: Mapping[str, Any],
    source_scored_manifest_sha256: str,
    expected_queries: int,
    manifest_path: str | Path,
    sidecar_path: str | Path,
    log: logging.Logger | None = None,
    disk_guard: Any | None = None,
) -> dict[str, Any]:
    """Pass select: stream scored sidecar -> selection manifest + sidecar + hash."""

    from legal.training.d1_self_mining import select_one_query, validate_selection_row
    from legal.training.d1_sidecar import (
        SidecarWriter,
        iter_records,
        validate_light_manifest,
        write_light_manifest,
    )

    def _validate_row(row: dict[str, Any]) -> None:
        validate_selection_row(row)

    log = log or logger
    header = selection_manifest_header(
        seed=seed, policy_version=policy_version, provenance=provenance,
        source_scored_manifest_sha256=source_scored_manifest_sha256,
    )
    hasher = ManifestCanonicalHasher(header, "queries")
    sidecar_path = Path(sidecar_path)
    selected_count = 0
    eligible_count = 0
    started = time.perf_counter()
    writer = SidecarWriter(sidecar_path)
    for _index, scored_row in iter_records(scored_sidecar):
        sel_row = select_one_query(scored_row, policy_version=policy_version)
        validate_selection_row(sel_row)
        writer.write_row(sel_row)
        hasher.update_item(canonical_query_bytes(sel_row))
        selected_count += 1
        eligible_count += int(bool(sel_row.get("eligible")))
        if selected_count == 1 or selected_count % 500 == 0 or selected_count == expected_queries:
            if disk_guard is not None:
                disk_guard.require(256 << 20, "selection")
            log_progress(log, "D1-C selection", selected_count, expected_queries,
                         started,
                         extra=f"query_id={sel_row.get('query_id')}, {memory_extra()}")
    sidecar_meta = writer.close()
    light = write_light_manifest(
        manifest_path, phase="select", manifest_type="selection", seed=seed,
        header=header, array_key="queries",
        counts={"records": selected_count, "eligible": eligible_count},
        digests={"content_sha256": hasher.hexdigest()},
        sidecars=[{**sidecar_meta, "path": Path(sidecar_path).name}],
        provenance=provenance,
    )
    validate_light_manifest(manifest_path, _validate_row, expected_records=selected_count)
    if selected_count != expected_queries:
        raise AssertionError(f"Selected {selected_count} != expected {expected_queries}")
    if not eligible_count:
        raise ValueError("D1-C không có query eligible")
    return {
        "selected_queries": selected_count,
        "eligible_queries": eligible_count,
        "manifest_hash": light["digests"]["content_sha256"],
    }


def run_pairs_phase(
    selection_sidecar: str | Path,
    *,
    out_path: str | Path,
    pair_policy_version: str,
    seed: int,
    selection_hash: str,
    provenance: Mapping[str, Any],
    log: logging.Logger | None = None,
    disk_guard: Any | None = None,
) -> dict[str, Any]:
    """Pass pairs: stream selection sidecar -> selected_pairs.jsonl + validate."""

    from legal.training.d1_self_mining import (
        selection_query_to_pair_rows,
        validate_d1_pair_group,
        validate_d1_pair_row,
    )
    from legal.training.d1_sidecar import iter_records

    log = log or logger
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pair_count = 0
    with out_path.open("wb") as handle:
        for _index, sel_row in iter_records(selection_sidecar):
            if not sel_row.get("eligible"):
                continue
            group = selection_query_to_pair_rows(
                sel_row, pair_policy_version=pair_policy_version, seed=seed,
                selection_hash=selection_hash, provenance=provenance,
            )
            for row in group:
                validate_d1_pair_row(row)
            validate_d1_pair_group(str(sel_row.get("query_id", "")), group)
            for row in group:
                handle.write(canonical_query_bytes(row))
                pair_count += 1
            if pair_count and pair_count % 2000 == 0 and disk_guard is not None:
                disk_guard.require(128 << 20, "pairs")
    if not pair_count:
        raise ValueError("D1 pairs rỗng")
    log.info("Pairs: %d", pair_count)
    return {"pairs": pair_count}


def check_phase_states(
    manifest_dir: str | Path,
    *,
    pairs_path: str | Path,
    frozen_sha256: str,
    adapter_sha256: str,
    seed: int,
    policy: str,
    candidate_k: int = FROZEN_CANDIDATE_K,
) -> dict[str, Any]:
    """Xác định trạng thái từng phase để resume an toàn (không inference lại).

    Mỗi phase chỉ COMPLETE khi artifact validate streaming đầy đủ + khớp
    experiment identity (frozen/adapter/seed/policy) + khớp hash chain với
    phase trước. Mọi nghi ngờ → INCOMPLETE (làm lại, fail closed về hướng redo).
    Artifact của experiment khác trong cùng thư mục → raise (không trộn).

    Trạng thái scoring có 3 mức: ``complete`` (merged sidecar + manifest hợp
    lệ → bỏ qua scoring lẫn merge), ``parts_only`` (parts tồn tại nhưng merged
    chưa hợp lệ → chỉ merge, không inference), ``incomplete``.

    Không bao giờ tin vào sự tồn tại file đơn lẻ hay completion flag.
    """

    from legal.training.d1_self_mining import (
        validate_scored_row,
        validate_selection_row,
    )
    from legal.training.d1_sidecar import validate_light_manifest

    manifest_dir = Path(manifest_dir)
    states: dict[str, Any] = {
        "translate": "incomplete",
        "scoring": "incomplete",
        "selection": "incomplete",
        "pairs": "incomplete",
        "detail": {},
    }

    def _load_manifest(name: str) -> dict[str, Any] | None:
        target = manifest_dir / name
        if not target.is_file():
            return None
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def _identity_mismatch(reason: str) -> ValueError:
        return ValueError(
            f"Artifact trong {manifest_dir} thuộc experiment khác ({reason}) — "
            "dùng thư mục manifest mới thay vì --resume")

    # ---- Translate ----
    candidate_raw = _load_manifest(CANDIDATE_MANIFEST_NAME)
    candidate_hash = ""
    translated = 0
    total_passages = 0
    candidate_provenance: dict[str, Any] = {}
    if candidate_raw is not None:
        reason = ""
        if candidate_raw.get("schema_version") != "d1-sidecar-v1":
            reason = "schema lạ"
        elif candidate_raw.get("seed") != seed:
            reason = f"seed {candidate_raw.get('seed')} != {seed}"
        elif (candidate_raw.get("frozen_candidates_sha256") or "") not in ("", frozen_sha256):
            stored = candidate_raw.get("frozen_candidates_sha256")
            if stored is not None:
                raise _identity_mismatch(f"frozen {stored} != {frozen_sha256}")
            reason = "thiếu frozen identity (manifest cũ)"
        header_prov = ((candidate_raw.get("header") or {}).get("provenance")) or {}
        if not reason and header_prov.get("clean_incumbent_adapter_sha256") not in (
                None, adapter_sha256):
            raise _identity_mismatch("adapter khác")
        if not reason:
            try:
                checked = validate_light_manifest(
                    manifest_dir / CANDIDATE_MANIFEST_NAME,
                    lambda row: validate_translated_row(
                        row, candidate_k=candidate_k, chunk_k=FROZEN_CHUNK_K),
                )
                counts = candidate_raw.get("counts", {})
                translated = int(counts.get("records", 0))
                total_passages = int(counts.get("total_passages", 0))
                if translated <= 0 or checked["records"] != translated:
                    reason = "counts rỗng/lệch"
                else:
                    candidate_hash = checked["content_digest"]
                    candidate_provenance = dict(candidate_raw.get("provenance") or {})
                    states["translate"] = "complete"
            except ValueError as exc:
                reason = f"validate lỗi: {exc}"
        states["detail"]["translate"] = reason or "complete"

    # ---- Scoring / merge ----
    scored_raw = _load_manifest(SCORED_MANIFEST_NAME)
    scored_hash = ""
    if states["translate"] == "complete" and scored_raw is not None:
        reason = ""
        if scored_raw.get("seed") != seed:
            reason = "seed lệch"
        elif ((scored_raw.get("header") or {}).get("source_candidate_manifest_sha256")
                != candidate_hash):
            reason = "source chain lệch candidate"
        else:
            try:
                checked = validate_light_manifest(
                    manifest_dir / SCORED_MANIFEST_NAME,
                    lambda row: validate_scored_row(row, candidate_k=candidate_k),
                )
                counts = scored_raw.get("counts", {})
                if checked["records"] != translated or int(counts.get("records", -1)) != translated:
                    reason = f"records {checked['records']} != translated {translated}"
                else:
                    scored_hash = checked["content_digest"]
                    states["scoring"] = "complete"
            except ValueError as exc:
                reason = f"validate lỗi: {exc}"
        states["detail"]["scoring"] = reason or "complete"
    if states["scoring"] != "complete":
        parts = sorted((manifest_dir / SCORED_PARTS_DIRNAME).glob("scored_part_*.jsonl.gz"))
        legacy = manifest_dir / "scored_part0.jsonl"
        if parts or legacy.is_file():
            # Parts tồn tại nhưng merged chưa hợp lệ → chỉ merge, không inference.
            # Tính toàn vẹn chi tiết do merge_scored_parts kiểm chứng.
            states["scoring"] = "parts_only"
            states["detail"]["scoring"] = f"parts_only ({len(parts)} parts)"
        else:
            states["detail"].setdefault("scoring", "chưa có artifact")

    # ---- Selection ----
    selection_raw = _load_manifest(SELECTION_MANIFEST_NAME)
    selection_hash = ""
    eligible_queries = 0
    if states["scoring"] == "complete" and selection_raw is not None:
        reason = ""
        if selection_raw.get("seed") != seed:
            reason = "seed lệch"
        elif ((selection_raw.get("header") or {}).get("policy_version") != policy
                or (selection_raw.get("header") or {}).get(
                    "source_scored_manifest_sha256") != scored_hash):
            reason = "source chain lệch scored/policy"
        else:
            try:
                checked = validate_light_manifest(
                    manifest_dir / SELECTION_MANIFEST_NAME,
                    validate_selection_row,
                )
                if checked["records"] != translated:
                    reason = f"records {checked['records']} != {translated}"
                else:
                    selection_hash = checked["content_digest"]
                    try:
                        eligible_queries = int(
                            (selection_raw.get("counts", {}) or {}).get("eligible", 0))
                    except (TypeError, ValueError):
                        eligible_queries = 0
                    states["selection"] = "complete"
            except ValueError as exc:
                reason = f"validate lỗi: {exc}"
        states["detail"]["selection"] = reason or "complete"

    # ---- Pairs ----
    pairs_count = 0
    if states["selection"] == "complete":
        run_path = manifest_dir / RUN_MANIFEST_NAME
        pairs_file = Path(pairs_path)
        try:
            run_manifest = json.loads(run_path.read_text(encoding="utf-8"))
            checks = {
                "seed": run_manifest.get("seed") == seed,
                "policy": run_manifest.get("policy") == policy,
                "frozen": run_manifest.get("frozen_candidates_sha256") == frozen_sha256,
                "adapter": run_manifest.get("incumbent_adapter_sha256") == adapter_sha256,
                "candidate": run_manifest.get("source_candidate_manifest_sha256") == candidate_hash,
                "scored": run_manifest.get("source_scored_manifest_sha256") == scored_hash,
                "selection": run_manifest.get("selection_manifest_sha256") == selection_hash,
            }
            if all(checks.values()) and pairs_file.is_file():
                streamed = 0
                with pairs_file.open("rb") as handle:
                    for raw in handle:
                        if raw.strip():
                            streamed += 1
                if streamed == int(run_manifest.get("pairs", -1)) and streamed > 0:
                    pairs_count = streamed
                    states["pairs"] = "complete"
                    states["detail"]["pairs"] = "complete"
                else:
                    states["detail"]["pairs"] = (
                        f"pairs file {streamed} != manifest {run_manifest.get('pairs')}")
            else:
                bad = [key for key, ok in checks.items() if not ok]
                states["detail"]["pairs"] = (
                    f"identity lệch ({bad})" if bad else "thiếu pairs file")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            states["detail"]["pairs"] = f"run_manifest lỗi: {exc}"

    states.update({
        "translated": translated,
        "total_passages": total_passages,
        "candidate_hash": candidate_hash,
        "candidate_provenance": candidate_provenance,
        "scored_hash": scored_hash,
        "selection_hash": selection_hash,
        "eligible_queries": eligible_queries,
        "pairs_count": pairs_count,
    })
    return states


def truncate_to_last_complete_line(path: str | Path) -> int:
    """Cắt dòng cuối dở dang của sidecar (crash giữa write), trả số dòng còn lại."""

    target = Path(path)
    with target.open("rb") as handle:
        data = handle.read()
    if not data:
        return 0
    if data.endswith(b"\n"):
        return sum(1 for line in data.decode("utf-8").splitlines() if line.strip())
    text = data.decode("utf-8")
    *complete, last = text.split("\n")
    try:
        json.loads(last)
        complete.append(last)
    except ValueError:
        pass
    kept = [line for line in complete if line.strip()]
    with target.open("w", encoding="utf-8") as handle:
        for line in kept:
            handle.write(line + "\n")
    return len(kept)


def merge_sidecar_parts(parts: list[str | Path], out_path: str | Path) -> int:
    """Gộp part JSONL các shards, interleave round-robin về đúng thứ tự gốc.

    Shard s giữ các dòng có vị trí s::N — merge đọc vòng tròn từng dòng,
    streaming O(1) RAM (pattern đã chứng minh ở retrieve-candidates).
    Part thiếu/rỗng giữa chừng → fail loud thay vì manifest lệch.
    """

    from contextlib import ExitStack

    resolved = [Path(part) for part in parts]
    for part in resolved:
        if not part.is_file():
            raise FileNotFoundError(f"Thiếu part file {part} — shard chưa ghi xong")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged = 0
    with ExitStack() as stack:
        streams = [
            stack.enter_context(part.open("rb")) for part in resolved
        ]
        with out_path.open("wb") as out:
            alive = [True] * len(streams)
            while any(alive):
                progressed = False
                for index, handle in enumerate(streams):
                    if not alive[index]:
                        continue
                    raw = handle.readline()
                    if raw == b"":
                        alive[index] = False
                        continue
                    if raw.strip():
                        out.write(raw if raw.endswith(b"\n") else raw + b"\n")
                        merged += 1
                    progressed = True
                if not progressed:
                    break
    if not merged:
        raise ValueError("Merge shards rỗng — mọi part đều trống?")
    return merged


def iter_expected_qids_from_frozen(
    frozen_path: str | Path, dev_ids: set[str] | frozenset[str]
) -> Iterator[str]:
    """Yield query_id theo đúng thứ tự frozen (bỏ dev) — thứ tự candidate gốc."""

    for _line_no, frozen in iter_frozen_records(frozen_path):
        qid = str(frozen.get("question_id", ""))
        if qid in dev_ids:
            continue
        yield qid


def verify_part_sha(path: str | Path, entry: Mapping[str, Any]) -> bool:
    """So sha file hiện tại với index entry (chống sửa bytes sau commit)."""

    import hashlib as _hashlib

    digest = _hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    try:
        size_ok = Path(path).stat().st_size == int(entry["bytes_gz"])
    except (KeyError, TypeError, ValueError):
        size_ok = False
    return digest.hexdigest() == entry.get("sha256") and size_ok


def merge_scored_parts(
    groups: list[list[str | Path]],
    out_path: str | Path,
    *,
    expected_qids: Any,
    shard_count: int,
    experiment: Mapping[str, Any] | None = None,
    check_qids_unique: bool = True,
) -> int:
    """Gộp scored parts nhiều shards/seqs, kiểm chứng identity/coverage/order.

    Khác :func:`merge_sidecar_parts` (legacy byte-copy): validate khớp chính
    xác ``actual_query_ids == expected_query_ids`` bằng so sánh lockstep
    streaming (không materialize 6500 rows), cộng kiểm tra part index khi có:

    - sha từng part khớp index (chống sửa bytes sau commit);
    - experiment identity khớp mọi shard (chống trộn checkpoint/model khác);
    - phạm vi positions mỗi shard liên tục, không chồng lấn, đúng shard
      (``pos % shard_count == shard``), phủ đúng subspace của shard;
    - seq liên tục từ 0 trong mỗi shard.

    ``expected_qids`` là iterable các query_id theo đúng thứ tự candidate
    (stream từ candidate sidecar, hoặc từ frozen khi candidate đã cleanup).
    Thiếu/sai vị trí/thay thế query → fail closed trước khi downstream dùng.
    """

    from legal.training.d1_sidecar import (
        SidecarCorruptError,
        SidecarWriter,
        iter_sidecar_rows,
        load_part_index,
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if len(groups) != shard_count:
        raise ValueError(f"Số groups {len(groups)} != shard_count {shard_count}")
    for shard, group in enumerate(groups):
        if not group:
            raise FileNotFoundError(f"Shard {shard} không có part nào")
        for part in group:
            if not Path(part).is_file():
                raise FileNotFoundError(f"Thiếu part file {part} — shard chưa ghi xong")
    # --- Kiểm tra index/ranges/sha/identity (khi index tồn tại) ---
    for shard, group in enumerate(groups):
        parts_dir = Path(group[0]).parent
        index = load_part_index(parts_dir, shard)
        if not index["parts"]:
            continue  # parts cũ không có index → chỉ lockstep validation.
        if (experiment is not None and index["experiment"] is not None
                and dict(index["experiment"]) != dict(experiment)):
            raise SidecarCorruptError(
                str(parts_dir), -1,
                f"shard {shard} thuộc experiment khác (identity không khớp)")
        by_seq = {int(p["seq"]): p for p in index["parts"]}
        names = {Path(p).name for p in group}
        if {p["path"] for p in index["parts"] if p["path"] in names} != names:
            raise SidecarCorruptError(
                str(parts_dir), -1,
                f"shard {shard}: part files không khớp index")
        seqs = sorted(by_seq)
        if seqs != list(range(len(seqs))):
            raise SidecarCorruptError(
                str(parts_dir), -1,
                f"shard {shard}: seq không liên tục từ 0: {seqs}")
        for entry in (by_seq[s] for s in seqs):
            if entry["path"] not in names:
                continue
            if not verify_part_sha(parts_dir / entry["path"], entry):
                raise SidecarCorruptError(
                    str(parts_dir), -1,
                    f"part {entry['path']} bị đổi bytes sau commit")
        # Phạm vi positions: liên tục theo bước shard_count, đúng shard.
        cursor: int | None = None
        for entry in (by_seq[s] for s in seqs):
            if entry["path"] not in names:
                continue
            first, last = int(entry["first_position"]), int(entry["last_position"])
            if first > last:
                raise SidecarCorruptError(
                    str(parts_dir), -1, f"part {entry['path']}: range rỗng")
            if first % shard_count != shard or last % shard_count != shard:
                raise SidecarCorruptError(
                    str(parts_dir), -1,
                    f"part {entry['path']} chứa position sai shard")
            if cursor is None:
                if first != shard:
                    raise SidecarCorruptError(
                        str(parts_dir), -1,
                        f"shard {shard}: part đầu không bắt đầu từ position {shard}")
            elif first != cursor + shard_count:
                raise SidecarCorruptError(
                    str(parts_dir), -1,
                    f"shard {shard}: ranges không liên tục ({cursor} → {first})")
            cursor = last
    # --- Merge lockstep với expected_qids (ghi qua SidecarWriter: canonical + framed) ---
    seen: set[str] = set()
    merged = 0
    writer = SidecarWriter(out)
    expected_iter = iter(expected_qids)
    exhausted_expected = False
    streams = [[iter_sidecar_rows(p) for p in group] for group in groups]
    current = [0] * len(groups)
    alive = [bool(group) for group in groups]
    try:
        while any(alive):
            progressed = False
            for shard, group in enumerate(groups):
                if not alive[shard]:
                    continue
                advanced = False
                while current[shard] < len(group):
                    try:
                        _, row = next(streams[shard][current[shard]])
                    except StopIteration:
                        current[shard] += 1
                        continue
                    qid = str(row.get("query_id", ""))
                    try:
                        expected = next(expected_iter)
                    except StopIteration:
                        raise SidecarCorruptError(
                            str(out), merged,
                            f"dư query {qid} so với expected sequence") from None
                    if qid != expected:
                        raise SidecarCorruptError(
                            str(out), merged,
                            f"sai query ở vị trí {merged}: có {qid}, cần {expected}")
                    if check_qids_unique:
                        if qid in seen:
                            raise SidecarCorruptError(
                                str(out), merged, f"trùng query_id {qid} khi merge")
                        seen.add(qid)
                    writer.write_row(row)
                    merged += 1
                    advanced = True
                    progressed = True
                    break
                if not advanced:
                    alive[shard] = False
            if not progressed:
                break
        try:
            leftover = next(expected_iter)
            raise SidecarCorruptError(
                str(out), merged, f"thiếu query {leftover} trở đi trong merged output")
        except StopIteration:
            exhausted_expected = True
    finally:
        writer.close()
    if not exhausted_expected or not merged:
        raise ValueError("Merge rỗng — mọi part đều trống?")
    return merged


def run_score_shard(
    candidate_sidecar: str | Path,
    *,
    scorer: Any,
    retrieval_blend: float,
    reranker_fusion: str,
    rrf_k: float,
    candidate_k: int,
    shard_index: int,
    shard_count: int,
    shard_total: int | None,
    part_path: str | Path,
    resume: bool = False,
    log: logging.Logger | None = None,
    parts_dir: str | Path | None = None,
    part_size_queries: int | None = None,
    part_size_bytes: int | None = None,
    disk_guard: Any | None = None,
    on_part_closed: Any | None = None,
    experiment_id: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Score 1 shard (dòng vị trí ``shard_index::shard_count``) ra part file(s).

    Mỗi query chấm bằng đúng ``score_one_query`` như path đơn tiến trình nên
    logits đồng nhất bit (cùng batch size); parent merge round-robin khôi phục
    đúng thứ tự gốc. O(1) RAM/query ngoài set qids khi resume.

    Hai chế độ: legacy (``parts_dir=None``: một part duy nhất tại
    ``part_path``) và rotated (``parts_dir`` + ngưỡng ``part_size_*``: nhiều
    part gzip bất biến ``scored_part_{shard}_{seq}.jsonl.gz``, mỗi lần đóng
    gọi ``on_part_closed(meta)`` để parent export). ``disk_guard`` (có
    ``require(need_bytes, purpose)``) được kiểm tra mỗi heartbeat và trước
    mỗi part mới.

    Rotated mode ghi thêm ``parts_index_{shard:02d}.json`` (atomic replace mỗi
    lần close) với phạm vi positions + experiment identity, để merge kiểm
    chứng coverage/order/shard-assignment mà không cần đọc toàn bộ rows.
    ``experiment_id`` (frozen/adapter/seed/shard_count/candidate_k) là
    optional để test nhỏ không cần identity.
    """

    from legal.training.d1_self_mining import score_one_query, validate_scored_row
    from legal.training.d1_sidecar import (
        FramedGzipWriter,
        commit_part_index_entry,
        load_part_index,
        repair_gz_part,
        verify_committed_part,
    )

    log = log or logger
    if not 0 <= shard_index < shard_count:
        raise ValueError(f"shard_index {shard_index} ngoài [0, {shard_count})")
    rotated = parts_dir is not None
    if rotated and (part_size_queries is None and part_size_bytes is None):
        raise ValueError("Rotated mode cần part_size_queries hoặc part_size_bytes")
    if not rotated:
        part_path = Path(part_path)
        part_path.parent.mkdir(parents=True, exist_ok=True)
        done_qids: set[str] = set()
        if resume and part_path.is_file():
            truncate_to_last_complete_line(part_path)
            done_qids = load_sidecar_qids(part_path)
            log.info("Shard %d resume: %d queries đã xong", shard_index, len(done_qids))
        elif part_path.exists():
            raise FileExistsError(f"Part đã tồn tại, không ghi đè: {part_path}")
    else:
        parts_root = Path(parts_dir)
        parts_root.mkdir(parents=True, exist_ok=True)
        prefix = f"scored_part_{shard_index:02d}"
        existing = sorted(parts_root.glob(f"{prefix}_*.jsonl.gz"))
        done_qids = set()
        start_seq = 0
        if existing:
            if not resume:
                raise FileExistsError(f"Parts đã tồn tại: {existing[0]} (dùng --resume)")
            # Chỉ part cuối (seq cao nhất) có thể là active tail dở dang do
            # crash giữa write → được truncate. Mọi part trước đó đã commit
            # (close + read-back OK) nên phải toàn vẹn tuyệt đối — fail closed.
            *committed, tail = existing
            for old in committed:
                info = verify_committed_part(old)
                log.info("Shard %d verify part %s: %d queries",
                         shard_index, old.name, info["records"])
            kept = repair_gz_part(tail, allow_truncate=True)
            log.info("Shard %d resume part %s: %d queries", shard_index, tail.name, kept)
            for old in existing:
                done_qids |= load_sidecar_qids(old)
            seqs = [int(Path(p.stem).stem.split("_")[-1]) for p in existing]
            if seqs != list(range(min(seqs), max(seqs) + 1)):
                from legal.training.d1_sidecar import SidecarCorruptError as _Corrupt

                raise _Corrupt(
                    str(parts_root), -1,
                    f"shard {shard_index}: thiếu part giữa chừng {seqs} — fail closed")
            start_seq = max(seqs) + 1
            log.info("Shard %d resume: %d queries đã xong, tiếp tục từ seq %d",
                     shard_index, len(done_qids), start_seq)
            if experiment_id is not None:
                prior = load_part_index(parts_root, shard_index)
                if prior["experiment"] is not None and prior["experiment"] != dict(experiment_id):
                    from legal.training.d1_sidecar import SidecarCorruptError

                    raise SidecarCorruptError(
                        str(parts_root), -1,
                        "experiment identity của parts cũ khác run hiện tại — không trộn")
    scored_count = 0
    scored_passages = 0
    started = time.perf_counter()
    uncompressed_since_guard = 0

    def _guard(need: int, purpose: str) -> None:
        nonlocal uncompressed_since_guard
        if disk_guard is not None:
            disk_guard.require(need, purpose)

    if not rotated:
        from legal.training.d1_sidecar import SidecarWriter, iter_records

        part_path = Path(part_path)
        part_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "ab" if resume and done_qids else "wb"
        writer = SidecarWriter(part_path, mode=mode)  # type: ignore[arg-type]
        position = -1
        for _index, query_row in iter_records(candidate_sidecar):
            position += 1
            if position % shard_count != shard_index:
                continue
            qid = str(query_row.get("query_id", ""))
            if qid in done_qids:
                continue
            scored_row, passage_count = score_one_query(
                query_row, scorer, retrieval_blend=retrieval_blend,
                reranker_fusion=reranker_fusion, rrf_k=rrf_k,
                candidate_k=candidate_k,
            )
            validate_scored_row(scored_row, candidate_k=candidate_k)
            writer.write_row(scored_row)
            scored_count += 1
            scored_passages += passage_count
            if shard_total and (scored_count == 1 or scored_count % 10 == 0
                                or scored_count == shard_total):
                _guard(1 << 20, "heartbeat scoring")
                log_progress(log, f"D1-C scoring shard {shard_index + 1}/{shard_count}",
                             scored_count, shard_total, started,
                             extra=(f"query_id={qid}, "
                                    f"passages={scored_passages}, {memory_extra()}"))
        writer.close()
        elapsed = time.perf_counter() - started
        log.info("Shard %d xong: scored=%d passages=%d elapsed=%.1fs (%.2fs/query)",
                 shard_index, scored_count, scored_passages,
                 elapsed, elapsed / max(scored_count, 1))
        return {"scored_queries": scored_count, "scored_passages": scored_passages}

    # Rotated mode: nhiều part gzip bất biến.
    from legal.training.d1_sidecar import part_meta_for_file

    parts_root = Path(parts_dir)  # type: ignore[arg-type]
    seq = start_seq
    writer: FramedGzipWriter | None = None
    part_raw = 0
    part_first: int | None = None
    part_last: int | None = None
    experiment_block = dict(experiment_id) if experiment_id is not None else None

    def _open_part() -> None:
        nonlocal writer, part_raw, part_first, part_last
        path = parts_root / f"scored_part_{shard_index:02d}_{seq:06d}.jsonl.gz"
        if path.exists():
            raise FileExistsError(f"Part đã tồn tại, không ghi đè: {path}")
        _guard(64 << 20, f"mở part scored {shard_index}/{seq}")
        writer = FramedGzipWriter(path)
        part_raw = 0
        part_first = None
        part_last = None

    def _close_part() -> dict[str, Any]:
        nonlocal writer, seq
        assert writer is not None
        assert part_first is not None and part_last is not None
        meta = writer.close()
        writer = None
        path = parts_root / f"scored_part_{shard_index:02d}_{seq:06d}.jsonl.gz"
        checked = repair_gz_part(path)
        if checked != meta["records"]:
            raise ValueError(f"Part {path.name} read-back {checked} != {meta['records']}")
        entry = part_meta_for_file(path, records=meta["records"], bytes_raw=meta["bytes_raw"])
        entry.update({"shard": shard_index, "seq": seq, "status": "committed",
                      "first_position": part_first, "last_position": part_last})
        commit_part_index_entry(parts_root, shard_index, entry,
                                experiment=experiment_block)
        seq += 1
        if on_part_closed is not None:
            on_part_closed(entry)
        return entry

    committed: list[dict[str, Any]] = []
    from legal.training.d1_sidecar import iter_records as _iter_records

    position = -1
    for _index, query_row in _iter_records(candidate_sidecar):
        position += 1
        if position % shard_count != shard_index:
            continue
        qid = str(query_row.get("query_id", ""))
        if qid in done_qids:
            continue
        scored_row, passage_count = score_one_query(
            query_row, scorer, retrieval_blend=retrieval_blend,
            reranker_fusion=reranker_fusion, rrf_k=rrf_k,
            candidate_k=candidate_k,
        )
        validate_scored_row(scored_row, candidate_k=candidate_k)
        if writer is None:
            _open_part()
        assert writer is not None
        if part_first is None:
            part_first = position
        part_last = position
        wrote = writer.write_row(scored_row)
        part_raw += wrote
        scored_count += 1
        scored_passages += passage_count
        limit_q = part_size_queries is not None and (writer.records >= part_size_queries)
        limit_b = part_size_bytes is not None and part_raw >= part_size_bytes
        if limit_q or limit_b:
            committed.append(_close_part())
        if shard_total and (scored_count == 1 or scored_count % 10 == 0
                            or scored_count == shard_total):
            _guard(64 << 20, "heartbeat scoring")
            log_progress(log, f"D1-C scoring shard {shard_index + 1}/{shard_count}",
                         scored_count, shard_total, started,
                         extra=(f"query_id={qid}, "
                                f"passages={scored_passages}, {memory_extra()}"))
    if writer is not None:
        if writer.records > 0:
            committed.append(_close_part())
        else:
            writer.close()
    elapsed = time.perf_counter() - started
    log.info("Shard %d xong: scored=%d passages=%d parts=%d elapsed=%.1fs (%.2fs/query)",
             shard_index, scored_count, scored_passages, len(committed),
             elapsed, elapsed / max(scored_count, 1))
    return {"scored_queries": scored_count, "scored_passages": scored_passages,
            "parts": committed}


def load_sidecar_qids(path: str | Path) -> set[str]:
    """Đọc qids đã hoàn thành từ sidecar (streaming, O(1) RAM ngoài set ids).

    Dispatch theo suffix: .jsonl.gz (framed) hoặc .jsonl (plain).
    """

    from legal.training.d1_sidecar import iter_records

    done: set[str] = set()
    for _index, row in iter_records(path):
        done.add(str(row.get("query_id", "")))
    return done


def replay_sidecar(
    path: str | Path,
    writer: IncrementalJsonManifestWriter,
    hasher: ManifestCanonicalHasher,
) -> int:
    """Nạp lại sidecar vào writer+hasher khi resume — O(1) RAM/query."""

    count = 0
    with Path(path).open("rb") as handle:
        for raw in handle:
            line = raw.decode("utf-8")
            if not line.strip():
                continue
            row = json.loads(line)
            writer.write_item(row)
            hasher.update_item(_canonical_dumps(row))
            count += 1
    return count
