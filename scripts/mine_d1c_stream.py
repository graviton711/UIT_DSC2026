"""Streaming D1-C mining over frozen V5 retrieval candidates (bounded RAM/disk).

Thay thế retrieval rebuild của ``mine_d1c.py`` bằng translation từ frozen
``train_candidates/candidates.jsonl`` + pipeline streaming O(1) RAM/query:

    frozen line -> translate -> score -> select -> pairs

Storage (ENOSPC remediation, 09/2026):

- Sidecars gzip framed (``.jsonl.gz``): mỗi record một gzip member độc lập,
  torn tail chỉ mất đúng member cuối, corrupt giữa file fail closed.
  Đọc/ghi qua ``legal.training.d1_sidecar`` (dispatch theo suffix, giữ
  back-compat đọc ``.jsonl`` thường của fixture/artifact cũ).
- Manifests lightweight (schema ``d1-sidecar-v1``): chỉ metadata + counts +
  content digest + sidecar refs (KB), KHÔNG lưu double full rows. Digest chain
  giữ nguyên qua ``ManifestCanonicalHasher`` (semantic parity, không byte parity).
- Parallel scoring ghi nhiều part gzip bất biến
  ``scored_parts/scored_part_{shard}_{seq}.jsonl.gz`` (mặc định 425 queries/part
  để mỗi shard có >=3 checkpoint trước 60% tiến độ), parent merge streaming
  round-robin về ``scored_queries.jsonl.gz`` rồi mới ghi light manifest.

Checkpoint export mid-run (đẩy Dataset từ trong kernel) HIỆN Ở TRẠNG THÁI
BLOCKED/UNPROVEN: chưa có bằng chứng integration thực tế, có nguy cơ race giữa
2 shard, staging tốn thêm disk và poll ``ready`` có thể vượt deadline. Vì vậy
mặc định ``--checkpoint-dataset=""`` (tắt upload); parts chỉ bị xóa SAU KHI
merge + validate thành công, KHÔNG BAO GIỜ xóa dữ liệu chưa có bản durable
được ACK. Khi cần resume xuyên jobs, dùng ``--resume`` đọc lại parts local
(hoặc‑tải dataset đã export post-merge về rồi merge — xem ``d1_sidecar``).

``--resume`` tiếp tục pha scoring từ scored sidecar/part đã có.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legal.retrieval.rerank import TransformerReranker
from legal.training.d1_frozen_stream import (
    CANDIDATE_MANIFEST_NAME,
    CANDIDATE_SIDECAR_NAME,
    RUN_MANIFEST_NAME,
    SCORED_MANIFEST_NAME,
    SCORED_PARTS_DIRNAME,
    SCORED_SIDECAR_NAME,
    SELECTION_MANIFEST_NAME,
    SELECTION_SIDECAR_NAME,
    ManifestCanonicalHasher,
    canonical_query_bytes,
    check_phase_states,
    iter_expected_qids_from_frozen,
    merge_scored_parts,
    run_pairs_phase,
    run_score_phase,
    run_select_phase,
    run_translate_phase,
    scored_manifest_header,
)
from legal.training.d1_self_mining import (
    D1_POLICIES,
    D1_POLICY_SEMI_HARD,
    D1_SEED,
    sha256_file,
    validate_incumbent_adapter,
    validate_provenance,
    validate_scored_row,
)
from legal.training.d1_sidecar import iter_records
from legal.utils.config import load_config, project_path, require_seed
from legal.utils.data import load_documents, load_questions
from legal.utils.logging import get_logger, memory_snapshot, setup_logging


def _tree_hash(paths: list[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted((item for item in paths if item.is_file()), key=lambda p: p.as_posix()):
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError:
            relative = path.as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _resolve_sidecar(manifest_dir: Path, stem: str) -> Path:
    """Ưu tiên .jsonl.gz mới, fallback .jsonl cũ (back-compat resume)."""

    gz = manifest_dir / f"{stem}.jsonl.gz"
    plain = manifest_dir / f"{stem}.jsonl"
    if gz.is_file():
        return gz
    return plain if plain.is_file() else gz


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/production.yaml")
    parser.add_argument("--incumbent", required=True)
    parser.add_argument("--frozen-candidates", required=True,
                        help="Frozen train_candidates/candidates.jsonl từ freeze-v5-retrieval")
    parser.add_argument("--out", default="artifacts/training_pairs_d1c.jsonl")
    parser.add_argument("--manifest-dir", default="artifacts/d1c_self_mining")
    parser.add_argument("--policy", default=D1_POLICY_SEMI_HARD)
    parser.add_argument("--resume", action="store_true",
                        help="Tiếp tục pha scoring từ scored sidecar/part đã có")
    parser.add_argument("--parallel", type=int, default=1,
                        help=">1: parent spawn N shard, mỗi shard 1 GPU (mỗi GPU chấm 1/N queries)")
    parser.add_argument("--shard-index", type=int, default=0, help="(Nội bộ) Chỉ số shard")
    parser.add_argument("--shard-count", type=int, default=1, help="(Nội bộ) Tổng số shard")
    parser.add_argument("--part-out", default=None,
                        help="(Nội bộ, legacy) Shard ghi single part rồi thoát")
    parser.add_argument("--parts-dir", default=None,
                        help="(Nội bộ) Shard ghi rotated parts vào thư mục này rồi thoát")
    parser.add_argument("--part-size-queries", type=int, default=425,
                        help="Số queries mỗi scored part (mặc định 425: >=3 checkpoint/shard trước 60%%)")
    parser.add_argument("--part-size-bytes", type=int, default=None,
                        help="Ngưỡng bytes raw mỗi part (optional, kết hợp với part-size-queries)")
    parser.add_argument("--shard-total", type=int, default=None, help="(Nội bộ) Số query của shard (progress)")
    parser.add_argument("--frozen-sha256", default="", help="(Nội bộ) Identity frozen candidates cho part index")
    parser.add_argument("--adapter-sha256", default="", help="(Nội bộ) Identity incumbent adapter cho part index")
    parser.add_argument("--disk-reserve-gb", type=float, default=4.0,
                        help="Dung lượng luôn giữ lại (mặc định 4GB theo disk budget 20GB/16GB)")
    parser.add_argument("--checkpoint-dataset", default="",
                        help="BLOCKED/UNPROVEN: dataset slug để export parts mid-run (mặc định tắt)")
    parser.add_argument("--cleanup-candidate-sidecar", action="store_true",
                        help="Xóa candidate sidecar local sau khi merge+validate xong (mặc định giữ để audit/resume)")
    parser.add_argument("--keep-scored-parts", action="store_true",
                        help="Giữ lại scored parts sau merge (mặc định xóa để giảm peak disk)")
    args = parser.parse_args()
    if args.policy not in D1_POLICIES:
        raise ValueError(f"Policy không hỗ trợ: {args.policy}")
    if args.parallel > 1 and args.shard_count > 1:
        raise ValueError("--parallel và --shard-index/--shard-count loại trừ nhau")

    setup_logging()
    logger = get_logger("mine-d1c-stream")
    config_path = ROOT / args.config
    config = load_config(config_path)
    seed = require_seed(config)
    if seed != 2026:
        raise ValueError("D1-C khóa seed=2026")

    incumbent = project_path(config, args.incumbent)
    adapter_sha = sha256_file(incumbent / "adapter_model.safetensors")
    adapter_meta = validate_incumbent_adapter(incumbent, expected_adapter_sha256=adapter_sha)
    frozen_path = project_path(config, args.frozen_candidates)
    if not frozen_path.is_file():
        raise FileNotFoundError(f"Frozen candidates thiếu: {frozen_path}")
    frozen_sha256 = sha256_file(frozen_path)
    logger.info("Frozen candidates: %s sha256=%s", frozen_path, frozen_sha256)

    manifest_dir = project_path(config, args.manifest_dir)
    out_path = project_path(config, args.out)
    # O1: sidecars gzip mới; _resolve_sidecar giữ back-compat đọc plain khi resume artifact cũ.
    candidate_sidecar = _resolve_sidecar(manifest_dir, "candidate_queries")
    is_child = args.shard_count > 1
    if manifest_dir.exists() and not args.resume and not is_child:
        raise FileExistsError(f"D1-C manifest dir đã tồn tại, không ghi đè: {manifest_dir}")
    manifest_dir.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not args.resume and not is_child:
        raise FileExistsError(f"D1-C output đã tồn tại, không ghi đè: {out_path}")

    from legal.training.d1_sidecar import DiskGuard

    guard = DiskGuard(manifest_dir, reserve_bytes=int(args.disk_reserve_gb * 1024**3))
    snap = memory_snapshot(disk_path=manifest_dir)
    logger.info("Startup mem/disk: %s", snap)
    if args.checkpoint_dataset:
        logger.warning(
            "Checkpoint mid-run export tới %s là UNPROVEN (chưa có integration test "
            "Kaggle thực tế). Sẽ chỉ export post-merge full-snapshot, KHÔNG xóa local "
            "trước ACK đầy đủ.", args.checkpoint_dataset)

    # ---------- Child shard: chỉ chấm slice của mình rồi thoát ----------
    # (Parent đã translate xong trong cùng kernel nên candidate sidecar có sẵn.)
    if is_child:
        from legal.training.d1_frozen_stream import run_score_shard

        if not candidate_sidecar.is_file():
            raise FileNotFoundError(
                f"Candidate sidecar thiếu (parent chưa translate?): {candidate_sidecar}")
        logger.info("Shard %d/%d: incumbent MaxP scoring (GPU riêng)",
                    args.shard_index + 1, args.shard_count)
        guard.require(512 << 20, f"shard {args.shard_index} khởi động")
        scorer = TransformerReranker(
            incumbent,
            batch_size=int(config["reranker"].get("batch_size", 16)),
            max_length=int(config["reranker"].get("max_length", 2048)),
        )
        experiment_id = {
            "frozen_sha256": args.frozen_sha256,
            "adapter_sha256": args.adapter_sha256 or adapter_sha,
            "seed": D1_SEED,
            "shard_count": args.shard_count,
            "candidate_k": 40,
        }
        if args.parts_dir:
            shard_stats = run_score_shard(
                candidate_sidecar, scorer=scorer,
                retrieval_blend=float(config["reranker"].get("retrieval_blend", 0.25)),
                reranker_fusion=str(config["reranker"].get("fusion", "weighted")),
                rrf_k=float(config["reranker"].get("rrf_k", 60.0)),
                candidate_k=40, shard_index=args.shard_index,
                shard_count=args.shard_count, shard_total=args.shard_total,
                part_path=Path(args.part_out) if args.part_out else Path(args.parts_dir) / "unused",
                resume=args.resume, log=logger,
                parts_dir=Path(args.parts_dir),
                part_size_queries=args.part_size_queries,
                part_size_bytes=args.part_size_bytes,
                disk_guard=guard,
                experiment_id=experiment_id,
            )
        else:
            if not args.part_out:
                raise ValueError("Shard cần --part-out hoặc --parts-dir")
            shard_stats = run_score_shard(
                candidate_sidecar, scorer=scorer,
                retrieval_blend=float(config["reranker"].get("retrieval_blend", 0.25)),
                reranker_fusion=str(config["reranker"].get("fusion", "weighted")),
                rrf_k=float(config["reranker"].get("rrf_k", 60.0)),
                candidate_k=40, shard_index=args.shard_index,
                shard_count=args.shard_count, shard_total=args.shard_total,
                part_path=Path(args.part_out), resume=args.resume, log=logger,
                disk_guard=guard,
            )
        logger.info("Shard %d xong: %s mem=%s", args.shard_index, shard_stats,
                    memory_snapshot(disk_path=manifest_dir))
        return

    documents_path = project_path(config, config["data"]["documents"])
    train_path = project_path(config, config["data"]["train_questions"])
    dev_path = project_path(config, config["data"]["dev_questions"])
    # O5.2: đọc trực tiếp từ mount/symlink, không copy/giải nén thêm frozen input.
    documents = load_documents(documents_path)
    questions = load_questions(train_path, require_labels=True)
    dev_ids = {q.question_id for q in load_questions(dev_path, require_labels=True)}
    gold_map = {q.question_id: list(q.positive_document_ids) for q in questions}
    documents_by_id = {d.document_id: d for d in documents}
    logger.info("D1-C stream: documents=%d gold_queries=%d dev_ids=%d",
                len(documents_by_id), len(gold_map), len(dev_ids))

    cache_dir = project_path(config, "artifacts/dense_cache")
    cache_files = [p for p in cache_dir.rglob("*") if p.is_file()]
    lexical_files = [p for p in cache_files if p.name.startswith("lexical_")]
    dense_files = [p for p in cache_files if p not in lexical_files]
    if not lexical_files or not dense_files:
        raise FileNotFoundError("D1-C cần cả lexical và dense cache đã mount")
    source_files = [
        p for parent in (ROOT / "src", ROOT / "scripts", ROOT / "configs")
        for p in parent.rglob("*") if p.is_file()
    ]
    data_files = [p for p in (ROOT / "data" / "legalir").rglob("*") if p.is_file()]
    corpus_files = [p for p in documents_path.rglob("*") if p.is_file()]
    provenance = {
        "code_commit": os.environ.get("LEGALIR_SOURCE_COMMIT", "working-tree-bundle"),
        "working_tree_diff_sha256": _tree_hash(source_files, ROOT),
        "config_sha256": sha256_file(config_path),
        "base_model_revision": adapter_meta["base_model_revision"],
        "tokenizer_sha256": adapter_meta["tokenizer_sha256"],
        "clean_incumbent_adapter_sha256": adapter_meta["clean_incumbent_adapter_sha256"],
        "candidate_cache_sha256": "pending-translate-phase",
        "lexical_index_sha256": _tree_hash(lexical_files, ROOT),
        "dense_index_sha256": _tree_hash(dense_files, ROOT),
        "data_tree_sha256": _tree_hash(data_files, ROOT),
        "corpus_tree_sha256": _tree_hash(corpus_files, ROOT),
    }

    retrieval_blend = float(config["reranker"].get("retrieval_blend", 0.25))
    reranker_fusion = str(config["reranker"].get("fusion", "weighted"))
    rrf_k = float(config["reranker"].get("rrf_k", 60.0))
    candidate_k = 40

    candidate_manifest_path = manifest_dir / CANDIDATE_MANIFEST_NAME
    candidate_sidecar = manifest_dir / CANDIDATE_SIDECAR_NAME
    scored_manifest_path = manifest_dir / SCORED_MANIFEST_NAME
    scored_sidecar = manifest_dir / SCORED_SIDECAR_NAME
    selection_manifest_path = manifest_dir / SELECTION_MANIFEST_NAME
    selection_sidecar = manifest_dir / SELECTION_SIDECAR_NAME
    scored_parts_dir = manifest_dir / SCORED_PARTS_DIRNAME

    experiment = {
        "frozen_sha256": frozen_sha256,
        "adapter_sha256": adapter_sha,
        "seed": D1_SEED,
        "shard_count": max(1, args.parallel),
        "candidate_k": candidate_k,
    }

    # ---------- Phase-state resume: phase nào COMPLETE thì skip ----------
    # Mỗi phase chỉ skip khi artifact validate streaming + khớp identity +
    # khớp hash chain (xem check_phase_states). --resume trên thư mục trống
    # tương đương chạy mới hoàn toàn.
    phase_states: dict[str, object] = {
        "translate": "incomplete", "scoring": "incomplete",
        "selection": "incomplete", "pairs": "incomplete", "detail": {},
        "translated": 0, "total_passages": 0, "candidate_hash": "",
        "candidate_provenance": {}, "scored_hash": "",
        "selection_hash": "", "pairs_count": 0,
    }
    if args.resume:
        phase_states = check_phase_states(
            manifest_dir, pairs_path=out_path, frozen_sha256=frozen_sha256,
            adapter_sha256=adapter_sha, seed=D1_SEED, policy=args.policy,
            candidate_k=candidate_k,
        )
        logger.info("Resume phase states: %s",
                    {key: phase_states[key] for key in
                     ("translate", "scoring", "selection", "pairs")})

    # ---------- Phase 1: translate frozen -> candidate manifest + sidecar ----------
    if phase_states["translate"] == "complete":
        translated = int(phase_states["translated"])  # type: ignore[arg-type]
        total_passages = int(phase_states["total_passages"])  # type: ignore[arg-type]
        translate_stats = {
            "query_count": translated,
            "excluded_dev_query_count": 0,
            "total_passages": total_passages,
            "payload_hash": "",
            "manifest_hash": str(phase_states["candidate_hash"]),
            "provenance": dict(phase_states["candidate_provenance"]),  # type: ignore[arg-type]
        }
        provenance["candidate_cache_sha256"] = (
            translate_stats["provenance"].get("candidate_cache_sha256", ""))
        validate_provenance(provenance)
        logger.info("Phase 1: SKIP (candidate manifest hợp lệ: queries=%d passages=%d hash=%s)",
                    translated, total_passages, translate_stats["manifest_hash"])
    else:
        guard.require(2 << 30, "phase translate (candidate gz ~1GB)")
        logger.info("Phase 1 mem/disk trước translate: %s",
                    memory_snapshot(disk_path=manifest_dir))
        translate_stats = run_translate_phase(
            frozen_path, documents_by_id=documents_by_id, gold_map=gold_map,
            dev_ids=dev_ids, provenance=provenance, seed=D1_SEED,
            candidate_k=candidate_k, chunk_k=5, manifest_path=candidate_manifest_path,
            sidecar_path=candidate_sidecar, log=logger, frozen_sha256=frozen_sha256,
        )
        translated = translate_stats["query_count"]
        total_passages = translate_stats["total_passages"]
        provenance["candidate_cache_sha256"] = translate_stats["payload_hash"]
        validate_provenance(provenance)
        logger.info("Phase 1: queries=%d skipped_dev=%d passages=%d payload_hash=%s",
                    translated, translate_stats["excluded_dev_query_count"],
                    total_passages, translate_stats["payload_hash"])
    # O5.1: giải phóng documents sau khi translate đã persist (giảm RSS trước scoring).
    # Không còn consumer nào cần documents_by_id sau điểm này (scoring chỉ đọc sidecar).
    del documents_by_id
    del documents
    del questions
    gc.collect()
    logger.info("Sau translate (đã del documents_by_id): %s",
                memory_snapshot(disk_path=manifest_dir))

    # ---------- Phase 2a: score (parent spawn shards | đơn tiến trình) ----------
    # Parent KHÔNG load model (tránh chiếm VRAM GPU 0 của shard + tốn thời gian);
    # mỗi child load 1 bản trên GPU riêng của nó.
    guard.require(3 << 30, "phase scoring (parts + merge, gz)")
    experiment["shard_count"] = max(1, args.parallel)

    def _expected_qids() -> Any:
        """Thứ tự candidate: ưu tiên candidate sidecar, fallback frozen input."""

        if candidate_sidecar.is_file():
            logger.info("Merge dùng expected order từ candidate sidecar")
            return (str(row.get("query_id", "")) for _, row in iter_records(candidate_sidecar))
        logger.warning("Candidate sidecar đã cleanup — merge kiểm chứng từ frozen input")
        return iter_expected_qids_from_frozen(frozen_path, dev_ids)

    def _merge_existing_parts(reason: str) -> dict[str, Any]:
        """Merge-only (Case B): dùng parts hợp lệ, không inference lại."""

        from legal.training.d1_sidecar import (
            validate_light_manifest,
            write_light_manifest,
        )

        groups: list[list[Path]] = []
        for shard in range(args.parallel):
            parts = sorted(scored_parts_dir.glob(f"scored_part_{shard:02d}_*.jsonl.gz"))
            if not parts:
                raise FileNotFoundError(f"Shard {shard} không ghi part nào")
            groups.append(parts)
        guard.require(2 << 30, "merge scored parts (merged gz)")
        if scored_sidecar.is_file():
            # Merge dở dang lần trước (không manifest) → xóa file dở, merge lại.
            scored_sidecar.unlink()
        try:
            merged = merge_scored_parts(
                groups, scored_sidecar, expected_qids=_expected_qids(),
                shard_count=args.parallel, experiment=experiment)
        except Exception:
            if scored_sidecar.is_file():
                scored_sidecar.unlink(missing_ok=True)
            raise
        logger.info("Đã gộp %d shards → %d queries (%s)", args.parallel, merged, reason)
        scored_header = scored_manifest_header(
            seed=D1_SEED, candidate_k=candidate_k, retrieval_blend=retrieval_blend,
            reranker_fusion=reranker_fusion, rrf_k=rrf_k, provenance=provenance,
            source_candidate_manifest_sha256=translate_stats["manifest_hash"],
        )
        hasher = ManifestCanonicalHasher(scored_header, "queries")
        scored_count = 0
        for _index, row in iter_records(scored_sidecar):
            validate_scored_row(row, candidate_k=candidate_k)
            hasher.update_item(canonical_query_bytes(row))
            scored_count += 1
        if scored_count != translated:
            raise AssertionError(f"Replay {scored_count} != translated {translated}")
        from legal.training.d1_sidecar import part_meta_for_file

        merged_meta = part_meta_for_file(
            scored_sidecar, records=scored_count, bytes_raw=0)
        stats = {
            "scored_queries": scored_count,
            "manifest_hash": hasher.hexdigest(),
        }
        write_light_manifest(
            scored_manifest_path, phase="score", manifest_type="scored", seed=D1_SEED,
            header=scored_header, array_key="queries",
            counts={"records": scored_count},
            digests={"content_sha256": stats["manifest_hash"]},
            sidecars=[{**merged_meta, "path": scored_sidecar.name}],
            provenance=provenance,
        )
        validate_light_manifest(
            scored_manifest_path,
            lambda row: validate_scored_row(row, candidate_k=candidate_k),
            expected_records=scored_count,
        )
        if not args.keep_scored_parts:
            for group in groups:
                for part in group:
                    try:
                        part.unlink(missing_ok=True)
                    except OSError as exc:
                        logger.warning("Không xóa được part file %s (%s)", part, exc)
            # Index chỉ phục vụ merge validation → xóa cùng parts sau merge.
            for index_file in sorted(scored_parts_dir.glob("parts_index_*.json")):
                try:
                    index_file.unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("Không xóa được part index %s (%s)", index_file, exc)
            try:
                scored_parts_dir.rmdir()
            except OSError:
                pass
        return stats

    if phase_states["scoring"] == "complete":
        # Case C: merged scored sidecar + manifest hợp lệ → bỏ qua scoring lẫn merge.
        score_stats = {
            "scored_queries": int(phase_states["translated"]),
            "manifest_hash": str(phase_states["scored_hash"]),
        }
        logger.info("Phase 2a: SKIP scoring+merge (scored manifest hợp lệ: %d queries hash=%s)",
                    score_stats["scored_queries"], score_stats["manifest_hash"])
    elif phase_states["scoring"] == "parts_only" and args.parallel > 1:
        # Case B: parts hợp lệ nhưng merged chưa xong → chỉ merge.
        score_stats = _merge_existing_parts("resume merge-only")
    elif args.parallel > 1:
        shard_totals = [
            sum(1 for pos in range(translated) if pos % args.parallel == shard)
            for shard in range(args.parallel)
        ]
        scored_parts_dir.mkdir(parents=True, exist_ok=True)
        if not args.resume and any(scored_parts_dir.iterdir()):
            raise FileExistsError(f"Scored parts đã tồn tại: {scored_parts_dir}")
        import subprocess as _subprocess

        procs = []
        for shard in range(args.parallel):
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(shard)
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--config", str(args.config),
                "--incumbent", str(args.incumbent),
                "--frozen-candidates", str(args.frozen_candidates),
                "--out", str(args.out),
                "--manifest-dir", str(args.manifest_dir),
                "--policy", str(args.policy),
                "--parallel", "1",
                "--shard-index", str(shard),
                "--shard-count", str(args.parallel),
                "--parts-dir", str(scored_parts_dir),
                "--part-size-queries", str(args.part_size_queries),
                "--shard-total", str(shard_totals[shard]),
                "--disk-reserve-gb", str(args.disk_reserve_gb),
                "--frozen-sha256", frozen_sha256,
                "--adapter-sha256", adapter_sha,
            ]
            if args.part_size_bytes is not None:
                cmd += ["--part-size-bytes", str(args.part_size_bytes)]
            if args.resume:
                cmd.append("--resume")
            logger.info("Spawn shard %d/%d (GPU %d): %d queries (part=%d queries)",
                        shard + 1, args.parallel, shard, shard_totals[shard],
                        args.part_size_queries)
            procs.append(_subprocess.Popen(cmd, env=env))
        codes = [proc.wait() for proc in procs]
        if any(codes):
            raise SystemExit(f"Shard thất bại, exit codes: {codes}")
        logger.info("Shards xong, mem/disk trước merge: %s",
                    memory_snapshot(disk_path=manifest_dir))
        score_stats = _merge_existing_parts("shards mới")
        # Checkpoint post-merge (optional, full-snapshot, UNPROVEN mid-run nên mặc định tắt).
        if args.checkpoint_dataset:
            logger.warning("Export checkpoint post-merge tới %s (thủ công, chưa tự động resume)",
                           args.checkpoint_dataset)
    else:
        logger.info("Phase 2a: incumbent MaxP scoring (đơn tiến trình)")
        scorer = TransformerReranker(
            incumbent,
            batch_size=int(config["reranker"].get("batch_size", 16)),
            max_length=int(config["reranker"].get("max_length", 2048)),
        )
        score_stats = run_score_phase(
            candidate_sidecar, scorer=scorer, retrieval_blend=retrieval_blend,
            reranker_fusion=reranker_fusion, rrf_k=rrf_k, seed=D1_SEED,
            candidate_k=candidate_k, provenance=provenance,
            source_candidate_manifest_sha256=translate_stats["manifest_hash"],
            expected_queries=translated, total_passages=total_passages,
            manifest_path=scored_manifest_path, sidecar_path=scored_sidecar,
            resume=args.resume, log=logger, disk_guard=guard,
        )
        del scorer
        gc.collect()
    logger.info("Phase 2a: scored=%d source_hash=%s mem=%s",
                score_stats["scored_queries"], score_stats["manifest_hash"],
                memory_snapshot(disk_path=manifest_dir))

    # ---------- Phase 2b: select (stream scored sidecar) ----------
    # Case D: selection hợp lệ → skip, dùng hash đã lưu.
    if phase_states["selection"] == "complete":
        sel_stats = {
            "selected_queries": translated,
            "eligible_queries": int(phase_states.get("eligible_queries", 0)),
            "manifest_hash": str(phase_states["selection_hash"]),
        }
        logger.info("Phase 2b: SKIP selection (manifest hợp lệ hash=%s)",
                    sel_stats["manifest_hash"])
    else:
        guard.require(1 << 30, "phase select")
        logger.info("Phase 2b mem/disk trước select: %s",
                    memory_snapshot(disk_path=manifest_dir))
        sel_stats = run_select_phase(
            scored_sidecar, policy_version=args.policy, seed=D1_SEED,
            provenance=provenance,
            source_scored_manifest_sha256=score_stats["manifest_hash"],
            expected_queries=translated, manifest_path=selection_manifest_path,
            sidecar_path=selection_sidecar, log=logger, disk_guard=guard,
        )
        logger.info("Phase 2b: selected=%d eligible=%d selection_hash=%s",
                    sel_stats["selected_queries"], sel_stats["eligible_queries"],
                    sel_stats["manifest_hash"])

    # Candidate sidecar lifecycle (appendix 3): chỉ xóa khi flag bật, sau khi cả
    # 2 shard xong + merge/validate xong + không còn consumer. Mặc định GIỮ để
    # audit/resume. Provenance vẫn khôi phục được từ frozen input khi cần.
    if args.cleanup_candidate_sidecar:
        if candidate_sidecar.is_file():
            logger.info("Cleanup candidate sidecar %s (flag bật, đã merge+validate xong)",
                        candidate_sidecar)
            candidate_sidecar.unlink()
    else:
        logger.info("Giữ candidate sidecar %s cho audit/resume (mặc định, không --cleanup)",
                    candidate_sidecar)

    # ---------- Phase 2c: pairs (stream selection sidecar) ----------
    # Case E: pairs + run_manifest hợp lệ → validate xong, kết thúc (không ghi đè).
    if phase_states["pairs"] == "complete":
        pairs_sha256 = sha256_file(out_path)
        logger.info("Phase 2c: SKIP pairs (artifact hợp lệ: %d rows sha=%s)",
                    phase_states["pairs_count"], pairs_sha256)
        logger.info("D1-C stream mining complete (resumed, không ghi mới): %s",
                    manifest_dir / RUN_MANIFEST_NAME)
        return
    guard.require(1 << 30, "phase pairs + output collection")
    if out_path.exists() and not args.resume:
        raise FileExistsError(f"D1-C output đã tồn tại, không ghi đè: {out_path}")
    pairs_stats = run_pairs_phase(
        selection_sidecar, out_path=out_path, pair_policy_version=args.policy,
        seed=D1_SEED, selection_hash=sel_stats["manifest_hash"],
        provenance=provenance, log=logger, disk_guard=guard,
    )
    pairs_sha256 = sha256_file(out_path)
    logger.info("Phase pairs mem/disk cuối: %s", memory_snapshot(disk_path=manifest_dir))
    report = {
        "seed": seed,
        "policy": args.policy,
        "streaming": True,
        "storage": {
            "sidecar_format": "framed-gzip-v1 (.jsonl.gz)",
            "manifest_format": "d1-sidecar-v1 (lightweight, KB)",
            "part_size_queries": args.part_size_queries,
            "part_size_bytes": args.part_size_bytes,
            "disk_reserve_gb": args.disk_reserve_gb,
            "checkpoint_dataset": args.checkpoint_dataset or None,
            "checkpoint_note": "mid-run export BLOCKED/UNPROVEN; parts chỉ xóa sau merge+validate",
            "candidate_sidecar_kept": not args.cleanup_candidate_sidecar,
            "scored_parts_kept": bool(args.keep_scored_parts),
        },
        "frozen_candidates": str(frozen_path),
        "frozen_candidates_sha256": frozen_sha256,
        "source_queries": sel_stats["selected_queries"],
        "eligible_queries": sel_stats["eligible_queries"],
        "ineligible_queries": sel_stats["selected_queries"] - sel_stats["eligible_queries"],
        "pairs": pairs_stats["pairs"],
        "pairs_path": str(out_path),
        "pairs_sha256": pairs_sha256,
        "incumbent": str(incumbent),
        "incumbent_adapter_sha256": adapter_sha,
        "reranker_fusion": reranker_fusion,
        "candidate_cache_sha256": provenance["candidate_cache_sha256"],
        "source_candidate_manifest_sha256": translate_stats["manifest_hash"],
        "source_scored_manifest_sha256": score_stats["manifest_hash"],
        "selection_manifest_sha256": sel_stats["manifest_hash"],
    }
    _write_json(manifest_dir / RUN_MANIFEST_NAME, report)
    logger.info("D1-C stream mining complete: %s", report)


if __name__ == "__main__":
    main()
