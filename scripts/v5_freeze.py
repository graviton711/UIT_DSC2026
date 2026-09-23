"""Freeze V5 retrieval outputs + mine V5 pairs exactly once (isolated experiment).

Does NOT overwrite official V5 artifacts. All outputs go under an isolated
run directory, e.g. artifacts/experiments/d2_full_d1c_lce/run_<id>/.

- Retrieval freeze: validates existing candidates_top40 (produced by the
  official retrieve-candidates step) + corpus hash + config, splits frozen
  train/dev pools without re-ranking.
- Mine-v5: runs the ORIGINAL approved V5 mining policy
  (use-hybrid + inference-window, negatives 15, random 0, neg_min_rank 1,
  cap_pos 1 cap_hard 5, exclude_dev) exactly once, validates exact 1:5,
  writes immutable manifest. BCE and LCE must consume this same file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legal.training.pairs import mine_training_pairs, save_training_pairs
from legal.utils.config import load_config, project_path, require_seed
from legal.utils.data import load_documents, load_questions
from legal.utils.logging import get_logger, setup_logging


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _corpus_hash(documents_path: Path) -> str:
    digest = hashlib.sha256()
    files = sorted([p for p in documents_path.rglob("*") if p.is_file()], key=lambda p: p.as_posix())
    if not files:
        raise FileNotFoundError(f"Corpus rỗng: {documents_path}")
    for path in files:
        try:
            rel = path.relative_to(ROOT).as_posix()
        except ValueError:
            rel = path.as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def cmd_freeze_retrieval(args) -> None:
    setup_logging()
    logger = get_logger("v5-freeze-retrieval")
    config = load_config(ROOT / args.config)
    seed = require_seed(config)
    if seed != 2026:
        raise ValueError("V5 khóa seed=2026")
    # Preserve official retrieval semantics: verify exact production values.
    retrieval = config.get("retrieval", {})
    chunking = retrieval.get("chunking", {})
    if (int(chunking.get("max_chars", -1)), int(chunking.get("overlap_chars", -1))) != (3500, 250):
        raise ValueError("V5 chunking drift (cần 3500/250)")
    if int(config.get("reranker", {}).get("candidate_k", -1)) != 40:
        raise ValueError("V5 candidate_k drift (cần 40)")
    if int(config.get("reranker", {}).get("chunk_k", -1)) != 5:
        raise ValueError("V5 chunk_k drift (cần 5)")

    documents_path = project_path(config, config["data"]["documents"])
    corpus_hash = _corpus_hash(documents_path)
    candidates_src = project_path(config, args.candidates)
    if not candidates_src.is_file():
        raise FileNotFoundError(
            f"Thiếu {candidates_src} — chạy Kaggle steps index-lexical/index-dense/"
            "retrieve-candidates trước (không tự chế retrieval params)"
        )
    out_dir = project_path(config, args.out_dir)
    if out_dir.exists():
        raise FileExistsError(f"Retrieval freeze dir đã tồn tại, không ghi đè: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "train_candidates").mkdir(parents=True)
    (out_dir / "dev500_candidates").mkdir(parents=True)

    dev_ids = {q.question_id for q in load_questions(project_path(config, config["data"]["dev_questions"]))}
    train_path, dev_path = out_dir / "train_candidates" / "candidates.jsonl", out_dir / "dev500_candidates" / "candidates.jsonl"
    n_train = n_dev = 0
    with candidates_src.open("r", encoding="utf-8") as src, train_path.open("w", encoding="utf-8") as ft, dev_path.open("w", encoding="utf-8") as fd:
        for line in src:
            if not line.strip():
                continue
            rec = json.loads(line)
            qid = str(rec.get("question_id", ""))
            docs = rec.get("docs") or []
            if len(docs) != 40:
                raise ValueError(f"{qid}: candidate window phải đúng 40 docs (nhận {len(docs)})")
            if qid in dev_ids:
                fd.write(line if line.endswith("\n") else line + "\n")
                n_dev += 1
            else:
                ft.write(line if line.endswith("\n") else line + "\n")
                n_train += 1
    manifest = {
        "seed": seed,
        "source_candidates": str(candidates_src),
        "source_sha256": _sha256_file(candidates_src),
        "corpus_hash": corpus_hash,
        "retrieval_config": retrieval,
        "reranker_candidate_k": 40,
        "reranker_chunk_k": 5,
        "train_candidate_questions": n_train,
        "dev500_candidate_questions": n_dev,
        "train_candidates_file": str(train_path),
        "train_candidates_sha256": _sha256_file(train_path),
        "dev_candidates_file": str(dev_path),
        "dev_candidates_sha256": _sha256_file(dev_path),
    }
    _write_json(out_dir / "retrieval_config.json", manifest)
    logger.info("V5 retrieval frozen: train=%d dev=%d -> %s", n_train, n_dev, out_dir)


def validate_frozen_v5_groups(
    records: list[dict], exclude_ids: set[str]
) -> dict[str, list[dict]]:
    """Validate frozen V5 exact-1:5 groups (chunk-level contract).

    Một group được phép chứa nhiều chunk cùng document — chunk-level hard
    negatives cùng doc không ảnh hưởng học reranker, và ép distinct-doc sẽ
    làm lệch khỏi policy mine V5 production (dedup mặc định). Tính duy nhất
    kiểm tra trên cặp (document_id, passage); dev leakage vẫn cấm tuyệt đối.
    """
    by_q: dict[str, list[dict]] = {}
    for row in records:
        by_q.setdefault(str(row["question_id"]), []).append(row)
    for qid, rows in by_q.items():
        if qid in exclude_ids:
            raise ValueError(f"Dev leakage trong V5 pairs: {qid}")
        pos = [r for r in rows if int(r["label"]) == 1]
        neg = [r for r in rows if int(r["label"]) == 0]
        if len(pos) != 1 or len(neg) != 5 or len(rows) != 6:
            raise ValueError(f"{qid}: V5 group phải đúng 1:5 (nhận {len(pos)}:{len(neg)})")
        pair_keys = [
            (str(r["document_id"]), str(r.get("passage", ""))) for r in rows
        ]
        if len(set(pair_keys)) != 6:
            raise ValueError(f"{qid}: pair (document_id, passage) trùng")
    return by_q


def cmd_mine_v5(args) -> None:
    setup_logging()
    logger = get_logger("v5-freeze-mine")
    config = load_config(ROOT / args.config)
    seed = require_seed(config)
    documents = load_documents(project_path(config, config["data"]["documents"]))
    questions = load_questions(project_path(config, config["data"]["train_questions"]), require_labels=True)
    dev_path = project_path(config, config["data"]["dev_questions"])
    exclude_ids = {k for k in json.loads(dev_path.read_text(encoding="utf-8"))}
    # ĐÚNG policy mine V5 production: dedup_per_doc=None → default theo config
    # (dedup tối đa 2 chunk/doc). Chunk-level hard negatives cùng doc được
    # giữ nguyên có chủ đích — ép distinct-doc sẽ làm lệch khỏi V5.
    records = mine_training_pairs(
        config,
        documents,
        questions,
        negatives_per_query=15,
        random_negatives=0,
        chunk_n=None,
        dedup_per_doc=None,
        neg_min_rank=1,
        cap_pos=1,
        cap_hard=5,
        exclude_question_ids=exclude_ids,
        use_hybrid_candidates=True,
        hybrid_candidate_k=None,
        inference_window=True,
        score_source="sparse",
        perc_pos=0.95,
    )
    # Validate TRƯỚC khi ghi file để không để lại out_dir nửa vời
    # (retry sau fail sẽ vướng FileExistsError).
    by_q = validate_frozen_v5_groups(records, exclude_ids)
    out_dir = project_path(config, args.out_dir)
    if out_dir.exists():
        raise FileExistsError(f"V5 pairs dir đã tồn tại, không ghi đè: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)
    pairs_path = out_dir / "frozen_train_manifest.jsonl"
    save_training_pairs(pairs_path, records)
    manifest = {
        "seed": seed,
        "mining_policy": "v5-inference-window-hybrid-rrf-top40-chunkk5-cap1x5-exclude-dev",
        "negatives_per_query": 15,
        "random_negatives": 0,
        "neg_min_rank": 1,
        "cap_pos": 1,
        "cap_hard": 5,
        "groups": len(by_q),
        "pairs": len(records),
        "pairs_file": str(pairs_path),
        "pairs_sha256": _sha256_file(pairs_path),
    }
    _write_json(out_dir / "dataset_manifest.json", manifest)
    logger.info("V5 pairs frozen: groups=%d pairs=%d -> %s", len(by_q), len(records), pairs_path)


def cmd_validate_pairs(args) -> None:
    """Validate một pairs file đã mine (kể cả salvage từ kernel fail) và ghi
    dataset_manifest.json để có thể push dataset mà không cần mine lại."""
    setup_logging()
    logger = get_logger("v5-validate-pairs")
    config = load_config(ROOT / args.config)
    require_seed(config)
    dev_path = project_path(config, config["data"]["dev_questions"])
    exclude_ids = {k for k in json.loads(dev_path.read_text(encoding="utf-8"))}
    pairs_path = Path(args.pairs)
    if not pairs_path.is_absolute():
        pairs_path = ROOT / pairs_path
    records: list[dict] = []
    with pairs_path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    by_q = validate_frozen_v5_groups(records, exclude_ids)
    manifest = {
        "seed": require_seed(config),
        "mining_policy": "v5-inference-window-hybrid-rrf-top40-chunkk5-cap1x5-exclude-dev",
        "groups": len(by_q),
        "pairs": len(records),
        "pairs_file": str(pairs_path),
        "pairs_sha256": _sha256_file(pairs_path),
    }
    if args.write_manifest:
        manifest_path = pairs_path.parent / "dataset_manifest.json"
        _write_json(manifest_path, manifest)
        logger.info("Đã ghi %s", manifest_path)
    logger.info(
        "V5 pairs hợp lệ: groups=%d pairs=%d sha256=%s",
        len(by_q), len(records), manifest["pairs_sha256"],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="stage", required=True)
    p_ret = sub.add_parser("retrieval")
    p_ret.add_argument("--config", default="configs/production.yaml")
    p_ret.add_argument("--candidates", default="artifacts/candidates_top40.jsonl")
    p_ret.add_argument("--out-dir", required=True)
    p_ret.set_defaults(func=lambda a: cmd_freeze_retrieval(a))
    p_mine = sub.add_parser("mine-v5")
    p_mine.add_argument("--config", default="configs/production.yaml")
    p_mine.add_argument("--out-dir", required=True)
    p_mine.set_defaults(func=lambda a: cmd_mine_v5(a))
    p_val = sub.add_parser("validate-pairs")
    p_val.add_argument("--config", default="configs/production.yaml")
    p_val.add_argument("--pairs", required=True, help="Pairs JSONL cần validate")
    p_val.add_argument("--write-manifest", action="store_true",
                       help="Ghi dataset_manifest.json cạnh file pairs")
    p_val.set_defaults(func=lambda a: cmd_validate_pairs(a))
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
