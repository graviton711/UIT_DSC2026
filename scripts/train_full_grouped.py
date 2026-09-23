"""Train isolated full-size grouped BCE/LCE from a frozen exact-1:5 manifest.

Both arms consume the SAME frozen V5 pairs; only the loss differs.
Enforces seed=2026, 1 group/GPU, 2 GPUs, dynamic optimizer steps.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legal.training.grouped_full import FULL_POS_WEIGHT, FULL_TAU, train_full_grouped
from legal.training.grouped_reranker import load_pair_groups, sha256_file
from legal.utils.config import load_config, project_path, require_seed
from legal.utils.logging import get_logger, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/production.yaml")
    parser.add_argument("--pairs", required=True, help="Frozen exact-1:5 JSONL")
    parser.add_argument("--pairs-sha256", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--mode", required=True, choices=("grouped_bce", "grouped_lce"))
    parser.add_argument("--tau", type=float, default=FULL_TAU)
    parser.add_argument("--pos-weight", type=float, default=FULL_POS_WEIGHT)
    args = parser.parse_args()

    setup_logging()
    logger = get_logger("train-full-grouped")
    config = load_config(ROOT / args.config)
    seed = require_seed(config)
    pairs_path = project_path(config, args.pairs)
    output_path = project_path(config, args.output)
    manifest_path = project_path(config, args.manifest)
    if output_path.exists():
        raise FileExistsError(f"Output đã tồn tại, không ghi đè: {output_path}")
    expected_sha = args.pairs_sha256 or sha256_file(pairs_path)
    if args.pairs_sha256 and sha256_file(pairs_path) != args.pairs_sha256:
        raise ValueError("Frozen pairs SHA256 mismatch")
    groups = load_pair_groups(
        pairs_path,
        expected_sha256=expected_sha,
        expected_positive_count=1,
        expected_negative_count=5,
        # Chunk-level contract: cho phép nhiều chunk cùng document trong một
        # group (đúng policy mine V5 production, dedup mặc định).
        require_unique_documents=False,
    )
    logger.info("Full grouped start mode=%s groups=%d source=%s", args.mode, len(groups), pairs_path)
    metrics = train_full_grouped(
        groups,
        output_path,
        mode=args.mode,
        seed=seed,
        base_model=str(config["training"]["base_model"]),
        max_length=int(config["training"]["max_length"]),
        tau=args.tau,
        pos_weight=args.pos_weight,
    )
    manifest = {
        "seed": seed,
        "mode": args.mode,
        "pairs": str(pairs_path),
        "pairs_sha256": expected_sha,
        "output": str(output_path),
        "training": metrics,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Full grouped complete mode=%s manifest=%s", args.mode, manifest_path)


if __name__ == "__main__":
    main()
