"""Train an isolated grouped-LCE reranker from a mined pair manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legal.training.grouped_reranker import (
    load_pair_groups,
    sha256_file,
    train_variable_grouped_lce,
)
from legal.utils.config import load_config, project_path, require_seed
from legal.utils.logging import get_logger, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/production.yaml")
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--tau", type=float, default=1.0)
    args = parser.parse_args()

    setup_logging()
    logger = get_logger("grouped-lce")
    config = load_config(ROOT / args.config)
    seed = require_seed(config)
    pairs_path = project_path(config, args.pairs)
    output_path = project_path(config, args.output)
    manifest_path = project_path(config, args.manifest)
    if output_path.exists():
        raise FileExistsError(
            f"Challenger output đã tồn tại, không ghi đè: {output_path}"
        )
    groups = load_pair_groups(pairs_path)
    logger.info(
        "Grouped LCE start: groups=%d pairs=%d source=%s",
        len(groups),
        sum(len(group.rows) for group in groups),
        pairs_path,
    )
    metrics = train_variable_grouped_lce(
        groups,
        output_path,
        seed=seed,
        base_model=str(config["training"]["base_model"]),
        max_length=int(config["training"]["max_length"]),
        tau=args.tau,
    )
    manifest = {
        "seed": seed,
        "objective": "grouped_lce_multi_positive",
        "tau": args.tau,
        "pairs": str(pairs_path),
        "pairs_sha256": sha256_file(pairs_path),
        "output": str(output_path),
        "training": metrics,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("Grouped LCE complete: %s", manifest_path)


if __name__ == "__main__":
    main()
