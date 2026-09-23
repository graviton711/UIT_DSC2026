"""Kaggle-side eval: score 3 frozen checkpoints on the same dev500 candidates + compare.

Run dir layout (run_kaggle):
  retrieval/dev500_candidates/candidates.jsonl
  grouped_bce_v5/final, grouped_lce_v5/final, grouped_lce_d1c/final
Outputs:
  comparison/eval_bce.json, eval_lce.json, eval_d1c.json, paired_metrics.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _run_eval(config: str, candidates: str, checkpoint: str, out: str) -> None:
    cmd = [
        sys.executable, str(ROOT / "scripts" / "eval_frozen.py"),
        "--config", config,
        "--candidates", candidates,
        "--out", out,
        "--override", f"reranker.model_path={checkpoint}",
    ]
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise SystemExit(f"eval_frozen failed for {checkpoint} (exit {result.returncode})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/exp_d2_full_d1c_lce.yaml")
    parser.add_argument("--run-dir", default="artifacts/experiments/d2_full_d1c_lce/run_kaggle")
    args = parser.parse_args()

    run_dir = ROOT / args.run_dir
    candidates = run_dir / "retrieval" / "dev500_candidates" / "candidates.jsonl"
    if not candidates.is_file():
        raise FileNotFoundError(f"Frozen dev candidates thiếu: {candidates}")
    pairs = [
        ("grouped_bce_v5", "eval_bce.json"),
        ("grouped_lce_v5", "eval_lce.json"),
        ("grouped_lce_d1c", "eval_d1c.json"),
    ]
    outs: dict[str, str] = {}
    for arm, fname in pairs:
        ckpt = run_dir / arm / "final"
        if not (ckpt / "adapter_config.json").is_file():
            raise FileNotFoundError(f"Checkpoint thiếu: {ckpt}")
        out = run_dir / "comparison" / fname
        out.parent.mkdir(parents=True, exist_ok=True)
        _run_eval(args.config, str(candidates.relative_to(ROOT)), str((ckpt).relative_to(ROOT)) if ckpt.is_absolute() else str(ckpt), str(out.relative_to(ROOT)))
        outs[arm] = str(out)
    compare_cmd = [
        sys.executable, str(ROOT / "scripts" / "compare_full.py"),
        "--bce", outs["grouped_bce_v5"],
        "--lce", outs["grouped_lce_v5"],
        "--lce-d1c", outs["grouped_lce_d1c"],
        "--out-dir", str((run_dir / "comparison").relative_to(ROOT)),
    ]
    result = subprocess.run(compare_cmd, check=False)
    if result.returncode != 0:
        raise SystemExit(f"compare_full failed (exit {result.returncode})")
    print(json.dumps({"comparison_dir": str(run_dir / "comparison")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
