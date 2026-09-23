"""Compare three frozen eval reports on the same dev500 candidates.

Inputs: three eval_frozen.py outputs (BCE-V5, LCE-V5, LCE-D1C).
Outputs: paired_metrics.json, rescued/regressed, gold-rank distributions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bce", required=True)
    parser.add_argument("--lce", required=True)
    parser.add_argument("--lce-d1c", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    bce, lce, d1c = _load(Path(args.bce)), _load(Path(args.lce)), _load(Path(args.lce_d1c))
    if set(bce["per_query"]) != set(lce["per_query"]) or set(bce["per_query"]) != set(d1c["per_query"]):
        raise ValueError("Eval query population mismatch — phải cùng frozen dev500 candidates")
    qids = sorted(bce["per_query"])
    rows = {}
    for qid in qids:
        rows[qid] = {
            "bce_gold_rank": bce["per_query"][qid]["gold_rank"],
            "lce_gold_rank": lce["per_query"][qid]["gold_rank"],
            "lce_d1c_gold_rank": d1c["per_query"][qid]["gold_rank"],
            "bce_correct_at_5": bce["per_query"][qid]["gold_rank"] is not None and bce["per_query"][qid]["gold_rank"] <= 5,
            "lce_correct_at_5": lce["per_query"][qid]["gold_rank"] is not None and lce["per_query"][qid]["gold_rank"] <= 5,
            "lce_d1c_correct_at_5": d1c["per_query"][qid]["gold_rank"] is not None and d1c["per_query"][qid]["gold_rank"] <= 5,
        }
    def rescued_lost(a: str, b: str) -> dict:
        rescued = sorted(q for q in qids if not rows[q][a] and rows[q][b])
        lost = sorted(q for q in qids if rows[q][a] and not rows[q][b])
        return {"rescued": rescued, "lost": lost, "n_rescued": len(rescued), "n_lost": len(lost)}

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "bce_metrics": bce["metrics"],
        "lce_metrics": lce["metrics"],
        "lce_d1c_metrics": d1c["metrics"],
        "delta_lce_minus_bce_recall": lce["metrics"]["recall"] - bce["metrics"]["recall"],
        "delta_lce_minus_bce_precision": lce["metrics"]["precision"] - bce["metrics"]["precision"],
        "delta_d1c_minus_lce_recall": d1c["metrics"]["recall"] - lce["metrics"]["recall"],
        "delta_d1c_minus_lce_precision": d1c["metrics"]["precision"] - lce["metrics"]["precision"],
        "lce_vs_bce": rescued_lost("bce_correct_at_5", "lce_correct_at_5"),
        "d1c_vs_lce": rescued_lost("lce_correct_at_5", "lce_d1c_correct_at_5"),
        "d1c_vs_bce": rescued_lost("bce_correct_at_5", "lce_d1c_correct_at_5"),
        "per_query": rows,
    }
    (out / "paired_metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out / "paired_metrics.json"), **{k: v for k, v in report.items() if k != "per_query"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
