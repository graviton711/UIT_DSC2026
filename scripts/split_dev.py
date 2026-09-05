"""Tách dev set từ train.json — protocol seed 2026.

random.Random(seed).shuffle(keys) → dev_{dev_size}.json (production: 500),
phần còn lại = train_rest.json (dùng cho mine-negatives — loại dev khỏi
training, chống leak).

Đã verify: shuffle này tái lập chính xác dev_500.json hiện tại của team
(0 câu lệch) — mọi số benchmark giữ nguyên.

Chạy: uv run python scripts/split_dev.py [--seed 2026] [--dev-size 500]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dev-size", type=int, default=500)
    parser.add_argument("--train", default="data/legalir/train.json")
    args = parser.parse_args()

    source = ROOT / args.train
    data = json.loads(source.read_text(encoding="utf-8"))
    keys = list(data.keys())
    random.Random(args.seed).shuffle(keys)

    dev_ids = keys[: args.dev_size]
    rest_ids = keys[args.dev_size :]
    dev_path = source.parent / f"dev_{args.dev_size}.json"
    rest_path = source.parent / "train_rest.json"
    dev_path.write_text(
        json.dumps({key: data[key] for key in dev_ids}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    rest_path.write_text(
        json.dumps({key: data[key] for key in rest_ids}, ensure_ascii=False),
        encoding="utf-8",
    )
    try:
        dev_label = str(dev_path.relative_to(ROOT))
        rest_label = str(rest_path.relative_to(ROOT))
    except ValueError:  # source ngoài project — in absolute path
        dev_label, rest_label = str(dev_path), str(rest_path)
    print(
        json.dumps(
            {
                "seed": args.seed,
                "dev_size": len(dev_ids),
                "train_rest_size": len(rest_ids),
                "dev": dev_label,
                "train_rest": rest_label,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
