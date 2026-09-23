"""Sample frozen D1-C smoke mini (497 queries) từ frozen production.

Deterministic (seed 2026), streaming 2 passes, giữ nguyên bytes từng record
và thứ tự gốc. Không load passages toàn corpus vào RAM.

In thêm bảng đại diện mini-vs-full: passages/query, độ dài passages,
tỷ lệ gold ngoài window (ineligible baseline).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_records(path: Path):
    """Yield (line_no, raw_line, record) — chỉ giữ 1 dòng trong RAM."""
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            yield line_no, line, json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=(
        "artifacts/experiments/d2_full_d1c_lce/run_kaggle/retrieval/"
        "train_candidates/candidates.jsonl"))
    parser.add_argument("--out", default=(
        "artifacts/experiments/d2_full_d1c_lce/smoke_d1c_497/"
        "candidates_mini497.jsonl"))
    parser.add_argument("--manifest", default=(
        "artifacts/experiments/d2_full_d1c_lce/smoke_d1c_497/"
        "mini_manifest.json"))
    parser.add_argument("--n", type=int, default=497)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--train-json", default="data/legalir/train.json")
    args = parser.parse_args()

    source = ROOT / args.source
    out_path = ROOT / args.out
    manifest_path = ROOT / args.manifest
    if out_path.exists():
        raise FileExistsError(f"Mini output đã tồn tại, không ghi đè: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Pass 1: chỉ thu thập question_id (không giữ passages).
    qids: list[str] = []
    with source.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                qids.append(str(json.loads(line).get("question_id", "")))
    if len(set(qids)) != len(qids):
        raise ValueError("Frozen source có query_id trùng")
    if args.n > len(qids):
        raise ValueError(f"Xin {args.n} queries nhưng source chỉ có {len(qids)}")
    rng = random.Random(args.seed)
    picked = sorted(rng.sample(range(len(qids)), args.n))
    picked_qids = [qids[i] for i in picked]
    assert len(set(picked_qids)) == args.n

    # Pass 2: chép nguyên bytes các dòng được chọn, giữ thứ tự gốc.
    picked_set = set(picked)
    written = 0
    with source.open("r", encoding="utf-8") as fin, \
            out_path.open("w", encoding="utf-8") as fout:
        for position, line in enumerate(fin):
            if not line.strip():
                continue
            if position in picked_set:
                if not line.endswith("\n"):
                    line += "\n"
                fout.write(line)
                written += 1
    if written != args.n:
        raise AssertionError(f"Ghi {written} != {args.n} queries đã chọn")

    source_sha = sha256_file(source)
    mini_sha = sha256_file(out_path)
    manifest = {
        "seed": args.seed,
        "n_queries": args.n,
        "source": args.source,
        "source_sha256": source_sha,
        "source_queries": len(qids),
        "mini_path": args.out,
        "mini_sha256": mini_sha,
        "mini_bytes": out_path.stat().st_size,
        "query_ids": picked_qids,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                             encoding="utf-8")
    print(f"mini: {written}/{len(qids)} queries, sha256={mini_sha[:16]}...")

    # Đối chiếu đại diện mini-vs-full (streaming, không giữ passages).
    train = json.loads((ROOT / args.train_json).read_text(encoding="utf-8"))
    golds = {qid: [str(v) for v in rec.get("answer", [])]
             for qid, rec in train.items()}

    def _stats(path: Path) -> dict:
        sizes: list[int] = []
        text_lens: list[int] = []
        ineligible = 0
        total = 0
        for _, _line, rec in iter_records(path):
            qid = str(rec.get("question_id", ""))
            cands = rec.get("candidates") or []
            sizes.append(len(cands))
            text_lens.append(sum(len(c.get("chunk_text", "")) for c in cands))
            docs = {str(d.get("document_id", "")) for d in rec.get("docs") or []}
            if not any(g in docs for g in golds.get(qid, [])):
                ineligible += 1
            total += 1
        sizes.sort()
        text_lens.sort()
        pct = lambda rows, p: rows[min(len(rows) - 1, int(len(rows) * p))]
        return {"n": total, "chunks_p50": pct(sizes, 0.5),
                "chunks_max": sizes[-1], "text_p50": pct(text_lens, 0.5),
                "text_p95": pct(text_lens, 0.95),
                "ineligible": ineligible,
                "ineligible_rate": round(ineligible / max(total, 1), 4)}

    full, mini = _stats(source), _stats(out_path)
    print(f"full: {full}")
    print(f"mini: {mini}")


if __name__ == "__main__":
    main()
