"""v10c — rewrite pairs v6: pos giữ nguyên, neg thay bằng blocker chunks.

Blocker = non-gold doc có doc_rank TỐT HƠN (nhỏ hơn) rank của ÍT NHẤT 1 gold
(union — multi-gold được nhiều blocker hơn). Mỗi blocker lấy top-N chunk theo
chunk_rank_in_doc; cap tổng neg/câu. Câu không có blocker → giữ negs v6
(fallback, log đếm). Không thêm question_id mới (train guard leak + eval
split không đổi). Không mine mới — đọc pairs v6 + candidates có sẵn.

Chạy trên kernel CPU (candidates 3.7GB — cấm push local):
    build-v10c-pairs --pairs artifacts/training_pairs_v6.jsonl \\
        --candidates artifacts/candidates_top40.jsonl \\
        --out artifacts/training_pairs_v10c.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", default="artifacts/training_pairs_v6.jsonl")
    p.add_argument("--candidates", default="artifacts/candidates_top40.jsonl")
    p.add_argument("--out", default="artifacts/training_pairs_v10c.jsonl")
    p.add_argument("--blocker-docs", type=int, default=5,
                   help="Số blocker docs tối đa/câu (xếp theo doc_rank)")
    p.add_argument("--chunks-per-doc", type=int, default=3,
                   help="Số chunk đầu/doc blocker theo chunk_rank_in_doc")
    p.add_argument("--neg-cap", type=int, default=15,
                   help="Tổng neg tối đa/câu (= count cũ để khỏi lệch scale loss)")
    return p.parse_args()


def _blocker_neg_rows(
    query: str,
    qid: str,
    doc_ranks: dict[str, int],
    gold_ids: set[str],
    chunks_by_doc: dict[str, list[dict[str, Any]]],
    blocker_docs: int,
    chunks_per_doc: int,
    neg_cap: int,
) -> list[dict[str, Any]] | None:
    """Neg rows từ blocker docs — None nếu câu không có blocker (fallback).

    doc_rank nhỏ = hạng tốt. Blocker = non-gold có rank < rank gold TỆ NHẤT
    (tức đứng trên ít nhất 1 gold — union cho multi-gold).
    """
    if blocker_docs < 1 or chunks_per_doc < 1 or neg_cap < 1:
        raise ValueError(
            f"caps phải >= 1 (blocker_docs={blocker_docs}, "
            f"chunks_per_doc={chunks_per_doc}, neg_cap={neg_cap})")
    gold_ranks = [doc_ranks[g] for g in gold_ids if g in doc_ranks]
    if not gold_ranks:
        return None
    worst_gold = max(gold_ranks)
    blockers = sorted(
        (d for d, r in doc_ranks.items() if d not in gold_ids and r < worst_gold),
        key=lambda d: doc_ranks[d],
    )[:blocker_docs]
    if not blockers:
        return None
    rows: list[dict[str, Any]] = []
    for doc in blockers:
        chunks = sorted(
            chunks_by_doc.get(doc, []),
            key=lambda c: int(c.get("chunk_rank_in_doc", 999)),
        )[:chunks_per_doc]
        for chunk in chunks:
            score = float(chunk.get("sparse_score", 0.0))
            if not score > 0:
                raise ValueError(
                    f"blocker chunk score không dương ({qid}/{doc}) — "
                    "neg 0-score lọt nhầm nhóm random dưới caps, die rõ"
                )
            rows.append({
                "question_id": qid,
                "document_id": doc,
                "passage": str(chunk.get("chunk_text", "")),
                "label": 0,
                "retrieval_score": score,
                "query": query,
            })
            if len(rows) >= neg_cap:
                return rows
    return rows


def build_v10c_rows(
    pairs_rows: list[dict[str, Any]],
    record: dict[str, Any] | None,
    blocker_docs: int = 5,
    chunks_per_doc: int = 3,
    neg_cap: int = 15,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Gom 1 câu pairs → rows v10c (pure, unit-test được).

    Pos copy NGUYÊN (kết hợp --pos-per-doc 1 tại train cho đúng positives v9).
    Neg thay bằng blocker; fallback giữ negs gốc khi không có blocker.
    `record` None (câu vắng trong candidates) → fallback toàn bộ.
    """
    if not pairs_rows:
        raise ValueError("group câu rỗng — file pairs hỏng?")
    qid = str(pairs_rows[0]["question_id"])
    query = str(pairs_rows[0]["query"])
    pos = [dict(r) for r in pairs_rows if int(r["label"])]
    if not pos:
        raise ValueError(f"câu {qid} mất hết pos — train listwise không định nghĩa")
    old_neg = [r for r in pairs_rows if not int(r["label"])]
    stats = {"pos": len(pos), "neg_new": 0, "neg_fallback": 0, "blocker_docs": 0}
    if record is not None:
        doc_ranks = {str(d["document_id"]): int(d["doc_rank"]) for d in record.get("docs", [])}
        # Gold = doc của pos rows (gold-membership thật từ pairs — KHÔNG giao
        # với candidates: gold ngoài window vẫn là gold, chỉ không có rank).
        gold_ids = {str(r.get("document_id")) for r in pos}
        chunks_by_doc: dict[str, list[dict[str, Any]]] = {}
        for cand in record.get("candidates", []):
            chunks_by_doc.setdefault(str(cand["document_id"]), []).append(cand)
        new_neg = _blocker_neg_rows(
            query, qid, doc_ranks, gold_ids, chunks_by_doc,
            blocker_docs, chunks_per_doc, neg_cap,
        )
        if new_neg:
            stats["neg_new"] = len(new_neg)
            stats["blocker_docs"] = len({r["document_id"] for r in new_neg})
            return pos + new_neg, stats
    stats["neg_fallback"] = len(old_neg)
    return pos + [dict(r) for r in old_neg], stats


def main() -> None:
    args = parse_args()
    t0 = time.time()
    # Pairs v6 (359MB) gom theo câu — resident RAM; candidates (3.7GB) stream
    # từng record để RAM không nổ trên kernel CPU.
    by_qid: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    with Path(args.pairs).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = str(row["question_id"])
            if qid not in by_qid:
                by_qid[qid] = []
                order.append(qid)
            by_qid[qid].append(row)
    print(f"pairs: {len(order)} câu", flush=True)
    done: set[str] = set()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total = {"questions": 0, "with_blockers": 0, "fallback": 0,
             "pos": 0, "neg_new": 0, "neg_fallback": 0}
    with out_path.open("w", encoding="utf-8") as out:
        def flush_group(qid: str, record: dict[str, Any] | None) -> None:
            rows, stats = build_v10c_rows(
                by_qid[qid], record, args.blocker_docs,
                args.chunks_per_doc, args.neg_cap,
            )
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            total["questions"] += 1
            total["pos"] += stats["pos"]
            total["neg_new"] += stats["neg_new"]
            total["neg_fallback"] += stats["neg_fallback"]
            if stats["neg_new"]:
                total["with_blockers"] += 1
            else:
                total["fallback"] += 1
            done.add(qid)

        with Path(args.candidates).open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                record = json.loads(line)
                qid = str(record["question_id"])
                if qid in by_qid and qid not in done:
                    flush_group(qid, record)
        for qid in order:
            if qid not in done:
                flush_group(qid, None)  # câu vắng trong candidates → fallback
    assert total["questions"] == len(order), "rơi câu — bug join!"
    print(f"XONG {time.time()-t0:.0f}s: {total}", flush=True)


if __name__ == "__main__":
    main()
