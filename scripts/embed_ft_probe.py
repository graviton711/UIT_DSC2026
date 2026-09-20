"""e1 — probe fine-tune bi-encoder in-domain trên kernel (T4).

Câu hỏi: fine-tune AITeamVN/Vietnamese_Embedding_v2 trên pairs có nhãn có nâng
trần truy hồi (window_recall@40/@5 trên dev, metric BTC-correct) không?
Protocol capped (3 chunk đầu/doc) — fair giữa zero-shot và fine-tuned.
Output: artifacts/e1_report.json + artifacts/e1_embeddings.npz.
"""
from __future__ import annotations

import argparse
import json
import os as _os
import time
from pathlib import Path

import numpy as np

# Chặn tqdm "Loading weights" khi load model trực tiếp (script độc lập, không
# qua legal.rerank — vụ spam log e1 20/09). Trên kernel, ENV từ kaggle_runtime
# bootstrap đã phủ; đây là phòng thủ cho chạy local.
_os.environ.setdefault("TRANSFORMERS_TQDM_DISABLE", "1")
_os.environ.setdefault("TQDM_DISABLE", "1")
_os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--chunks-per-doc", type=int, default=3)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--max-pairs", type=int, default=6000)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--model", default="AITeamVN/Vietnamese_Embedding_v2")
    p.add_argument("--out", default="artifacts/e1_report.json")
    p.add_argument("--emb-out", default="artifacts/e1_embeddings.npz")
    return p.parse_args()


def load_chunks_capped(cpd: int) -> tuple[list[str], list[str]]:
    paths = sorted(Path("artifacts/dense_cache").glob("chunks_*.jsonl"))
    if not paths:
        raise FileNotFoundError("artifacts/dense_cache/chunks_*.jsonl — cần mount out-index")
    print(f"chunk cache: {paths[0]} (có {len(paths)} file)", flush=True)
    texts, doc_ids, seen = [], [], {}
    with paths[0].open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            d = str(row["doc_id"])
            seen[d] = seen.get(d, 0) + 1
            if seen[d] <= cpd:
                texts.append(f"{row.get('title', '')}\n{row.get('content', '')}".strip())
                doc_ids.append(d)
    return texts, doc_ids


def encode(model, texts, max_len: int, batch: int) -> np.ndarray:
    model.max_seq_length = max_len
    emb = model.encode(texts, batch_size=batch, normalize_embeddings=True,
                       show_progress_bar=False, convert_to_numpy=True)
    emb = np.asarray(emb, dtype=np.float32)
    n = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.maximum(n, 1e-12)


def window_recall(doc_ids, chunk_emb, q_emb, gold_by_q, q_order, k):
    """Recall@k mức doc, mẫu số = mọi gold. `q_order` PHẢI khớp thứ tự q_emb."""
    idx: dict[str, list[int]] = {}
    for i, d in enumerate(doc_ids):
        idx.setdefault(d, []).append(i)
    sims = q_emb @ chunk_emb.T
    tot = 0.0
    for i, q in enumerate(q_order):
        gold = gold_by_q[q]
        best = {d: float(sims[i, ii].max()) for d, ii in idx.items()}
        top = {d for d, _ in sorted(best.items(), key=lambda kv: -kv[1])[:k]}
        tot += len(gold & top) / len(gold) if gold else 0.0
    return tot / len(q_order)


def main() -> None:
    args = parse_args()
    t0 = time.time()
    import torch
    from datasets import Dataset
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.losses import CachedMultipleNegativesRankingLoss

    chunks, doc_ids = load_chunks_capped(args.chunks_per_doc)
    dev = json.loads(Path("data/legalir/dev_500.json").read_text(encoding="utf-8"))
    gold = {str(k): {str(x) for x in (v["answer"] or [])} for k, v in dev.items()}
    q_ids = sorted(gold)
    q_texts = [dev[q]["question"] for q in q_ids]
    print(f"chunks={len(chunks)} queries={len(q_texts)}", flush=True)

    model = SentenceTransformer(args.model, device="cuda", trust_remote_code=True)
    base_c = encode(model, chunks, 768, 16)
    base_q = encode(model, q_texts, 256, 32)
    report = {"model": args.model, "zero_shot": {
        "window_recall@40": window_recall(doc_ids, base_c, base_q, gold, q_ids, 40),
        "window_recall@5": window_recall(doc_ids, base_c, base_q, gold, q_ids, 5)},
        "steps": args.steps, "lr": args.lr, "max_pairs": args.max_pairs,
        "chunks_per_doc": args.chunks_per_doc}
    print(f"zero-shot: {report['zero_shot']}", flush=True)

    dev_qids = set(gold)
    anchors, positives, seen = [], [], set()
    with Path("artifacts/training_pairs_v5.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if not int(row["label"]):
                continue
            qid = str(row["question_id"])
            if qid in dev_qids or qid in seen:
                continue
            seen.add(qid)
            anchors.append(str(row["query"]))
            positives.append(str(row["passage"]))
            if len(anchors) >= args.max_pairs:
                break
    print(f"train pairs: {len(anchors)}", flush=True)

    try:
        from peft import LoraConfig
        model.add_adapter("e1", peft_config=LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=["query", "key", "value"],
            task_type="FEATURE_EXTRACTION"))
        model.set_adapter("e1")
        print("LoRA adapter bật", flush=True)
    except Exception as exc:  # noqa: BLE001 — T4 16GB đủ full fine-tune
        print(f"add_adapter fail ({exc}) → full fine-tune", flush=True)

    model.train()
    ds = Dataset.from_dict({"anchor": anchors, "positive": positives})
    loss = CachedMultipleNegativesRankingLoss(model, mini_batch_size=args.batch)
    bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    train_args = SentenceTransformerTrainingArguments(
        output_dir="artifacts/e1_ckpt", max_steps=args.steps,
        per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.accum,
        learning_rate=args.lr, warmup_ratio=0.1, bf16=bf16, fp16=not bf16,
        logging_steps=50, report_to=[], save_strategy="no", seed=2026)
    trainer = SentenceTransformerTrainer(model=model, args=train_args, train_dataset=ds, loss=loss)
    trainer.train()
    model.eval()
    print(f"[{time.time()-t0:.0f}s] fine-tune xong", flush=True)

    ft_c = encode(model, chunks, 768, 16)
    ft_q = encode(model, q_texts, 256, 32)
    report["fine_tuned"] = {
        "window_recall@40": window_recall(doc_ids, ft_c, ft_q, gold, q_ids, 40),
        "window_recall@5": window_recall(doc_ids, ft_c, ft_q, gold, q_ids, 5)}
    report["lift@40"] = report["fine_tuned"]["window_recall@40"] - report["zero_shot"]["window_recall@40"]
    report["lift@5"] = report["fine_tuned"]["window_recall@5"] - report["zero_shot"]["window_recall@5"]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(args.emb_out, chunks=ft_c, doc_ids=np.asarray(doc_ids),
                        queries=ft_q, q_ids=np.asarray(q_ids))
    print(json.dumps(report, indent=2), flush=True)
    print(f"tổng {time.time()-t0:.0f}s — report → {args.out}", flush=True)


if __name__ == "__main__":
    main()
