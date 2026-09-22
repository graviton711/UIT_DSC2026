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
    p.add_argument("--epochs", type=float, default=None,
                   help="e1-full: số epochs (đặt thì bỏ qua --steps, max_steps=-1)")
    p.add_argument("--max-pairs", type=int, default=6000,
                   help="0 = lấy hết train_rest (e1-full)")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--encode-batch", type=int, default=64,
                   help="Batch encode đo lift (21/09: default cũ 16 lết 2h+ "
                   "trên 25k chunk — T4 16GB chịu 64 dư sức ở 1024 tokens)")
    p.add_argument("--model", default="AITeamVN/Vietnamese_Embedding_v2")
    p.add_argument("--out", default="artifacts/e1_report.json")
    p.add_argument("--emb-out", default="artifacts/e1_embeddings.npz")
    p.add_argument("--save-model", default=None,
                   help="e1-full: merge LoRA vào base + save model plain về dir "
                   "này (index-dense load như model thường, không cần code mới). "
                   "None = probe mode, không lưu.")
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
    # Encode theo block 5000 + heartbeat (21/09: job câm 20 phút vì
    # show_progress_bar=False mà không có log nào — đoán mò download/treo).
    model.max_seq_length = max_len
    parts = []
    t0 = time.time()
    for start in range(0, len(texts), 5000):
        block = texts[start:start + 5000]
        emb = model.encode(block, batch_size=batch, normalize_embeddings=True,
                           show_progress_bar=False, convert_to_numpy=True)
        parts.append(np.asarray(emb, dtype=np.float32))
        print(f"encode {min(start + 5000, len(texts))}/{len(texts)} "
              f"({time.time()-t0:.0f}s)", flush=True)
    emb = np.concatenate(parts) if len(parts) > 1 else parts[0]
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
    from sentence_transformers.sentence_transformer.losses import (
        CachedMultipleNegativesRankingLoss,
    )

    chunks, doc_ids = load_chunks_capped(args.chunks_per_doc)
    dev = json.loads(Path("data/legalir/dev_500.json").read_text(encoding="utf-8"))
    gold = {str(k): {str(x) for x in (v["answer"] or [])} for k, v in dev.items()}
    q_ids = sorted(gold)
    q_texts = [dev[q]["question"] for q in q_ids]
    print(f"chunks={len(chunks)} queries={len(q_texts)}", flush=True)

    model = SentenceTransformer(args.model, device="cuda", trust_remote_code=True)
    # Regime production (21/09): serve thật encode chunk ở max_length 1024 —
    # probe cũ đo ở 768 nên lift không transfer 1:1. Query ngắn, 256 đủ.
    base_c = encode(model, chunks, 1024, args.encode_batch)
    base_q = encode(model, q_texts, 256, args.encode_batch)
    report = {"model": args.model, "zero_shot": {
        "window_recall@40": window_recall(doc_ids, base_c, base_q, gold, q_ids, 40),
        "window_recall@5": window_recall(doc_ids, base_c, base_q, gold, q_ids, 5)},
        "steps": args.steps, "lr": args.lr, "max_pairs": args.max_pairs,
        "chunks_per_doc": args.chunks_per_doc}
    print(f"zero-shot: {report['zero_shot']}", flush=True)

    dev_qids = set(gold)
    # Gom HẾT positives train_rest rồi shuffle seed (21/09: bản cũ lấy 6000
    # đầu file — lệch chủ đề nếu file xếp theo thứ tự; full lấy hết nên
    # shuffle là no-op nhưng probe-mode đúng).
    import random as _random
    pool = []
    with Path("artifacts/training_pairs_v5.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if not int(row["label"]):
                continue
            qid = str(row["question_id"])
            if qid in dev_qids:
                continue
            pool.append((qid, str(row["query"]), str(row["passage"])))
    _random.Random(2026).shuffle(pool)
    if args.max_pairs:
        pool = pool[:args.max_pairs]
    seen = set()
    anchors, positives = [], []
    for qid, query, passage in pool:
        if qid in seen:
            continue
        seen.add(qid)
        anchors.append(query)
        positives.append(passage)
    print(f"train pairs: {len(anchors)}", flush=True)

    try:
        # 21/09: KHÔNG dùng model.add_adapter wrapper của ST — transformers
        # 5.0 đổi signature (peft_config kwarg bị reject) trong khi kernel
        # cài transformers unpinned (env drift giữa probe-day và full-day).
        # Dùng peft TRỰC TIẾP lên underlying HF model: API ổn định mọi version.
        from peft import LoraConfig, get_peft_model
        peft_config = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=["query", "key", "value"],
            task_type="FEATURE_EXTRACTION")
        # Gán vào .model (attribute thường mà property auto_model đọc) —
        # 21/09: gán vào .auto_model (property read-only) bị nn.Module nuốt
        # lặng vào _modules, forward vẫn đọc base gốc → train nhầm + crash
        # lúc merge. Lỗi này không báo gì nên phải verify ngoài try.
        model[0].model = get_peft_model(
            model[0].auto_model, peft_config, adapter_name="e1")
        print("LoRA adapter gắn (peft trực tiếp) — chờ verify ngoài try", flush=True)
    except Exception as exc:
        print(f"add_adapter fail ({exc}) → full fine-tune", flush=True)
        if args.save_model:
            raise SystemExit(
                "LỖI: --save-model cần LoRA (merge được) — add_adapter fail, "
                "dừng thay vì lưu model nửa vời") from exc
    # Verify NGOÀI try (21/09: để trong try bị except nuốt thành fail-silent
    # "add_adapter fail → full fine-tune" rồi train sai cả run). Die thẳng.
    if args.save_model:
        _auto = model[0].auto_model
        _active = list(getattr(_auto, "active_adapters", None) or ())
        if "e1" not in _active:
            raise SystemExit(
                f"LỖI: adapter e1 không active (đang: {_active}) — dừng, "
                "không train mù")
        if not hasattr(_auto, "merge_and_unload"):
            raise SystemExit(
                f"LỖI: underlying {type(_auto).__name__} không merge được — dừng")
        print("verify: adapter e1 active + merge handle OK", flush=True)
    # Train/serve nhất quán truncation (21/09: encode cuối đo base_q đặt
    # max_seq_length=256, collator cắt chunk train còn 256 trong khi serve
    # 1024 — chunk train mù nửa sau thành nhiễu nhãn). Serve 1024 ⇒ train 1024.
    # Query ngắn nên không ảnh hưởng. OOM thì hạ --batch (flag có sẵn).
    model.max_seq_length = 1024
    print("train truncation: 1024 tokens (khớp serve)", flush=True)

    model.train()
    ds = Dataset.from_dict({"anchor": anchors, "positive": positives})
    loss = CachedMultipleNegativesRankingLoss(model, mini_batch_size=args.batch)
    bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    if args.epochs:
        train_args = SentenceTransformerTrainingArguments(
            output_dir="artifacts/e1_ckpt", num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.accum,
            learning_rate=args.lr, warmup_ratio=0.1, bf16=bf16, fp16=not bf16,
            logging_steps=50, report_to=[], save_strategy="no", seed=2026)
    else:
        train_args = SentenceTransformerTrainingArguments(
            output_dir="artifacts/e1_ckpt", max_steps=args.steps,
            per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.accum,
            learning_rate=args.lr, warmup_ratio=0.1, bf16=bf16, fp16=not bf16,
            logging_steps=50, report_to=[], save_strategy="no", seed=2026)
    trainer = SentenceTransformerTrainer(model=model, args=train_args, train_dataset=ds, loss=loss)
    trainer.train()
    model.eval()
    print(f"[{time.time()-t0:.0f}s] fine-tune xong", flush=True)

    if args.save_model:
        # Merge LoRA vào base → model plain (index-dense load như model
        # thường qua --override retrieval.dense.model, KHÔNG cần code mới).
        # 21/09 lần 3: `model[0].auto_model = ...merge...` gán vào property
        # read-only bị nn.Module nuốt lặng (giống bug adapter) → save ra
        # layout adapter (e1/ + mất 0_Transformer) → reload crash. Gán .model.
        # Verify reload: encode mẫu trước/sau, lệch > 1e-3 là die.
        from sentence_transformers import SentenceTransformer as _ST
        probe_texts = (anchors[:10] + positives[:10])[:20]
        before = np.asarray(model.encode(
            probe_texts, batch_size=8, normalize_embeddings=True,
            show_progress_bar=False, convert_to_numpy=True), dtype=np.float32)
        model[0].model = model[0].auto_model.merge_and_unload()
        if "peft" in type(model[0].auto_model).__module__:
            raise SystemExit(
                "LỖI: merge không nhả peft wrapper "
                f"({type(model[0].auto_model).__name__}) — gán rơi vào void, dừng")
        out_dir = Path(args.save_model)
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(out_dir))
        (out_dir / "adapter_info.json").write_text(json.dumps({
            "base_model": args.model, "merged": True, "epochs": args.epochs,
            "steps": args.steps, "lr": args.lr,
        }, indent=2), encoding="utf-8")
        reloaded = _ST(str(out_dir), device="cpu", trust_remote_code=True)
        after = np.asarray(reloaded.encode(
            probe_texts, batch_size=8, normalize_embeddings=True,
            show_progress_bar=False, convert_to_numpy=True), dtype=np.float32)
        drift = float(np.abs(before - after).max())
        print(f"merge-save-verify: drift={drift:.2e} (ngưỡng 1e-3)", flush=True)
        if drift > 1e-3:
            raise SystemExit(f"LỖI: model merged lệch {drift:.2e} — không push rác")
        del reloaded, trainer
        import gc
        gc.collect()
        print(f"model merged → {out_dir}", flush=True)

    ft_c = encode(model, chunks, 1024, args.encode_batch)
    ft_q = encode(model, q_texts, 256, args.encode_batch)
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
