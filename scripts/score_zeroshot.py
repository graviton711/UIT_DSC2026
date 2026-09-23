"""Score top-40 candidates with stock zero-shot bge-reranker-v2-m3 — GPU step.

Chạy trên KERNEL GPU T4 (step `score-zeroshot`):
    python scripts/score_zeroshot.py --config configs/production.yaml

Đọc từ config:
    training.base_model    — stock HF model (BAAI/bge-reranker-v2-m3)
    reranker.batch_size    — batch size (mặc định 16)
    reranker.max_length    — max token length (mặc định 2048)
    data.dev_questions     — dev labels cho Recall@40 reranked (optional)

Output:
    artifacts/reranker_scores.jsonl  — per question: reranker scores
    + Recall@40 reranked + confusion rate logged
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legal.utils.config import load_config, project_path
from legal.utils.logging import get_logger, log_progress, setup_logging


def _flatten_overrides(values) -> list[str]:
    flat: list[str] = []
    for item in values or []:
        if isinstance(item, (list, tuple)):
            flat.extend(str(value) for value in item)
        else:
            flat.append(str(item))
    return flat


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/production.yaml")
    parser.add_argument("--out", default="artifacts/reranker_scores.jsonl")
    parser.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    setup_logging()
    logger = get_logger("score-zeroshot")

    config = load_config(ROOT / args.config, _flatten_overrides(args.override))

    # Đọc từ config
    model_name = config.get("training", {}).get("base_model", "BAAI/bge-reranker-v2-m3")
    batch_size = int(config.get("reranker", {}).get("batch_size", 16))
    max_length = int(config.get("reranker", {}).get("max_length", 2048))
    dev_questions_path = config.get("data", {}).get("dev_questions")

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    model_started = time.perf_counter()
    logger.info(
        "Zero-shot reranker init: model=%s, batch_size=%d, max_length=%d",
        model_name,
        batch_size,
        max_length,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    load_kwargs: dict = {}
    if torch.cuda.is_available():
        load_kwargs["torch_dtype"] = torch.float16
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, trust_remote_code=True, **load_kwargs
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Zero-shot weights materialized; move model -> %s", device)
    model.to(device)
    # T4×2: dùng DataParallel — split batch 1 GPU → ~1.7× throughput.
    # Trên kernel không GPU hoặc 1 GPU, DataParallel là no-op (device_count()<=1).
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        logger.info("DataParallel trên %d GPUs", torch.cuda.device_count())
        model = torch.nn.DataParallel(model)
    model.eval()
    logger.info(
        "Zero-shot reranker ready sau %.1fs: device=%s, batch_size=%d, max_length=%d",
        time.perf_counter() - model_started,
        device,
        batch_size,
        max_length,
    )

    # Load candidates
    cand_path = ROOT / "artifacts/candidates_top40.jsonl"
    records = []
    with cand_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    logger.info("Loaded %d questions từ %s", len(records), cand_path)

    # Load dev labels nếu có
    relevant_sets: dict[str, set[str]] | None = None
    if dev_questions_path:
        from legal.utils.data import load_questions
        dev_questions = load_questions(ROOT / project_path(config, dev_questions_path), require_labels=True)
        relevant_sets = {q.question_id: set(q.positive_document_ids) for q in dev_questions}
        logger.info("Dev labels loaded: %d questions", len(relevant_sets))

    # Score
    def score_batch(query: str, passages: list[str]) -> np.ndarray:
        scores: list[float] = []
        for start in range(0, len(passages), batch_size):
            batch = passages[start:start + batch_size]
            queries = [query] * len(batch)
            encoded = tokenizer(
                queries, batch, padding=True, truncation=True,
                max_length=max_length, return_tensors="pt",
            ).to(device)
            with torch.inference_mode():
                out = model(**encoded)
                # DataParallel trả SequenceClassifierOutput gộp trên batch dim
                raw = out.logits.float().cpu().float().numpy()
                # out.logits shape (batch, 1) → reshape
                logits = raw.reshape(-1)
            scores.extend(_sigmoid(logits).tolist())
        return np.asarray(scores, dtype=np.float32)

    out_records: list[dict] = []
    recall_hits = 0
    total_confused = 0
    total_pos_scores: list[float] = []
    started = time.perf_counter()

    for qi, rec in enumerate(records, start=1):
        query = rec["query"]
        candidates = rec["candidates"]
        passages = [c["chunk_text"] for c in candidates]
        reranker_scores = score_batch(query, passages)

        # Confusion + Recall
        pos_doc_ids = set()
        if relevant_sets and rec["question_id"] in relevant_sets:
            pos_doc_ids = relevant_sets[rec["question_id"]]

        pos_scores = []
        neg_scores = []
        doc_rerank: dict[str, float] = {}
        for ci, c in enumerate(candidates):
            rscore = float(reranker_scores[ci])
            c["reranker_score"] = rscore
            if c["document_id"] in pos_doc_ids:
                pos_scores.append(rscore)
            else:
                neg_scores.append(rscore)
            did = c["document_id"]
            if did not in doc_rerank or rscore > doc_rerank[did]:
                doc_rerank[did] = rscore

        if pos_scores:
            max_pos = max(pos_scores)
            total_pos_scores.append(max_pos)
            if any(ns > max_pos for ns in neg_scores):
                total_confused += 1

        if relevant_sets and rec["question_id"] in relevant_sets:
            top40_docs = sorted(doc_rerank, key=doc_rerank.get, reverse=True)[:40]
            if pos_doc_ids & set(top40_docs):
                recall_hits += 1

        out_records.append({
            "question_id": rec["question_id"],
            "query": query,
            "scores": [c["reranker_score"] for c in candidates],
        })

        if qi == 1 or qi % 10 == 0 or qi == len(records):
            log_progress(
                logger,
                "zero-shot scoring",
                qi,
                len(records),
                started,
                extra=f"question_id={rec['question_id']}, passages={len(passages)}",
            )

    n = len(records)
    confusion_rate = 100.0 * total_confused / n if n else 0.0
    avg_pos = float(np.mean(total_pos_scores)) if total_pos_scores else 0.0
    logger.info("Confusion rate: %d/%d = %.1f%%", total_confused, n, confusion_rate)
    logger.info("Avg max positive score: %.4f", avg_pos)
    if relevant_sets:
        recall_pct = 100.0 * recall_hits / n if n else 0.0
        logger.info("Recall@40 (reranked): %d/%d = %.1f%%", recall_hits, n, recall_pct)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in out_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    logger.info("Đã ghi %d questions → %s", len(out_records), out_path)


if __name__ == "__main__":
    main()
