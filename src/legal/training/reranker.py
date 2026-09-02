from __future__ import annotations

import copy
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from legal.retrieval.evaluation import evaluate_rankings
from legal.retrieval.ranking import HybridRanker
from legal.retrieval.rerank import FEATURE_NAMES, pair_features
from legal.utils.config import project_path
from legal.utils.models import Document, Question

from .pairs import mine_training_pairs

logger = logging.getLogger("legal.training.reranker")


def _cap_pairs_per_question(
    rows: list[dict[str, Any]],
    pos_per_question: int | None,
    neg_hard_per_question: int | None,
    neg_random_per_question: int | None,
) -> list[dict[str, Any]]:
    """Giữ tối đa P positive + H hard negative + R random negative mỗi câu.

    Duy trì 100% coverage câu thay vì cắt ngang file (`--max-train-samples`).
    Positives giữ theo thứ tự sparse rank (file đã sort desc). Hard negatives
    mỗi câu được sort theo `retrieval_score` DESC rồi giữ H đầu — lấy 5 hard
    cạnh tranh nhất (thứ tự gốc trong file là random sample từ window, KHÔNG
    phản ánh độ khó). Hard/random phân nhóm theo `retrieval_score`: score > 0
    = hard (liên quan vừa phải), score == 0 = random (không liên quan hoàn
    toàn). Thứ tự rows xuất ra không quan trọng (Trainer shuffle).
    """
    if pos_per_question is None and neg_hard_per_question is None and neg_random_per_question is None:
        return rows
    by_question: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_question.setdefault(row["question_id"], []).append(row)
    kept: list[dict[str, Any]] = []
    for group in by_question.values():
        positives = [row for row in group if int(row["label"])]
        hard = [row for row in group if not int(row["label"]) and row.get("retrieval_score", 0.0) > 0]
        random_neg = [row for row in group if not int(row["label"]) and row.get("retrieval_score", 0.0) == 0]
        if pos_per_question is not None:
            kept.extend(positives[:pos_per_question])
        if neg_hard_per_question is not None:
            hard.sort(key=lambda row: row.get("retrieval_score", 0.0), reverse=True)
            kept.extend(hard[:neg_hard_per_question])
        if neg_random_per_question is not None:
            kept.extend(random_neg[:neg_random_per_question])
    return kept


def train_feature_reranker(
    config: dict[str, Any],
    documents: list[Document],
    questions: list[Question],
    output_path: str | Path,
    negatives_per_query: int = 12,
) -> dict[str, Any]:
    records = mine_training_pairs(
        config,
        documents,
        questions,
        negatives_per_query=negatives_per_query,
        random_negatives=2,
    )
    by_id = {document.document_id: document for document in documents}
    features = np.vstack(
        [
            pair_features(row["query"], by_id[row["document_id"]], row["retrieval_score"])
            for row in records
        ]
    )
    labels = np.asarray([row["label"] for row in records], dtype=np.int64)
    model = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=2000,
        random_state=int(config.get("seed", 2026)),
    )
    model.fit(features, labels)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
        "feature_names": FEATURE_NAMES,
        "training_questions": len(questions),
        "training_pairs": len(records),
    }
    joblib.dump(payload, destination, compress=3)
    return {"questions": len(questions), "pairs": len(records), "features": features.shape[1]}


def cross_validate_feature_reranker(
    config: dict[str, Any],
    documents: list[Document],
    questions: list[Question],
    output_dir: str | Path,
    folds: int = 5,
    negatives_per_query: int = 12,
) -> dict[str, Any]:
    groups = np.asarray(["|".join(sorted(question.positive_document_ids)) for question in questions])
    unique_groups = np.unique(groups)
    n_splits = min(folds, len(unique_groups))
    if n_splits < 2:
        raise ValueError("Cần ít nhất 2 document_id đúng khác nhau để cross-validation")
    splitter = GroupKFold(n_splits=n_splits)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_rankings = {}
    fold_metrics = []
    question_indices = np.arange(len(questions))
    for fold, (train_indices, validation_indices) in enumerate(
        splitter.split(question_indices, groups=groups), start=1
    ):
        train_questions = [questions[index] for index in train_indices]
        validation_questions = [questions[index] for index in validation_indices]
        model_path = output_dir / f"feature_reranker_fold_{fold}.joblib"
        train_feature_reranker(
            config,
            documents,
            train_questions,
            model_path,
            negatives_per_query=negatives_per_query,
        )
        fold_config = copy.deepcopy(config)
        fold_config["reranker"]["type"] = "feature"
        fold_config["reranker"]["model_path"] = str(model_path.resolve())
        pipeline = HybridRanker(
            fold_config,
            documents,
            cache_dir=project_path(config, "artifacts/dense_cache"),
        )
        rankings = pipeline.predict(validation_questions)
        all_rankings.update(rankings)
        fold_metrics.append(
            evaluate_rankings(
                validation_questions,
                rankings,
                top_k=int(config["output"].get("top_k", 5)),
            )
        )
    by_top_k = {
        str(top_k): evaluate_rankings(questions, all_rankings, top_k=top_k)
        for top_k in (3, 4, 5)
    }
    configured_top_k = int(config["output"].get("top_k", 5))
    recommended_top_k = max(
        (3, 4, 5),
        key=lambda top_k: (
            by_top_k[str(top_k)]["recall"],
            by_top_k[str(top_k)]["precision"],
            -top_k,
        ),
    )
    return {
        "folds": n_splits,
        "aggregate": by_top_k[str(configured_top_k)],
        "by_top_k": by_top_k,
        "recommended_top_k": recommended_top_k,
        "per_fold": fold_metrics,
    }


def train_transformer_reranker(
    pairs_path: str | Path,
    output_dir: str | Path,
    base_model: str = "BAAI/bge-reranker-v2-m3",
    epochs: float = 2.0,
    max_length: int = 768,
    batch_size: int = 1,
    gradient_accumulation_steps: int = 16,
    max_steps: int = -1,
    max_train_samples: int | None = None,
    resume: bool = False,
    save_steps: int | None = None,
    save_total_limit: int = 2,
    gradient_checkpointing: bool = False,
    pos_per_question: int | None = None,
    neg_hard_per_question: int | None = None,
    neg_random_per_question: int | None = None,
    group_by_length: bool = False,
) -> None:
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise RuntimeError("Cài extra ML bằng: uv sync --extra ml") from exc

    rows = []
    with Path(pairs_path).open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise ValueError("File pair rỗng")
    rows = _cap_pairs_per_question(
        rows, pos_per_question, neg_hard_per_question, neg_random_per_question
    )
    if max_train_samples is not None:
        rows = rows[:max_train_samples]
        if not rows:
            raise ValueError("max_train_samples phải lớn hơn 0")
    logger.info("Nạp %d reranker training pairs", len(rows))
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=1, trust_remote_code=True
    )
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["query", "key", "value"],
        modules_to_save=["classifier"],
    )
    model = get_peft_model(model, lora_config)
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    dataset = Dataset.from_list(rows)

    def tokenize_batch(batch):
        encoded = tokenizer(
            batch["query"],
            batch["passage"],
            truncation=True,
            max_length=max_length,
        )
        encoded["labels"] = [float(value) for value in batch["label"]]
        return encoded

    tokenization_started = time.perf_counter()
    tokenized = dataset.map(tokenize_batch, batched=True, remove_columns=dataset.column_names)
    logger.info("Tokenize %d pairs sau %.1fs", len(tokenized), time.perf_counter() - tokenization_started)

    # group_by_length: ghép batch theo độ dài token hóa (LengthGroupedSampler) —
    # dynamic padding chỉ pad tới passage dài nhất TRONG batch thay vì batch random
    # (chunks 200-1,800 tokens, mean ~500-900 → bỏ 30-50% compute pad). Giữ shuffle
    # qua megabatches 50×batch; samples/epoch không đổi, chỉ thứ tự ghép batch.
    length_column = None
    if group_by_length:
        length_column = "pair_length"
        tokenized = tokenized.map(
            lambda batch: {
                length_column: [
                    len(ids) for ids in batch["input_ids"]
                ]
            },
            batched=True,
        )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    if save_steps:
        save_args = {"save_strategy": "steps", "save_steps": int(save_steps)}
    else:
        save_args = {"save_strategy": "epoch"}
    arguments = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_steps=max_steps,
        learning_rate=2e-4,
        warmup_ratio=0.1,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        fp16=bool(torch.cuda.is_available() and not bf16),
        bf16=bf16,
        logging_steps=10,
        save_total_limit=save_total_limit,
        report_to="none",
        remove_unused_columns=True,
        seed=2026,
        group_by_length=group_by_length,
        length_column_name=length_column or "length",
        **save_args,
    )
    positives = sum(int(row["label"]) for row in rows)
    negatives = len(rows) - positives
    positive_weight = max(1.0, negatives / max(1, positives))

    class BinaryRerankerTrainer(Trainer):
        def compute_loss(
            self, model, inputs, return_outputs=False, num_items_in_batch=None
        ):
            del num_items_in_batch
            labels = inputs.pop("labels").float().reshape(-1)
            outputs = model(**inputs)
            logits = outputs.logits.float().reshape(-1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits,
                labels,
                pos_weight=torch.tensor(positive_weight, device=logits.device),
            )
            return (loss, outputs) if return_outputs else loss

    trainer = BinaryRerankerTrainer(
        model=model,
        args=arguments,
        train_dataset=tokenized,
        data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8),
        # processing_class để LengthGroupedSampler biết model_input_name khi cột
        # length đã bị remove_unused_columns strip trước khi tạo sampler.
        processing_class=tokenizer,
    )
    train_result = trainer.train(resume_from_checkpoint=True if resume else None)
    logger.info(
        "Transformer train runtime %.1fs (%s steps/s)",
        train_result.metrics.get("train_runtime", 0.0),
        train_result.metrics.get("train_steps_per_second", 0.0),
    )
    if os.environ.get("LOCAL_RANK", "0") == "0":
        trainer.save_model(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))
    else:
        logger.info("Rank phụ — bỏ qua save adapter (rank 0 đã ghi)")
