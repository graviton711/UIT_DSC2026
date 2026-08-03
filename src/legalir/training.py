from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from .features import FEATURE_NAMES, pair_features
from .io import write_jsonl
from .metrics import evaluate_rankings
from .models import Document, Question
from .pipeline import LegalIRPipeline
from .text import best_passage


def mine_training_pairs(
    config: dict[str, Any],
    documents: list[Document],
    questions: list[Question],
    negatives_per_query: int = 12,
    random_negatives: int = 2,
) -> list[dict[str, Any]]:
    retrieval_config = json.loads(json.dumps(config))
    retrieval_config["reranker"]["type"] = "none"
    pipeline = LegalIRPipeline(retrieval_config, documents)
    by_id = {document.document_id: document for document in documents}
    rng = random.Random(int(config.get("seed", 2026)))
    records: list[dict[str, Any]] = []
    all_ids = list(by_id)
    for question in questions:
        positive_ids = set(question.positive_document_ids)
        if not positive_ids:
            raise ValueError(f"Question {question.question_id} không có nhãn")
        invalid = positive_ids - set(by_id)
        if invalid:
            raise ValueError(f"Nhãn {sorted(invalid)} không tồn tại trong corpus")
        ranked = pipeline.rank(question.text)
        retrieval_scores = {row.document_id: row.score for row in ranked}
        for positive_id in question.positive_document_ids:
            records.append(
                {
                    "question_id": question.question_id,
                    "query": question.text,
                    "document_id": positive_id,
                    "passage": best_passage(question.text, by_id[positive_id], max_chars=4500),
                    "label": 1,
                    "retrieval_score": retrieval_scores.get(positive_id, 0.0),
                }
            )
        negative_ids = [row.document_id for row in ranked if row.document_id not in positive_ids]
        selected = negative_ids[:negatives_per_query]
        remaining = [item for item in all_ids if item not in positive_ids and item not in selected]
        if remaining and random_negatives:
            selected.extend(rng.sample(remaining, min(random_negatives, len(remaining))))
        for negative_id in selected:
            records.append(
                {
                    "question_id": question.question_id,
                    "query": question.text,
                    "document_id": negative_id,
                    "passage": best_passage(question.text, by_id[negative_id], max_chars=4500),
                    "label": 0,
                    "retrieval_score": retrieval_scores.get(negative_id, 0.0),
                }
            )
    return records


def save_training_pairs(path: str | Path, records: list[dict[str, Any]]) -> None:
    write_jsonl(path, records)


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
        pipeline = LegalIRPipeline(fold_config, documents)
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
        raise RuntimeError("Cài extra ML bằng: pip install -e .[ml]") from exc

    rows = []
    with Path(pairs_path).open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise ValueError("File pair rỗng")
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
    if hasattr(model, "gradient_checkpointing_enable"):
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

    tokenized = dataset.map(tokenize_batch, batched=True, remove_columns=dataset.column_names)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    arguments = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=2e-4,
        warmup_ratio=0.1,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        fp16=bool(torch.cuda.is_available() and not bf16),
        bf16=bf16,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=True,
        seed=2026,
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
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
