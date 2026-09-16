from __future__ import annotations

import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Any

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


def _row_groups(question_ids) -> list[list[int]]:
    order: dict[str, int] = {}
    groups: list[list[int]] = []
    for index, qid in enumerate(question_ids):
        key = str(qid)
        if key not in order:
            order[key] = len(groups)
            groups.append([])
        groups[order[key]].append(index)
    return groups


def _assert_no_leak(train_qids, eval_qids, forbidden: set[str] | None) -> None:
    if not forbidden:
        return
    banned = {str(qid) for qid in forbidden}
    leaked = ({str(qid) for qid in train_qids} | {str(qid) for qid in eval_qids}) & banned
    if leaked:
        sample = sorted(leaked)[:5]
        raise ValueError(f"{len(leaked)} câu dev lọt train/eval (vd {sample})")


class _GroupBatchSampler:
    """Batch theo whole-groups cho ListNet (sampler thường xé group).

    shuffle gieo seed+epoch (deterministic, khác thứ tự mỗi epoch).
    """

    def __init__(
        self, groups: list[list[int]], batch_size: int, shuffle: bool = True, seed: int = 0
    ):
        if batch_size < 1:
            raise ValueError("batch_size phải >= 1")
        if not groups:
            raise ValueError("groups rỗng")
        self.groups = [list(group) for group in groups]
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        order = list(range(len(self.groups)))
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(order)
        self.epoch += 1
        for start in range(0, len(order), self.batch_size):
            batch: list[int] = []
            for group_index in order[start : start + self.batch_size]:
                batch.extend(self.groups[group_index])
            yield batch

    def __len__(self) -> int:
        return (len(self.groups) + self.batch_size - 1) // self.batch_size


def _listnet_loss(logits, labels, group_sizes):
    """InfoNCE/ListNet trên groups ragged (2603.03010 §4.3.1).

    Một positive/group → tương đương ListNet one-hot (Cao 2007).
    """
    import torch
    from torch.nn import functional as F

    sizes = [int(size) for size in group_sizes]
    if not sizes or sum(sizes) != logits.numel():
        raise ValueError(f"group_sizes {sizes} không khớp số logits {logits.numel()}")
    losses = []
    start = 0
    for size in sizes:
        group_logits = logits[start : start + size].float()
        group_labels = labels[start : start + size].float()
        if int((group_labels > 0).sum()) != 1:
            raise ValueError("Mỗi group ListNet phải có đúng 1 positive")
        target = group_labels / group_labels.sum()
        losses.append(-(target * F.log_softmax(group_logits, dim=0)).sum())
        start += size
    return torch.stack(losses).mean()


class ListwiseCollator:
    """Gom rows theo question_id (1 batch Trainer = N groups).

    Sampler chỉ quyết định groups nào đi chung step — nội dung group luôn gom
    lại ở đây, không tin thứ tự input.
    """

    def __init__(self, pad_fn):
        self._pad_fn = pad_fn

    def __call__(self, rows):
        import torch

        groups: dict[str, list] = {}
        order: list[str] = []
        for row in rows:
            qid = str(row["question_id"])
            if qid not in groups:
                groups[qid] = []
                order.append(qid)
            groups[qid].append(row)
        flat = [row for qid in order for row in groups[qid]]
        padded = self._pad_fn(
            [{k: v for k, v in row.items() if k not in ("question_id", "labels")} for row in flat]
        )
        padded["labels"] = torch.tensor([float(r["labels"]) for r in flat], dtype=torch.float32)
        padded["group_sizes"] = torch.tensor([len(groups[q]) for q in order], dtype=torch.long)
        return padded


def train_transformer_reranker(
    pairs_path: str | Path,
    output_dir: str | Path,
    seed: int,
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
    learning_rate: float = 2e-4,
    eval_fraction: float = 0.05,
    loss: str = "bce",
    forbidden_question_ids: set[str] | None = None,
) -> None:
    if loss not in ("bce", "listnet"):
        raise ValueError(f"loss phải là 'bce' hoặc 'listnet', nhận {loss!r}")
    if loss == "listnet" and max_train_samples is not None:
        raise ValueError("listnet cấm --max-train-samples (xé group) — smoke bằng --max-steps")
    use_listnet = loss == "listnet"
    if use_listnet and group_by_length:
        logger.warning("listnet ép group_by_length=False (LengthGroupedSampler xé group)")
        group_by_length = False
    logger.info("Objective=%s (bce champion | listnet theo group câu)", loss)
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

    eval_rows: list[dict[str, Any]] = []
    if eval_fraction and eval_fraction > 0:
        unique_qids = sorted({str(row["question_id"]) for row in rows})
        rng = random.Random(seed)
        rng.shuffle(unique_qids)
        n_eval = max(1, int(len(unique_qids) * eval_fraction))
        eval_qids = set(unique_qids[:n_eval])
        eval_rows = [row for row in rows if str(row["question_id"]) in eval_qids]
        rows = [row for row in rows if str(row["question_id"]) not in eval_qids]
        if not rows or not eval_rows:
            rows, eval_rows = rows + eval_rows, []
    _assert_no_leak(
        [row["question_id"] for row in rows],
        [row["question_id"] for row in eval_rows],
        forbidden_question_ids,
    )
    logger.info(
        "Nạp %d reranker training pairs (%d câu eval held-out)",
        len(rows),
        len({row["question_id"] for row in eval_rows}),
    )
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

    keep_qid = use_listnet
    remove_columns = (
        [column for column in dataset.column_names if column != "question_id"]
        if keep_qid
        else dataset.column_names
    )
    tokenization_started = time.perf_counter()
    tokenized = dataset.map(tokenize_batch, batched=True, remove_columns=remove_columns)
    eval_tokenized = None
    if eval_rows:
        eval_dataset = Dataset.from_list(eval_rows)
        eval_remove = (
            [column for column in eval_dataset.column_names if column != "question_id"]
            if keep_qid
            else eval_dataset.column_names
        )
        eval_tokenized = eval_dataset.map(
            tokenize_batch, batched=True, remove_columns=eval_remove
        )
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
    eval_args: dict[str, Any] = {}
    if eval_tokenized is not None:
        eval_args = {
            "eval_strategy": save_args["save_strategy"],
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
        }
        if "save_steps" in save_args:
            eval_args["eval_steps"] = save_args["save_steps"]
    arguments = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_steps=max_steps,
        learning_rate=learning_rate,
        warmup_ratio=0.1,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        fp16=bool(torch.cuda.is_available() and not bf16),
        bf16=bf16,
        logging_steps=10,
        save_total_limit=save_total_limit,
        report_to="none",
        remove_unused_columns=not keep_qid,
        seed=seed,
        group_by_length=group_by_length,
        length_column_name=length_column or "length",
        **save_args,
        **eval_args,
    )
    positives = sum(int(row["label"]) for row in rows)
    negatives = len(rows) - positives
    positive_weight = max(1.0, negatives / max(1, positives))
    base_collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    if use_listnet:
        train_groups: list[list[int]] | None = _row_groups(tokenized["question_id"])
        eval_groups: list[list[int]] | None = (
            _row_groups(eval_tokenized["question_id"]) if eval_tokenized is not None else None
        )
        collator: Any = ListwiseCollator(base_collator)
        logger.info(
            "ListNet: %d groups train / %d groups eval", len(train_groups), len(eval_groups or [])
        )
    else:
        train_groups = None
        eval_groups = None
        collator = base_collator

    class RerankerTrainer(Trainer):
        def __init__(self, *args, loss_name="bce", train_groups=None, eval_groups=None, **kwargs):
            super().__init__(*args, **kwargs)
            self._loss_name = loss_name
            self._train_groups = train_groups
            self._eval_groups = eval_groups

        def compute_loss(
            self, model, inputs, return_outputs=False, num_items_in_batch=None
        ):
            del num_items_in_batch
            if self._loss_name == "listnet":
                group_sizes = inputs.pop("group_sizes")
                labels = inputs.pop("labels").float()
                outputs = model(**inputs)
                logits = outputs.logits.float().reshape(-1)
                loss = _listnet_loss(logits, labels, group_sizes)
                return (loss, outputs) if return_outputs else loss
            labels = inputs.pop("labels").float().reshape(-1)
            outputs = model(**inputs)
            logits = outputs.logits.float().reshape(-1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits,
                labels,
                pos_weight=torch.tensor(positive_weight, device=logits.device),
            )
            return (loss, outputs) if return_outputs else loss

        def _group_dataloader(self, dataset, groups, shuffle):
            from torch.utils.data import DataLoader

            sampler = _GroupBatchSampler(
                groups,
                batch_size=self.args.train_batch_size,
                shuffle=shuffle,
                seed=self.args.seed,
            )
            return DataLoader(
                dataset,
                batch_sampler=sampler,
                collate_fn=self.data_collator,
                num_workers=self.args.dataloader_num_workers,
                pin_memory=self.args.dataloader_pin_memory,
            )

        def get_train_dataloader(self):
            if self._loss_name != "listnet" or not self._train_groups:
                return super().get_train_dataloader()
            return self._group_dataloader(self.train_dataset, self._train_groups, shuffle=True)

        def get_eval_dataloader(self, eval_dataset=None):
            if (
                self._loss_name != "listnet"
                or not self._eval_groups
                or (eval_dataset is not None and eval_dataset is not self.eval_dataset)
            ):
                return super().get_eval_dataloader(eval_dataset)
            return self._group_dataloader(self.eval_dataset, self._eval_groups, shuffle=False)

    trainer = RerankerTrainer(
        model=model,
        args=arguments,
        train_dataset=tokenized,
        eval_dataset=eval_tokenized,
        data_collator=collator,
        # processing_class để LengthGroupedSampler biết model_input_name khi cột
        # length đã bị remove_unused_columns strip trước khi tạo sampler.
        processing_class=tokenizer,
        loss_name=loss,
        train_groups=train_groups,
        eval_groups=eval_groups,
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
