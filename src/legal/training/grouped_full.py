"""Full-size grouped BCE/LCE training for the V5 → D1-C experiment.

Isolated from the frozen D2 mini trainer
(:func:`legal.training.grouped_reranker.train_grouped_reranker`, which locks
497 groups / 249 steps). This module supports an arbitrary number of exact-1:5
groups (expected ~6,425 for full V5) with identical batch semantics for both
objectives:

- 2 GPUs, 1 query-group per GPU per forward pass (single-process
  data-parallel, same as the mini; avoids DDP per-rank slicing bugs).
- 6 pairs per group (1 positive + 5 negatives), global 2 groups / 12 pairs
  per optimizer step, gradient_accumulation=1.
- Deterministic group bucket order, masked padding slot for odd counts,
  zero-weight padding, coverage audit, identical init verification.

Only the loss differs between arms. Production V5 BCE
(:func:`legal.training.reranker.train_transformer_reranker`) is untouched.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import shutil
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from legal.training.grouped_reranker import (
    GROUP_SIZE,
    NEGATIVE_COUNT,
    POSITIVE_COUNT,
    PairGroup,
    group_length_bucket_order,
    grouped_bce_loss,
    grouped_lce_loss,
    hash_group_order,
    synchronized_group_plan,
)

logger = logging.getLogger("legal.training.grouped_full")

FULL_SEED = 2026
FULL_GROUPS_PER_GPU = 1
FULL_GRAD_ACCUM = 1
FULL_WORLD_SIZE = 2
FULL_TAU = 1.0
FULL_POS_WEIGHT = 5.0


def validate_exact_1x5_groups(groups: Sequence[PairGroup]) -> dict[str, Any]:
    """Validate frozen V5/D1-C exact 1-positive + 5-negative composition.

    Chunk-level contract: một group có thể chứa nhiều chunk cùng document
    (hard negatives khó cùng doc không ảnh hưởng học chunk-level), nên tính
    duy nhất được kiểm tra trên cặp (document_id, passage), không phải
    document đơn lẻ.
    """
    if not groups:
        raise ValueError("Grouped full training cần ít nhất một query group")
    seen_qids: set[str] = set()
    for group in groups:
        qid = str(group.question_id)
        if not qid:
            raise ValueError("Group thiếu question_id")
        if qid in seen_qids:
            raise ValueError(f"Trùng question_id: {qid}")
        seen_qids.add(qid)
        rows = list(group.rows)
        if len(rows) != GROUP_SIZE:
            raise ValueError(f"Group {qid} có {len(rows)} rows; cần {GROUP_SIZE}")
        labels = [int(row.get("label", -1)) for row in rows]
        if labels.count(1) != POSITIVE_COUNT or labels.count(0) != NEGATIVE_COUNT:
            raise ValueError(f"Group {qid} phải đúng 1 positive + 5 negatives")
        pair_keys = [
            (str(row.get("document_id", "")), str(row.get("passage", "")))
            for row in rows
        ]
        if not all(doc for doc, _ in pair_keys) or len(set(pair_keys)) != len(rows):
            raise ValueError(f"Group {qid} có pair (document_id, passage) thiếu/trùng")
        for row in rows:
            if not str(row.get("query", "")) or not str(row.get("passage", "")):
                raise ValueError(f"Group {qid} có query/passage rỗng")
    return {"groups": len(groups), "pairs": len(groups) * GROUP_SIZE}


def _trainable_parameter_sha256(model) -> str:
    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        if not parameter.requires_grad:
            continue
        tensor = parameter.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def train_full_grouped(
    groups: Sequence[PairGroup],
    output_dir: str | Path,
    *,
    mode: str,
    seed: int = FULL_SEED,
    base_model: str = "BAAI/bge-reranker-v2-m3",
    max_length: int = 2048,
    expected_gpu_count: int = FULL_WORLD_SIZE,
    groups_per_gpu: int = FULL_GROUPS_PER_GPU,
    gradient_accumulation_steps: int = FULL_GRAD_ACCUM,
    learning_rate: float = 2e-4,
    warmup_ratio: float = 0.1,
    tau: float = FULL_TAU,
    pos_weight: float = FULL_POS_WEIGHT,
    expected_initial_sha256: str | None = None,
    expected_group_order_sha256: str | None = None,
) -> dict[str, Any]:
    """Train one full grouped arm (BCE or LCE) on frozen exact-1:5 groups."""
    if mode not in ("grouped_bce", "grouped_lce"):
        raise ValueError(f"Grouped full mode không hợp lệ: {mode}")
    if seed != FULL_SEED:
        raise ValueError("Grouped full khóa seed=2026")
    if groups_per_gpu != 1 or gradient_accumulation_steps != 1:
        raise ValueError("Grouped full khóa 1 group/GPU và gradient_accumulation=1")
    if mode == "grouped_lce" and tau != 1.0:
        raise ValueError("Grouped full LCE khóa tau=1.0")
    validate_exact_1x5_groups(groups)

    try:
        import torch
        from peft import LoraConfig, TaskType, get_peft_model
        from torch.utils.data import Dataset, SequentialSampler
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            Trainer,
            TrainerCallback,
            TrainingArguments,
            set_seed,
        )
    except ImportError as exc:
        raise RuntimeError("Cài extra ML bằng: uv sync --extra ml") from exc

    if not torch.cuda.is_available() or torch.cuda.device_count() != expected_gpu_count:
        raise RuntimeError(
            "Grouped full yêu cầu đúng 2 GPU; "
            f"cuda={torch.cuda.is_available()}, gpu_count={torch.cuda.device_count()}"
        )
    gpu_names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    global_groups_per_step = groups_per_gpu * expected_gpu_count
    global_pairs_per_step = global_groups_per_step * GROUP_SIZE
    expected_steps = math.ceil(len(groups) / global_groups_per_step)

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    queries = [str(row["query"]) for group in groups for row in group.rows]
    passages = [str(row["passage"]) for group in groups for row in group.rows]
    t0 = time.perf_counter()
    flat_tokens = tokenizer(queries, passages, truncation=True, max_length=max_length, padding=False)
    token_keys = list(flat_tokens.keys())
    tokenized_groups: list[dict[str, Any]] = []
    group_lengths: list[int] = []
    for gi, group in enumerate(groups):
        start, end = gi * GROUP_SIZE, (gi + 1) * GROUP_SIZE
        pair_features = [{k: flat_tokens[k][ri] for k in token_keys} for ri in range(start, end)]
        labels = [int(row["label"]) for row in group.rows]
        positive_index = labels.index(1)
        group_lengths.append(max(len(f["input_ids"]) for f in pair_features))
        tokenized_groups.append(
            {
                "group_id": group.question_id,
                "pair_features": pair_features,
                "labels": labels,
                "positive_index": positive_index,
                "real_group": 1.0,
            }
        )
    logger.info(
        "Grouped-full tokenized %d groups/%d pairs in %.1fs",
        len(groups), len(queries), time.perf_counter() - t0,
    )

    ordered_indices = group_length_bucket_order(
        [g.question_id for g in groups],
        group_lengths,
        seed=seed,
        global_groups_per_step=global_groups_per_step,
    )
    ordered = [tokenized_groups[i] for i in ordered_indices]
    real_order = [str(g["group_id"]) for g in ordered]
    real_order_sha256 = hash_group_order(real_order)
    if expected_group_order_sha256 and real_order_sha256 != expected_group_order_sha256:
        raise ValueError(
            f"Grouped-full group order mismatch: expected={expected_group_order_sha256}, "
            f"observed={real_order_sha256}"
        )
    plan = synchronized_group_plan(real_order, world_size=global_groups_per_step)
    slots: list[dict[str, Any]] = list(ordered)
    for source_id in plan["padding_source_ids"]:
        source = next(g for g in ordered if str(g["group_id"]) == source_id)
        slots.append({**source, "group_id": f"PAD:{source_id}", "real_group": 0.0})
    slot_ids = [str(g["group_id"]) for g in slots]
    if slot_ids != plan["slot_ids"]:
        raise AssertionError("Grouped-full synchronized slot plan mismatch")
    slot_order_sha256 = hash_group_order(slot_ids)

    class GroupDataset(Dataset):
        def __len__(self) -> int:
            return len(slots)

        def __getitem__(self, index: int) -> dict[str, Any]:
            return slots[index]

    class GroupCollator:
        def __init__(self) -> None:
            self.seen_slot_ids: list[str] = []

        def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
            flat_features = [pair for group in features for pair in group["pair_features"]]
            self.seen_slot_ids.extend(str(g["group_id"]) for g in features)
            batch = tokenizer.pad(flat_features, padding=True, pad_to_multiple_of=8, return_tensors="pt")
            batch["labels"] = torch.tensor([g["labels"] for g in features], dtype=torch.float32)
            batch["positive_indices"] = torch.tensor(
                [g["positive_index"] for g in features], dtype=torch.long
            )
            batch["real_group_mask"] = torch.tensor(
                [g["real_group"] for g in features], dtype=torch.float32
            )
            return batch

    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=1, trust_remote_code=True
    )
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["query", "key", "value"],
            modules_to_save=["classifier"],
        ),
    )
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    initial_sha256 = _trainable_parameter_sha256(model)
    if expected_initial_sha256 and initial_sha256 != expected_initial_sha256:
        raise ValueError(
            f"Grouped-full initial weights mismatch: expected={expected_initial_sha256}, "
            f"observed={initial_sha256}"
        )

    output_path = Path(output_dir)
    if output_path.exists():
        raise FileExistsError(f"Grouped-full output đã tồn tại, không ghi đè: {output_path}")
    output_path.mkdir(parents=True, exist_ok=False)
    bf16 = bool(torch.cuda.is_bf16_supported())
    # NOTE: single-process data-parallel (same as D2 mini). Trainer splits each
    # global batch of 2 groups across 2 GPUs; loss masks padding to zero and
    # normalizes over real groups only, so the odd final step stays correct.
    arguments = TrainingArguments(
        output_dir=str(output_path / "trainer_tmp"),
        num_train_epochs=1.0,
        per_device_train_batch_size=groups_per_gpu,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_steps=expected_steps,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        fp16=not bf16,
        bf16=bf16,
        logging_steps=10,
        save_strategy="steps",
        save_steps=expected_steps,
        save_total_limit=1,
        report_to="none",
        remove_unused_columns=False,
        seed=seed,
        data_seed=seed,
        group_by_length=False,
        dataloader_num_workers=0,
        gradient_checkpointing=True,
    )
    collator = GroupCollator()
    logged_steps: set[int] = set()

    class GroupedProgressCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            del args, control, kwargs
            logs = logs or {}
            if state.global_step in logged_steps:
                return
            logged_steps.add(int(state.global_step))
            memory = {
                "allocated_mb": round(torch.cuda.memory_allocated() / 1024**2, 1),
                "reserved_mb": round(torch.cuda.memory_reserved() / 1024**2, 1),
            }
            logger.info(
                "Grouped-full mode=%s step=%d/%d epoch=%s loss=%s lr=%s grad_norm=%s gpu=%s",
                mode, state.global_step, expected_steps, logs.get("epoch"),
                logs.get("loss"), logs.get("learning_rate"), logs.get("grad_norm"), memory,
            )

    class GroupedTrainer(Trainer):
        def _get_train_sampler(self, train_dataset=None):
            return SequentialSampler(train_dataset or self.train_dataset)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            del num_items_in_batch
            labels = inputs.pop("labels")
            positive_indices = inputs.pop("positive_indices")
            real_group_mask = inputs.pop("real_group_mask")
            outputs = model(**inputs)
            logits = outputs.logits.float().reshape(-1, GROUP_SIZE)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Grouped-full logits NaN/inf")
            # Gradient-connectivity guard: fail loud instead of silent no-grad.
            if not logits.requires_grad:
                raise RuntimeError("Grouped-full logits không nối graph (LoRA/GC/DDP?)")
            if mode == "grouped_bce":
                loss = grouped_bce_loss(logits, labels, real_group_mask, pos_weight=pos_weight)
            else:
                loss = grouped_lce_loss(logits, positive_indices, real_group_mask, tau=tau)
            return (loss, outputs) if return_outputs else loss

    logger.info(
        "Grouped-full start mode=%s seed=%d gpus=%s groups_per_gpu=%d global_groups=%d "
        "global_pairs=%d real_groups=%d slots=%d padding=%d steps=%d order=%s slots_hash=%s init=%s",
        mode, seed, gpu_names, groups_per_gpu, global_groups_per_step, global_pairs_per_step,
        len(groups), len(slots), plan["padding_count"], expected_steps,
        real_order_sha256, slot_order_sha256, initial_sha256,
    )
    trainer = GroupedTrainer(
        model=model,
        args=arguments,
        train_dataset=GroupDataset(),
        data_collator=collator,
        processing_class=tokenizer,
        callbacks=[GroupedProgressCallback()],
    )
    result = trainer.train()
    # Persist adapter + tokenizer to tmp, then publish best/ + final/ (identical
    # for 1-epoch no-eval regime; kept as separate dirs per experiment contract).
    tmp_model = output_path / "trainer_tmp"
    # Trainer already saved checkpoint-STEP under trainer_tmp; save final adapter at root tmp.
    trainer.save_model(str(tmp_model))
    tokenizer.save_pretrained(str(tmp_model))
    for name in ("best", "final"):
        dest = output_path / name
        if dest.exists():
            raise FileExistsError(f"Grouped-full {name} đã tồn tại: {dest}")
        shutil.copytree(tmp_model, dest)

    if collator.seen_slot_ids != slot_ids:
        raise AssertionError(
            "Grouped-full observed slot order drift: "
            f"expected={slot_order_sha256}, observed={hash_group_order(collator.seen_slot_ids)}"
        )
    seen_real = [gid for gid in collator.seen_slot_ids if not gid.startswith("PAD:")]
    if len(seen_real) != len(groups) or set(seen_real) != {g.question_id for g in groups}:
        raise AssertionError(
            f"Grouped-full coverage {len(seen_real)}/{len(groups)} không đạt 100%"
        )
    if int(trainer.state.global_step) != expected_steps:
        raise AssertionError(
            f"Grouped-full steps={trainer.state.global_step}; cần {expected_steps}"
        )
    metrics = {
        str(k): float(v) for k, v in result.metrics.items() if isinstance(v, (int, float))
    }
    manifest = {
        "training_mode": mode,
        "loss_type": mode,
        "tau": tau if mode == "grouped_lce" else None,
        "pos_weight": pos_weight if mode == "grouped_bce" else None,
        "seed": seed,
        "base_model": base_model,
        "max_length": max_length,
        "learning_rate": learning_rate,
        "warmup_ratio": warmup_ratio,
        "weight_decay": 0.01,
        "lr_scheduler": "cosine",
        "gpu_count": expected_gpu_count,
        "gpu_names": gpu_names,
        "parallel_backend": "single-process-data-parallel",
        "groups_per_device": groups_per_gpu,
        "pairs_per_group": GROUP_SIZE,
        "global_groups_per_update": global_groups_per_step,
        "global_pairs_per_update": global_pairs_per_step,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "num_unique_groups": len(groups),
        "num_real_groups_seen": len(seen_real),
        "num_group_slots_seen": len(collator.seen_slot_ids),
        "padding_groups": int(plan["padding_count"]),
        "padding_group_ids": [gid for gid in slot_ids if gid.startswith("PAD:")],
        "group_order_sha256": real_order_sha256,
        "slot_order_sha256": slot_order_sha256,
        "initial_trainable_parameters_sha256": initial_sha256,
        "optimizer_steps": int(trainer.state.global_step),
        "loss_finite": True,
        "checkpoint_selection": "final-is-best (1 epoch, no held-out eval)",
        "best_checkpoint": str(output_path / "best"),
        "final_checkpoint": str(output_path / "final"),
        "metrics": metrics,
    }
    (output_path / "checkpoint_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(
        "Grouped-full complete mode=%s groups=%d steps=%d best=%s final=%s",
        mode, len(groups), trainer.state.global_step,
        output_path / "best", output_path / "final",
    )
    return manifest
