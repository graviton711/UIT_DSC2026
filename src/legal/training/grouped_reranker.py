from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger("legal.training.grouped_reranker")

GROUP_SIZE = 6
POSITIVE_COUNT = 1
NEGATIVE_COUNT = 5
GROUPED_BCE = "grouped_bce"
GROUPED_LCE = "grouped_lce"
TrainingMode = Literal["grouped_bce", "grouped_lce"]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def hash_group_order(group_ids: Sequence[str]) -> str:
    return hashlib.sha256(_canonical_json_bytes(list(group_ids))).hexdigest()


def synchronized_group_plan(
    real_group_ids: Sequence[str], *, world_size: int
) -> dict[str, Any]:
    """Return deterministic masked padding slots for synchronized GPU batches."""

    if world_size <= 0 or not real_group_ids:
        raise ValueError("world_size và real_group_ids phải hợp lệ")
    if len(set(real_group_ids)) != len(real_group_ids):
        raise ValueError("real_group_ids phải unique")
    padding_count = (-len(real_group_ids)) % world_size
    padding_sources = [str(real_group_ids[index]) for index in range(padding_count)]
    slot_ids = [str(value) for value in real_group_ids] + [
        f"PAD:{value}" for value in padding_sources
    ]
    return {
        "real_group_ids": [str(value) for value in real_group_ids],
        "slot_ids": slot_ids,
        "padding_source_ids": padding_sources,
        "padding_count": padding_count,
        "optimizer_steps": len(slot_ids) // world_size,
    }


@dataclass(frozen=True)
class PairGroup:
    question_id: str
    rows: tuple[dict[str, Any], ...]


def load_locked_pair_groups(
    pairs_path: str | Path,
    *,
    expected_sha256: str,
    expected_groups: int,
) -> list[PairGroup]:
    """Load a frozen exact-1:5 manifest without changing row or group order."""

    return load_pair_groups(
        pairs_path,
        expected_sha256=expected_sha256,
        expected_groups=expected_groups,
        expected_positive_count=POSITIVE_COUNT,
        expected_negative_count=NEGATIVE_COUNT,
    )


def load_pair_groups(
    pairs_path: str | Path,
    *,
    expected_sha256: str | None = None,
    expected_groups: int | None = None,
    expected_positive_count: int | None = None,
    expected_negative_count: int | None = None,
    require_unique_documents: bool = True,
) -> list[PairGroup]:
    """Load query groups without reordering rows.

    The frozen D2 mini calls this through :func:`load_locked_pair_groups` with
    exact 1:5 checks.  Full experimental chains may keep every positive and
    every mined negative, so only the basic group invariants are mandatory.

    ``require_unique_documents=False`` cho phép nhiều chunk cùng document
    trong một group (chunk-level hard negatives như V5 inference-window với
    dedup mặc định). Khi đó tính duy nhất được kiểm tra trên cặp
    (document_id, chunk_id/passage) thay vì document đơn lẻ. Mặc định True
    để giữ nguyên contract D1/D2 mini.
    """

    path = Path(pairs_path)
    observed_sha256 = sha256_file(path)
    if expected_sha256 is not None and observed_sha256 != expected_sha256:
        raise ValueError(
            "Locked D2 pair SHA256 mismatch: "
            f"expected={expected_sha256}, observed={observed_sha256}"
        )

    by_question: dict[str, list[dict[str, Any]]] = {}
    question_order: list[str] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            question_id = str(row.get("question_id", ""))
            if not question_id:
                raise ValueError(f"D2 pair row {line_number} thiếu question_id")
            if question_id not in by_question:
                by_question[question_id] = []
                question_order.append(question_id)
            by_question[question_id].append(row)

    if expected_groups is not None and len(question_order) != expected_groups:
        raise ValueError(
            f"D2 cần đúng {expected_groups} groups, nhận {len(question_order)}"
        )

    groups: list[PairGroup] = []
    seen_pairs: set[tuple[str, str, str]] = set()
    for question_id in question_order:
        rows = by_question[question_id]
        labels = [int(row.get("label", -1)) for row in rows]
        positive_count = labels.count(1)
        negative_count = labels.count(0)
        if expected_positive_count is not None and positive_count != expected_positive_count:
            raise ValueError(
                f"Group {question_id} có {positive_count} positives; "
                f"cần {expected_positive_count}"
            )
        if expected_negative_count is not None and negative_count != expected_negative_count:
            raise ValueError(
                f"Group {question_id} có {negative_count} negatives; "
                f"cần {expected_negative_count}"
            )
        if positive_count < 1 or negative_count < 1:
            raise ValueError(
                f"Group {question_id} cần ít nhất 1 positive và 1 negative"
            )
        document_ids = [str(row.get("document_id", "")) for row in rows]
        if not all(document_ids):
            raise ValueError(f"Group {question_id} có document_id thiếu")
        if require_unique_documents and (
            expected_positive_count is not None
            and expected_negative_count is not None
            and len(set(document_ids)) != len(rows)
        ):
            raise ValueError(f"D2 group {question_id} có document_id thiếu/trùng")
        for row in rows:
            # V5 rows không có chunk_id — dùng passage làm định danh chunk.
            chunk_ref = str(row.get("chunk_id") or row.get("passage", ""))
            pair_key = (
                question_id,
                str(row.get("document_id", "")),
                chunk_ref,
            )
            if (
                expected_positive_count is not None
                and expected_negative_count is not None
                and pair_key in seen_pairs
            ):
                raise ValueError(f"D2 duplicate pair bất thường: {pair_key}")
            seen_pairs.add(pair_key)
            if not str(row.get("query", "")) or not str(row.get("passage", "")):
                raise ValueError(f"D2 group {question_id} có query/passage rỗng")
        groups.append(PairGroup(question_id=question_id, rows=tuple(rows)))

    return groups


def group_length_bucket_order(
    group_ids: Sequence[str],
    lengths: Sequence[int],
    *,
    seed: int,
    global_groups_per_step: int,
    mega_batch_multiplier: int = 50,
) -> list[int]:
    """Deterministic query-group bucketing; never operates on individual pairs."""

    if len(group_ids) != len(lengths) or len(set(group_ids)) != len(group_ids):
        raise ValueError("group_ids/lengths mismatch hoặc group_id trùng")
    if global_groups_per_step <= 0:
        raise ValueError("global_groups_per_step phải dương")
    order = list(range(len(group_ids)))
    random.Random(seed).shuffle(order)
    window = global_groups_per_step * mega_batch_multiplier
    bucketed: list[int] = []
    for start in range(0, len(order), window):
        indices = order[start : start + window]
        indices.sort(key=lambda index: int(lengths[index]), reverse=True)
        bucketed.extend(indices)
    return bucketed


def grouped_bce_loss(logits, labels, real_group_mask, *, pos_weight: float = 5.0):
    """Exact current flattened weighted-BCE reduction, excluding padded groups."""

    import torch

    if logits.ndim != 2 or logits.shape[1] != GROUP_SIZE:
        raise ValueError(f"Grouped BCE cần logits [B,{GROUP_SIZE}], nhận {tuple(logits.shape)}")
    if labels.shape != logits.shape:
        raise ValueError("Grouped BCE labels/logits shape mismatch")
    if real_group_mask.ndim != 1 or real_group_mask.shape[0] != logits.shape[0]:
        raise ValueError("Grouped BCE real_group_mask shape mismatch")
    per_pair = torch.nn.functional.binary_cross_entropy_with_logits(
        logits.float(),
        labels.float(),
        pos_weight=torch.tensor(float(pos_weight), device=logits.device),
        reduction="none",
    )
    pair_mask = real_group_mask.float().reshape(-1, 1).expand_as(per_pair)
    denominator = pair_mask.sum()
    if denominator.item() <= 0:
        raise ValueError("Grouped BCE batch không có real group")
    loss = (per_pair * pair_mask).sum() / denominator
    if not torch.isfinite(loss):
        raise FloatingPointError("Grouped BCE loss NaN/inf")
    return loss


def grouped_lce_loss(
    logits,
    positive_indices,
    real_group_mask,
    *,
    tau: float = 1.0,
):
    """Stable localized group-softmax CE over one positive and five negatives."""

    import torch

    if tau != 1.0:
        raise ValueError("D2 mini khóa tau=1.0; không cho phép tuning")
    if logits.ndim != 2 or logits.shape[1] != GROUP_SIZE:
        raise ValueError(f"Grouped LCE cần logits [B,{GROUP_SIZE}], nhận {tuple(logits.shape)}")
    if positive_indices.ndim != 1 or positive_indices.shape[0] != logits.shape[0]:
        raise ValueError("Grouped LCE positive_indices shape mismatch")
    if real_group_mask.ndim != 1 or real_group_mask.shape[0] != logits.shape[0]:
        raise ValueError("Grouped LCE real_group_mask shape mismatch")
    if torch.any((positive_indices < 0) | (positive_indices >= GROUP_SIZE)):
        raise ValueError("Grouped LCE positive index ngoài [0,5]")
    per_group = torch.nn.functional.cross_entropy(
        logits.float() / float(tau), positive_indices.long(), reduction="none"
    )
    mask = real_group_mask.float()
    denominator = mask.sum()
    if denominator.item() <= 0:
        raise ValueError("Grouped LCE batch không có real group")
    loss = (per_group * mask).sum() / denominator
    if not torch.isfinite(loss):
        raise FloatingPointError("Grouped LCE loss NaN/inf")
    return loss


def grouped_multi_positive_lce_loss(
    logits,
    labels,
    pair_mask,
    real_group_mask,
    *,
    tau: float = 1.0,
):
    """Localized CE for variable groups with one or more positives.

    For one positive this is identical to ordinary grouped cross entropy.
    With multiple positives it maximizes their combined softmax probability,
    while padded pairs and padded groups contribute exactly zero.
    """

    import torch

    if tau <= 0:
        raise ValueError("tau phải dương")
    if logits.ndim != 2 or labels.shape != logits.shape or pair_mask.shape != logits.shape:
        raise ValueError("Grouped multi-positive LCE shape mismatch")
    if real_group_mask.ndim != 1 or real_group_mask.shape[0] != logits.shape[0]:
        raise ValueError("Grouped multi-positive real_group_mask shape mismatch")
    valid = pair_mask.bool()
    positives = labels.bool() & valid
    if torch.any(positives.sum(dim=1) < 1):
        raise ValueError("Mỗi group phải có ít nhất một positive")
    scaled = logits.float() / float(tau)
    negative_inf = torch.finfo(scaled.dtype).min
    denominator = torch.logsumexp(scaled.masked_fill(~valid, negative_inf), dim=1)
    numerator = torch.logsumexp(scaled.masked_fill(~positives, negative_inf), dim=1)
    per_group = denominator - numerator
    mask = real_group_mask.float()
    count = mask.sum()
    if count.item() <= 0:
        raise ValueError("Grouped LCE batch không có real group")
    loss = (per_group * mask).sum() / count
    if not torch.isfinite(loss):
        raise FloatingPointError("Grouped multi-positive LCE loss NaN/inf")
    return loss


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


def train_grouped_reranker(
    groups: Sequence[PairGroup],
    output_dir: str | Path,
    *,
    mode: TrainingMode,
    seed: int = 2026,
    base_model: str = "BAAI/bge-reranker-v2-m3",
    max_length: int = 2048,
    expected_gpu_count: int = 2,
    groups_per_gpu: int = 1,
    gradient_accumulation_steps: int = 1,
    learning_rate: float = 2e-4,
    warmup_ratio: float = 0.1,
    tau: float = 1.0,
    pos_weight: float = 5.0,
    expected_initial_sha256: str | None = None,
    expected_group_order_sha256: str | None = None,
) -> dict[str, Any]:
    """Train one isolated grouped arm without touching the legacy BCE path."""

    if mode not in (GROUPED_BCE, GROUPED_LCE):
        raise ValueError(f"Grouped training mode không hợp lệ: {mode}")
    if seed != 2026:
        raise ValueError("D2 mini khóa seed=2026")
    if groups_per_gpu != 1 or gradient_accumulation_steps != 1:
        raise ValueError("D2 mini khóa 1 group/GPU và gradient_accumulation=1")
    if len(groups) != 497:
        raise ValueError(f"D2 mini cần 497 real groups, nhận {len(groups)}")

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
            "D2 mini yêu cầu đúng 2 GPU; "
            f"cuda={torch.cuda.is_available()}, gpu_count={torch.cuda.device_count()}"
        )
    gpu_names = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    global_groups_per_step = groups_per_gpu * expected_gpu_count
    global_pairs_per_step = global_groups_per_step * GROUP_SIZE
    expected_steps = math.ceil(len(groups) / global_groups_per_step)
    if expected_steps != 249:
        raise AssertionError(f"D2 expected steps drift: {expected_steps}")

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    queries = [str(row["query"]) for group in groups for row in group.rows]
    passages = [str(row["passage"]) for group in groups for row in group.rows]
    tokenization_started = time.perf_counter()
    flat_tokens = tokenizer(
        queries,
        passages,
        truncation=True,
        max_length=max_length,
        padding=False,
    )
    tokenized_groups: list[dict[str, Any]] = []
    group_lengths: list[int] = []
    token_keys = list(flat_tokens.keys())
    for group_index, group in enumerate(groups):
        start = group_index * GROUP_SIZE
        end = start + GROUP_SIZE
        pair_features = [
            {key: flat_tokens[key][row_index] for key in token_keys}
            for row_index in range(start, end)
        ]
        labels = [int(row["label"]) for row in group.rows]
        positive_index = labels.index(1)
        length = max(len(feature["input_ids"]) for feature in pair_features)
        group_lengths.append(length)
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
        "D2 tokenized %d groups/%d pairs in %.1fs",
        len(groups),
        len(queries),
        time.perf_counter() - tokenization_started,
    )

    ordered_indices = group_length_bucket_order(
        [group.question_id for group in groups],
        group_lengths,
        seed=seed,
        global_groups_per_step=global_groups_per_step,
    )
    ordered = [tokenized_groups[index] for index in ordered_indices]
    real_order = [str(group["group_id"]) for group in ordered]
    real_order_sha256 = hash_group_order(real_order)
    if expected_group_order_sha256 and real_order_sha256 != expected_group_order_sha256:
        raise ValueError(
            "D2 group order mismatch: "
            f"expected={expected_group_order_sha256}, observed={real_order_sha256}"
        )

    plan = synchronized_group_plan(real_order, world_size=global_groups_per_step)
    if plan["padding_count"] != 1:
        raise AssertionError(f"D2 padding slot drift: {plan}")
    padding_source_id = str(plan["padding_source_ids"][0])
    padding_source = next(
        group for group in ordered if str(group["group_id"]) == padding_source_id
    )
    padded = {
        **padding_source,
        "group_id": f"PAD:{padding_source['group_id']}",
        "real_group": 0.0,
    }
    slots = [*ordered, padded]
    slot_ids = [str(group["group_id"]) for group in slots]
    if slot_ids != plan["slot_ids"]:
        raise AssertionError("D2 synchronized slot plan mismatch")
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
            flat_features = [
                pair
                for group in features
                for pair in group["pair_features"]
            ]
            self.seen_slot_ids.extend(str(group["group_id"]) for group in features)
            batch = tokenizer.pad(
                flat_features,
                padding=True,
                pad_to_multiple_of=8,
                return_tensors="pt",
            )
            batch["labels"] = torch.tensor(
                [group["labels"] for group in features], dtype=torch.float32
            )
            batch["positive_indices"] = torch.tensor(
                [group["positive_index"] for group in features], dtype=torch.long
            )
            batch["real_group_mask"] = torch.tensor(
                [group["real_group"] for group in features], dtype=torch.float32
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
            "D2 initial trainable weights mismatch: "
            f"expected={expected_initial_sha256}, observed={initial_sha256}"
        )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=False)
    bf16 = bool(torch.cuda.is_bf16_supported())
    arguments = TrainingArguments(
        output_dir=str(output_path),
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
                "D2 mode=%s step=%d/%d epoch=%s loss=%s lr=%s grad_norm=%s gpu_memory=%s",
                mode,
                state.global_step,
                expected_steps,
                logs.get("epoch"),
                logs.get("loss"),
                logs.get("learning_rate"),
                logs.get("grad_norm"),
                memory,
            )

    class GroupedTrainer(Trainer):
        def _get_train_sampler(self, train_dataset=None):
            return SequentialSampler(train_dataset or self.train_dataset)

        def compute_loss(
            self, model, inputs, return_outputs=False, num_items_in_batch=None
        ):
            del num_items_in_batch
            labels = inputs.pop("labels")
            positive_indices = inputs.pop("positive_indices")
            real_group_mask = inputs.pop("real_group_mask")
            outputs = model(**inputs)
            logits = outputs.logits.float().reshape(-1, GROUP_SIZE)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("D2 logits NaN/inf")
            if mode == GROUPED_BCE:
                loss = grouped_bce_loss(
                    logits, labels, real_group_mask, pos_weight=pos_weight
                )
            else:
                loss = grouped_lce_loss(
                    logits,
                    positive_indices,
                    real_group_mask,
                    tau=tau,
                )
            return (loss, outputs) if return_outputs else loss

    logger.info(
        "D2 train start mode=%s loss_type=%s seed=%d gpu_count=%d gpu_names=%s "
        "groups_per_gpu=%d pairs_per_gpu=%d global_groups_per_update=%d "
        "global_pairs_per_update=%d real_groups=%d group_slots=%d padding_group_id=%s "
        "steps=%d group_order_sha256=%s slot_order_sha256=%s tau=%s pos_weight=%s "
        "initial_trainable_sha256=%s",
        mode,
        mode,
        seed,
        expected_gpu_count,
        gpu_names,
        groups_per_gpu,
        GROUP_SIZE,
        global_groups_per_step,
        global_pairs_per_step,
        len(groups),
        len(slots),
        padded["group_id"],
        expected_steps,
        real_order_sha256,
        slot_order_sha256,
        tau if mode == GROUPED_LCE else None,
        pos_weight if mode == GROUPED_BCE else None,
        initial_sha256,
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
    trainer.save_model(str(output_path))
    tokenizer.save_pretrained(str(output_path))

    if collator.seen_slot_ids != slot_ids:
        raise AssertionError(
            "D2 observed group slot order khác frozen order: "
            f"expected={slot_order_sha256}, observed={hash_group_order(collator.seen_slot_ids)}"
        )
    seen_real = [group_id for group_id in collator.seen_slot_ids if not group_id.startswith("PAD:")]
    if len(seen_real) != len(groups) or set(seen_real) != {group.question_id for group in groups}:
        raise AssertionError("D2 group coverage không đạt 497/497")
    if int(trainer.state.global_step) != expected_steps:
        raise AssertionError(
            f"D2 optimizer steps={trainer.state.global_step}; cần {expected_steps}"
        )
    logger.info(
        "D2 train complete mode=%s real_groups_expected=%d real_groups_covered=%d "
        "group_slots_seen=%d optimizer_steps=%d loss_finite=true",
        mode,
        len(groups),
        len(seen_real),
        len(collator.seen_slot_ids),
        trainer.state.global_step,
    )
    metrics = {
        str(key): float(value)
        for key, value in result.metrics.items()
        if isinstance(value, (int, float))
    }
    return {
        "training_mode": mode,
        "loss_type": mode,
        "tau": tau if mode == GROUPED_LCE else None,
        "pos_weight": pos_weight if mode == GROUPED_BCE else None,
        "gpu_count": expected_gpu_count,
        "gpu_names": gpu_names,
        "parallel_backend": "single-process-data-parallel",
        "groups_per_gpu": groups_per_gpu,
        "pairs_per_gpu": GROUP_SIZE,
        "global_groups_per_update": global_groups_per_step,
        "global_pairs_per_update": global_pairs_per_step,
        "num_unique_groups": len(groups),
        "num_real_groups_seen": len(seen_real),
        "num_group_slots_seen": len(collator.seen_slot_ids),
        "padding_group_id": padded["group_id"],
        "group_order_sha256": real_order_sha256,
        "slot_order_sha256": slot_order_sha256,
        "initial_trainable_parameters_sha256": initial_sha256,
        "optimizer_steps": int(trainer.state.global_step),
        "loss_finite": True,
        "metrics": metrics,
    }


def train_variable_grouped_lce(
    groups: Sequence[PairGroup],
    output_dir: str | Path,
    *,
    seed: int = 2026,
    base_model: str = "BAAI/bge-reranker-v2-m3",
    max_length: int = 2048,
    expected_gpu_count: int = 2,
    learning_rate: float = 2e-4,
    warmup_ratio: float = 0.1,
    tau: float = 1.0,
) -> dict[str, Any]:
    """Train grouped LCE on variable-size, possibly multi-positive groups.

    This is the full-chain counterpart of the frozen 1:5 D2 mini trainer. It
    preserves every row produced by the upstream miner and pads only inside a
    collated batch; padded rows are masked from the localized CE objective.
    """

    if seed != 2026:
        raise ValueError("Grouped LCE khóa seed=2026")
    if not groups:
        raise ValueError("Grouped LCE cần ít nhất một query group")
    try:
        import torch
        from peft import LoraConfig, TaskType, get_peft_model
        from torch.utils.data import Dataset, SequentialSampler
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
            set_seed,
        )
    except ImportError as exc:
        raise RuntimeError("Cài extra ML bằng: uv sync --extra ml") from exc

    if not torch.cuda.is_available() or torch.cuda.device_count() != expected_gpu_count:
        raise RuntimeError(
            "Grouped LCE full chain yêu cầu đúng 2 GPU; "
            f"cuda={torch.cuda.is_available()}, gpu_count={torch.cuda.device_count()}"
        )
    gpu_names = [torch.cuda.get_device_name(index) for index in range(expected_gpu_count)]
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    queries = [str(row["query"]) for group in groups for row in group.rows]
    passages = [str(row["passage"]) for group in groups for row in group.rows]
    flat_tokens = tokenizer(
        queries,
        passages,
        truncation=True,
        max_length=max_length,
        padding=False,
    )
    token_keys = list(flat_tokens.keys())
    tokenized_groups: list[dict[str, Any]] = []
    group_lengths: list[int] = []
    cursor = 0
    for group in groups:
        size = len(group.rows)
        pair_features = [
            {key: flat_tokens[key][row_index] for key in token_keys}
            for row_index in range(cursor, cursor + size)
        ]
        cursor += size
        labels = [int(row["label"]) for row in group.rows]
        if not any(labels) or all(labels):
            raise ValueError(
                f"Grouped LCE group {group.question_id} cần positive và negative"
            )
        group_lengths.append(max(len(item["input_ids"]) for item in pair_features))
        tokenized_groups.append(
            {
                "group_id": group.question_id,
                "pair_features": pair_features,
                "labels": labels,
                "real_group": 1.0,
            }
        )

    global_groups_per_step = expected_gpu_count
    ordered_indices = group_length_bucket_order(
        [group.question_id for group in groups],
        group_lengths,
        seed=seed,
        global_groups_per_step=global_groups_per_step,
    )
    ordered = [tokenized_groups[index] for index in ordered_indices]
    real_order = [str(group["group_id"]) for group in ordered]
    plan = synchronized_group_plan(real_order, world_size=global_groups_per_step)
    slots = list(ordered)
    for source_id in plan["padding_source_ids"]:
        source = next(group for group in ordered if group["group_id"] == source_id)
        slots.append(
            {**source, "group_id": f"PAD:{source_id}", "real_group": 0.0}
        )
    slot_ids = [str(group["group_id"]) for group in slots]
    if slot_ids != plan["slot_ids"]:
        raise AssertionError("Grouped LCE synchronized slot plan mismatch")
    expected_steps = int(plan["optimizer_steps"])

    class GroupDataset(Dataset):
        def __len__(self) -> int:
            return len(slots)

        def __getitem__(self, index: int) -> dict[str, Any]:
            return slots[index]

    class GroupCollator:
        def __init__(self) -> None:
            self.seen_slot_ids: list[str] = []

        def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
            self.seen_slot_ids.extend(str(group["group_id"]) for group in features)
            max_group_size = max(len(group["pair_features"]) for group in features)
            flat_features: list[dict[str, Any]] = []
            labels: list[list[int]] = []
            pair_masks: list[list[float]] = []
            for group in features:
                real_size = len(group["pair_features"])
                padding = max_group_size - real_size
                flat_features.extend(group["pair_features"])
                flat_features.extend([group["pair_features"][-1]] * padding)
                labels.append([*group["labels"], *([0] * padding)])
                pair_masks.append([*([1.0] * real_size), *([0.0] * padding)])
            batch = tokenizer.pad(
                flat_features,
                padding=True,
                pad_to_multiple_of=8,
                return_tensors="pt",
            )
            batch["labels"] = torch.tensor(labels, dtype=torch.float32)
            batch["pair_mask"] = torch.tensor(pair_masks, dtype=torch.float32)
            batch["real_group_mask"] = torch.tensor(
                [group["real_group"] for group in features], dtype=torch.float32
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
    model.gradient_checkpointing_enable()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=False)
    from legal.training.reranker import cuda_supports_bf16

    bf16 = cuda_supports_bf16()
    arguments = TrainingArguments(
        output_dir=str(output_path),
        num_train_epochs=1.0,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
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
        dataloader_num_workers=0,
        gradient_checkpointing=True,
    )
    collator = GroupCollator()

    class GroupedLCETrainer(Trainer):
        def _get_train_sampler(self, train_dataset=None):
            return SequentialSampler(train_dataset or self.train_dataset)

        def compute_loss(
            self, model, inputs, return_outputs=False, num_items_in_batch=None
        ):
            del num_items_in_batch
            labels = inputs.pop("labels")
            pair_mask = inputs.pop("pair_mask")
            real_group_mask = inputs.pop("real_group_mask")
            outputs = model(**inputs)
            logits = outputs.logits.float().reshape(labels.shape)
            loss = grouped_multi_positive_lce_loss(
                logits,
                labels,
                pair_mask,
                real_group_mask,
                tau=tau,
            )
            return (loss, outputs) if return_outputs else loss

    trainer = GroupedLCETrainer(
        model=model,
        args=arguments,
        train_dataset=GroupDataset(),
        data_collator=collator,
        processing_class=tokenizer,
    )
    result = trainer.train()
    trainer.save_model(str(output_path))
    tokenizer.save_pretrained(str(output_path))
    if collator.seen_slot_ids != slot_ids:
        raise AssertionError("Grouped LCE observed slot order drift")
    if int(trainer.state.global_step) != expected_steps:
        raise AssertionError("Grouped LCE optimizer step drift")
    return {
        "training_mode": "grouped_lce_multi_positive",
        "tau": tau,
        "gpu_count": expected_gpu_count,
        "gpu_names": gpu_names,
        "num_unique_groups": len(groups),
        "num_pairs": sum(len(group.rows) for group in groups),
        "padding_groups": int(plan["padding_count"]),
        "optimizer_steps": int(trainer.state.global_step),
        "group_order_sha256": hash_group_order(real_order),
        "slot_order_sha256": hash_group_order(slot_ids),
        "metrics": {
            str(key): float(value)
            for key, value in result.metrics.items()
            if isinstance(value, (int, float))
        },
    }
