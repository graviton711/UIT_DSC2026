"""Train reranker LoRA trên sentence-transformers CrossEncoderTrainer.

Migrate 17/09 từ custom Trainer (LambdaNDCG tay + whole-group sampler +
collator + DDP-shard) sang ST: xóa 3 failure class PEFT+GC+DDP gây
"element 0 of tensors does not require grad" trên kernel. Loss: bce (champion)
/ lambdaloss / listnet — ST tự xử lý group (listwise dataset 1 row/câu),
mini_batch_size thay group sampler, DDP/fp16/GC native.
"""

from __future__ import annotations

import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Any

# Tắt tqdm progress bar khi load model weights (spam log kernel 100+ dòng).
os.environ.setdefault("TRANSFORMERS_TQDM_DISABLE", "1")

logger = logging.getLogger("legal.training.reranker")

#: Loss listwise theo group câu — dataset 1 row/câu `(query, docs[], labels[])`.
LISTWISE_LOSSES = ("listnet", "lambdaloss")

#: Default duy nhất cho mọi knob train (cli resolve() và signature đều trỏ vào
#: đây; production.yaml override khi cần). Debug flags (max-steps/max-train-
#: samples/resume) mặc định TẮT — không nhét vào yaml.
TRAIN_DEFAULTS: dict[str, Any] = {
    "base_model": "BAAI/bge-reranker-v2-m3",
    "epochs": 2.0,
    "max_length": 768,
    "batch_size": 1,
    "gradient_accumulation_steps": 16,
    "max_steps": -1,
    "max_train_samples": None,
    "resume": False,
    "save_steps": None,
    "save_total_limit": 2,
    "best_checkpoint": True,
    "gradient_checkpointing": False,
    "pos_per_question": None,
    "neg_hard_per_question": None,
    "neg_random_per_question": None,
    "pos_per_doc": None,
    "upsample_multi": None,
    "doc_level": False,
    "doc_chunk_cap": 3,
    "learning_rate": 2e-4,
    "eval_fraction": 0.05,
    "loss": "bce",
    "forbidden_question_ids": None,
    "warmup_ratio": 0.1,
    "weight_decay": 0.01,
    "lr_scheduler_type": "cosine",
    "logging_steps": 10,
}

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["query", "key", "value"]


def _cap_pairs_per_question(
    rows: list[dict[str, Any]],
    pos_per_question: int | None,
    neg_hard_per_question: int | None,
    neg_random_per_question: int | None,
    pos_per_doc: int | None = None,
) -> list[dict[str, Any]]:
    """Giữ tối đa P positive + H hard negative + R random negative mỗi câu.

    Duy trì 100% coverage câu thay vì cắt ngang file (`--max-train-samples`).
    Hard negatives sort theo `retrieval_score` DESC rồi giữ H đầu.

    Ngữ nghĩa cap (khớp phía mine: `cap_pos=None` = giữ TẤT CẢ gold):
    - ``None``  = KHÔNG cap (giữ hết nhóm đó)
    - ``0``     = bỏ hết nhóm đó
    - ``N > 0`` = giữ N đầu

    `pos_per_doc` (mới 20/09): dedup positive theo document — giữ N chunk đầu
    của MỖI gold doc (file mine xếp best-first nên chunk đầu = best chunk của
    doc). `pos_per_doc=1` = best-chunk-per-gold-doc: mọi gold doc đều được học
    làm pos (v5/v6 `cap_pos=1` chỉ giữ đúng 1 chunk của doc hạng nhất → gold
    thứ 2+ của câu multi-gold vô hình với training). Áp dụng TRƯỚC
    `pos_per_question` (cap số doc). `None` = giữ hành vi cũ từng row.

    BUG 19/09: bản cũ hiểu ``None`` = "bỏ hết" → tổ hợp `pos_per_question=None`
    + `neg_hard_per_question=5` (step lambda/BCE-v4) làm **rơi toàn bộ
    positive**: train set 0 pos/30.359 neg → pos_weight 30359 → BCE học đoán 0
    (loss 0.0002) / LambdaNDCG tay trả hằng số 0 → backward "does not require
    grad" trên kernel (crash tốn 2 ngày, không phải lỗi custom Trainer).
    """
    if (
        pos_per_question is None
        and neg_hard_per_question is None
        and neg_random_per_question is None
        and pos_per_doc is None
    ):
        return rows
    by_question: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_question.setdefault(row["question_id"], []).append(row)
    kept: list[dict[str, Any]] = []
    for index, group in enumerate(by_question.values()):
        positives = [row for row in group if int(row["label"])]
        if pos_per_doc is not None:
            # Dedup theo doc, giữ N chunk đầu mỗi doc (file mine best-first).
            # Row thiếu document_id (test cũ) → mỗi row một nhóm (không dedup).
            per_doc: dict[str, list[dict[str, Any]]] = {}
            for position, row in enumerate(positives):
                key = row.get("document_id")
                if key is None:
                    key = f"\0row{index}#{position}"
                per_doc.setdefault(str(key), []).append(row)
            positives = [
                row
                for members in per_doc.values()
                for row in members[:pos_per_doc]
            ]
        hard = [row for row in group if not int(row["label"]) and row.get("retrieval_score", 0.0) > 0]
        random_neg = [row for row in group if not int(row["label"]) and row.get("retrieval_score", 0.0) == 0]
        kept.extend(positives if pos_per_question is None else positives[:pos_per_question])
        if neg_hard_per_question is None:
            kept.extend(hard)
        else:
            hard.sort(key=lambda row: row.get("retrieval_score", 0.0), reverse=True)
            kept.extend(hard[:neg_hard_per_question])
        kept.extend(random_neg if neg_random_per_question is None else random_neg[:neg_random_per_question])
    return kept


def _upsample_multi_gold(rows: list[dict[str, Any]], factor: int | None) -> list[dict[str, Any]]:
    """Lặp lại toàn bộ rows của câu multi-gold (RFS-style, 20/09).

    Câu có >1 gold DOCUMENT khác nhau (multi-gold thật, không phải nhiều chunk
    cùng doc) được lặp nguyên group (pos + neg — giữ tỉ lệ, chỉ tăng tần suất
    như Repeat Factor Sampling của LVIS). Áp dụng SAU `_split_eval` nên chỉ
    train phình, eval giữ nguyên (không leak, không bias chọn checkpoint).
    `factor=None`/`1` = tắt. Row thiếu `document_id` → coi như single (an toàn).
    """
    if not factor or factor <= 1:
        return rows
    by_question: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for row in rows:
        qid = str(row["question_id"])
        if qid not in by_question:
            by_question[qid] = []
            order.append(qid)
        by_question[qid].append(row)
    out: list[dict[str, Any]] = []
    for qid in order:
        group = by_question[qid]
        gold_docs = {
            str(row.get("document_id", ""))
            for row in group
            if int(row["label"])
        }
        gold_docs.discard("")
        out.extend(group)
        if len(gold_docs) > 1:
            out.extend(group * (int(factor) - 1))
    return out


def _best_checkpoint_args(has_eval: bool, enabled: bool) -> dict[str, Any]:
    """Args chọn checkpoint tốt nhất theo eval-loss (fix 20/09).

    Bài học v6: eval-loss phẳng từ giữa epoch mà train tiếp → overfit nhẹ,
    weights cuối tệ hơn best; `save_total_limit=2` lại xóa hết checkpoint giữa
    nên không cứu được. Bật `load_best_model_at_end` thì HF giữ lại checkpoint
    best (miễn xóa) mà không tốn thêm disk. Không có eval split → tắt (HF crash
    nếu bật mà thiếu eval_strategy).
    """
    if not (has_eval and enabled):
        return {"load_best_model_at_end": False}
    # Giữ eval_loss (21/09: đã điều tra chuyển sang ranking metric — ST
    # CrossEncoderTrainer REJECT compute_metrics by design + bỏ qua evaluator
    # param (0 call sites); đường duy nhất là callback hack version-fragile.
    # Chưa có bằng chứng eval_loss misselect (v7/v10a bests đều sensical);
    # gate eval-v* downstream đã là metric-ranked nên defense-in-depth đủ.)
    return {
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
    }


def _assert_no_leak(train_qids, eval_qids, forbidden: set[str] | None) -> None:
    if not forbidden:
        return
    banned = {str(qid) for qid in forbidden}
    leaked = ({str(qid) for qid in train_qids} | {str(qid) for qid in eval_qids}) & banned
    if leaked:
        sample = sorted(leaked)[:5]
        raise ValueError(f"{len(leaked)} câu dev lọt train/eval (vd {sample})")


def cuda_supports_bf16() -> bool:
    """True khi GPU có tensor-cores bf16 (Ampere+, sm>=80).

    `torch.cuda.is_bf16_supported()` trả True cả trên T4 (chỉ check
    driver/CUDA) — bật bf16-autocast ở đó làm mọi fused SDPA backend từ chối
    Q/K/V bf16 → rớt MATH chậm ~3× (log kernel 18/09). Gate theo compute
    capability mới đúng; fallback an toàn = fp16/fp32.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        major, _ = torch.cuda.get_device_capability()
        return bool(major >= 8 and torch.cuda.is_bf16_supported())
    except Exception:  # noqa: BLE001 — driver lạ: về fp16/fp32 an toàn
        return False


def _load_pairs(pairs_path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(pairs_path).open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise ValueError("File pair rỗng")
    return rows


def _split_eval(
    rows: list[dict[str, Any]], eval_fraction: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Tách eval held-out theo question_id (mặc định 5%), deterministic."""
    if not eval_fraction or eval_fraction <= 0 or len(rows) < 2:
        return rows, []
    unique_qids = sorted({str(row["question_id"]) for row in rows})
    rng = random.Random(seed)
    rng.shuffle(unique_qids)
    n_eval = max(1, int(len(unique_qids) * eval_fraction))
    eval_qids = set(unique_qids[:n_eval])
    eval_rows = [row for row in rows if str(row["question_id"]) in eval_qids]
    train_rows = [row for row in rows if str(row["question_id"]) not in eval_qids]
    if not train_rows or not eval_rows:
        return rows, []
    return train_rows, eval_rows


def _to_bce_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flat pairs — BinaryCrossEntropyLoss: 2 cột text + label."""
    return [
        {"sentence_1": row["query"], "sentence_2": row["passage"], "label": float(row["label"])}
        for row in rows
    ]


def _to_listwise_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Gom pairs theo question_id → (query, docs[], labels[]) — 1 row/câu.

    ST loss (Lambda/ListNet) nhận ragged docs tự nhiên; multi-pos giữ nguyên.
    Bỏ group không có positive (loss listwise không định nghĩa).
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for row in rows:
        qid = str(row["question_id"])
        if qid not in groups:
            groups[qid] = []
            order.append(qid)
        groups[qid].append(row)
    records: list[dict[str, Any]] = []
    for qid in order:
        members = groups[qid]
        if not any(int(member["label"]) for member in members):
            continue
        records.append(
            {
                "query": members[0]["query"],
                "docs": [member["passage"] for member in members],
                "labels": [float(member["label"]) for member in members],
            }
        )
    return records


#: sentence-transformers version mà DocLambdaLoss sao tail math — upgrade ST
#: là test version-pin fail, re-audit trước khi đổi số này.
ST_LAMBDA_PINNED = "5.6.1"

_DOC_LAMBDA_CLASS: type | None = None


def _to_doc_listwise_rows(
    rows: list[dict[str, Any]], chunk_cap: int | None = None
) -> list[dict[str, Any]]:
    """Gom chunk-pairs → 1 row/câu, mỗi doc = list chunk + label doc thật.

    Label doc = max label chunk (pos mine theo gold-doc nên doc có chunk pos
    = gold-membership thật, không suy diễn — hết mâu thuẫn 94.3% §7l).
    Giữ thứ tự window (mine best-first). Bỏ group không có doc gold (loss
    listwise không định nghĩa). Row thiếu document_id (test cũ) → mỗi row
    một doc (không gom). chunk_cap giữ N chunk đầu/doc lúc train (khống chế
    cost ~v9); None = giữ hết.
    """
    if chunk_cap is not None and chunk_cap < 1:
        raise ValueError(f"chunk_cap phải >= 1 hoặc None, nhận {chunk_cap!r}")
    by_question: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for position, row in enumerate(rows):
        qid = str(row["question_id"])
        entry = by_question.get(qid)
        if entry is None:
            entry = by_question[qid] = {"query": row["query"], "docs": {}, "order": []}
            order.append(qid)
        key = row.get("document_id")
        key = str(key) if key is not None else f"\0row#{position}"
        bucket = entry["docs"].get(key)
        if bucket is None:
            bucket = entry["docs"][key] = {"chunks": [], "label": 0.0}
            entry["order"].append(key)
        bucket["chunks"].append(row["passage"])
        bucket["label"] = max(bucket["label"], float(row["label"]))
    records: list[dict[str, Any]] = []
    for qid in order:
        entry = by_question[qid]
        keys = entry["order"]
        labels = [entry["docs"][key]["label"] for key in keys]
        if not any(label > 0 for label in labels):
            continue
        chunks = [entry["docs"][key]["chunks"] for key in keys]
        if chunk_cap is not None:
            chunks = [group[:chunk_cap] for group in chunks]
        records.append({"query": entry["query"], "docs": chunks, "labels": labels})
    return records


def _doc_lambda_loss_class() -> type:
    """Subclass ST LambdaLoss với max-pool doc — lazy import (không đòi ST
    lúc import module, cùng pattern lazy như train fn)."""
    global _DOC_LAMBDA_CLASS
    if _DOC_LAMBDA_CLASS is None:
        import torch
        from sentence_transformers.cross_encoder.losses import LambdaLoss
        from sentence_transformers.cross_encoder.losses.lambda_loss import (
            NDCGLoss1Scheme,
        )
        from sentence_transformers.util import batch_to_device

        class DocLambdaLoss(LambdaLoss):
            """LambdaNDCG trên ĐIỂM DOC = max qua chunk (MIL max-pool).

            ST LambdaLoss chấm 1 text/ứng viên — forward của nó không có chỗ
            móc pooling nên override tại đây: forward flat (query, chunk)
            theo mini-batches (giữ pattern ST) → max-pool mỗi doc (gradient
            chỉ vào chunk tốt nhất) → tail math ST 5.6.1 y hệt (copy, test
            parity khóa + version-pin).

            inputs = (queries, docs_chunks: list[list[str]]),
            labels = list[Tensor] nhãn doc (1 tensor/câu).
            """

            def __init__(self, model, mini_batch_size: int = 32, **kwargs):
                super().__init__(model, mini_batch_size=mini_batch_size, **kwargs)

            def forward(self, inputs, labels, prompt=None, task=None):
                from torch import Tensor

                if isinstance(labels, Tensor):
                    raise TypeError(
                        "DocLambdaLoss cần list nhãn doc mỗi câu, nhận 1 giá trị/câu."
                    )
                if len(inputs) != 2:
                    raise ValueError(
                        "DocLambdaLoss cần 2 inputs (queries, docs_chunks), "
                        f"nhận {len(inputs)}."
                    )
                queries, docs_chunks = inputs
                docs_per_query = [len(docs) for docs in docs_chunks]
                if docs_per_query != [len(lbls) for lbls in labels]:
                    raise ValueError(
                        f"Số doc/câu ({docs_per_query}) lệch số nhãn "
                        f"({[len(lbls) for lbls in labels]})."
                    )
                pairs = [
                    (query, chunk)
                    for query, docs in zip(queries, docs_chunks)
                    for chunks in docs
                    for chunk in chunks
                ]
                chunk_counts = [
                    [len(chunks) for chunks in docs] for docs in docs_chunks
                ]
                mini_batch_size = self.mini_batch_size or 32
                if mini_batch_size <= 0:
                    mini_batch_size = len(pairs)
                logits_list = []
                for start in range(0, len(pairs), mini_batch_size):
                    tokens = self.model.preprocess(
                        pairs[start : start + mini_batch_size],
                        prompt=prompt,
                        task=task,
                    )
                    tokens = batch_to_device(tokens, self.model.device)
                    logits = self.model(tokens)["scores"].view(-1)
                    logits_list.append(logits)
                chunk_logits = torch.cat(logits_list, dim=0).float()
                chunk_logits = self.activation_fn(chunk_logits)
                # Max-pool mỗi doc — tail dưới nhận điểm doc như ST nhận điểm text.
                sizes = [n for counts in chunk_counts for n in counts]
                doc_logits = torch.stack(
                    [part.max() for part in torch.split(chunk_logits, sizes)]
                )
                # ---- Tail math copy từ ST 5.6.1 LambdaLoss.forward (dòng
                # 272-328), chỉ đổi `logits` chunk → `doc_logits` + đếm theo
                # doc. Test parity + version-pin khóa exactness. ----
                batch_size = len(queries)
                max_docs = max(docs_per_query)
                logits_matrix = torch.full(
                    (batch_size, max_docs), -1e16, device=self.model.device
                )
                doc_indices = torch.cat(
                    [torch.arange(len(docs)) for docs in docs_chunks], dim=0
                )
                batch_indices = torch.repeat_interleave(
                    torch.arange(batch_size), torch.tensor(docs_per_query)
                )
                logits_matrix[batch_indices, doc_indices] = doc_logits
                labels_matrix = torch.full_like(logits_matrix, float("-inf"))
                labels_matrix[batch_indices, doc_indices] = torch.cat(
                    labels, dim=0
                ).float()
                labels_matrix = labels_matrix.to(self.model.device)
                logits_matrix_sorted, indices_pred = logits_matrix.sort(
                    descending=True, dim=-1
                )
                labels_matrix_sorted, _ = labels_matrix.sort(descending=True, dim=-1)
                true_sorted_by_preds = torch.gather(
                    labels_matrix, dim=1, index=indices_pred
                )
                true_diffs = (
                    true_sorted_by_preds[:, :, None] - true_sorted_by_preds[:, None, :]
                )
                padded_pairs_mask = torch.isfinite(true_diffs)
                if not isinstance(self.weighting_scheme, NDCGLoss1Scheme):
                    padded_pairs_mask = padded_pairs_mask & (true_diffs > 0)
                k = self.k or max_docs
                ndcg_at_k_mask = torch.zeros(
                    (max_docs, max_docs), dtype=torch.bool, device=self.model.device
                )
                ndcg_at_k_mask[:k, :k] = 1
                true_sorted_by_preds.clamp_(min=0.0)
                labels_matrix_sorted.clamp_(min=0.0)
                pos_idxs = torch.arange(1, max_docs + 1).to(self.model.device)
                discount = torch.log2(1.0 + pos_idxs.float())[None, :]
                maxDCGs = torch.sum(
                    ((torch.pow(2, labels_matrix_sorted) - 1) / discount)[:, :k],
                    dim=-1,
                ).clamp(min=self.eps)
                gain = (torch.pow(2, true_sorted_by_preds) - 1) / maxDCGs[:, None]
                weights = self.weighting_scheme(gain, discount, true_sorted_by_preds)
                scores_diffs = (
                    logits_matrix_sorted[:, :, None] - logits_matrix_sorted[:, None, :]
                ).clamp(min=-1e8, max=1e8)
                scores_diffs.masked_fill_(torch.isnan(scores_diffs), 0.0)
                weighted_probas = (
                    torch.sigmoid(self.sigma * scores_diffs).clamp(min=self.eps)
                    ** weights
                ).clamp(min=self.eps)
                if self.reduction_log == "natural":
                    losses = torch.log(weighted_probas)
                else:
                    losses = torch.log2(weighted_probas)
                masked_losses = losses[padded_pairs_mask & ndcg_at_k_mask]
                return -torch.mean(masked_losses)

        _DOC_LAMBDA_CLASS = DocLambdaLoss
    return _DOC_LAMBDA_CLASS


def train_transformer_reranker(
    pairs_path: str | Path,
    output_dir: str | Path,
    seed: int,
    base_model: str = TRAIN_DEFAULTS["base_model"],
    epochs: float = TRAIN_DEFAULTS["epochs"],
    max_length: int = TRAIN_DEFAULTS["max_length"],
    batch_size: int = TRAIN_DEFAULTS["batch_size"],
    gradient_accumulation_steps: int = TRAIN_DEFAULTS["gradient_accumulation_steps"],
    max_steps: int = TRAIN_DEFAULTS["max_steps"],
    max_train_samples: int | None = TRAIN_DEFAULTS["max_train_samples"],
    resume: bool = TRAIN_DEFAULTS["resume"],
    save_steps: int | None = TRAIN_DEFAULTS["save_steps"],
    save_total_limit: int = TRAIN_DEFAULTS["save_total_limit"],
    best_checkpoint: bool = TRAIN_DEFAULTS["best_checkpoint"],
    gradient_checkpointing: bool = TRAIN_DEFAULTS["gradient_checkpointing"],
    pos_per_question: int | None = TRAIN_DEFAULTS["pos_per_question"],
    neg_hard_per_question: int | None = TRAIN_DEFAULTS["neg_hard_per_question"],
    neg_random_per_question: int | None = TRAIN_DEFAULTS["neg_random_per_question"],
    pos_per_doc: int | None = TRAIN_DEFAULTS["pos_per_doc"],
    upsample_multi: int | None = TRAIN_DEFAULTS["upsample_multi"],
    doc_level: bool = TRAIN_DEFAULTS["doc_level"],
    doc_chunk_cap: int | None = TRAIN_DEFAULTS["doc_chunk_cap"],
    learning_rate: float = TRAIN_DEFAULTS["learning_rate"],
    eval_fraction: float = TRAIN_DEFAULTS["eval_fraction"],
    loss: str = TRAIN_DEFAULTS["loss"],
    forbidden_question_ids: set[str] | None = TRAIN_DEFAULTS["forbidden_question_ids"],
    warmup_ratio: float = TRAIN_DEFAULTS["warmup_ratio"],
    weight_decay: float = TRAIN_DEFAULTS["weight_decay"],
    lr_scheduler_type: str = TRAIN_DEFAULTS["lr_scheduler_type"],
    logging_steps: int = TRAIN_DEFAULTS["logging_steps"],
) -> None:
    """Fine-tune LoRA reranker trên sentence-transformers CrossEncoderTrainer."""
    if loss not in ("bce", *LISTWISE_LOSSES):
        raise ValueError(f"loss phải là 'bce', 'listnet' hoặc 'lambdaloss', nhận {loss!r}")
    if doc_level and loss != "lambdaloss":
        raise ValueError(
            "doc_level chỉ hỗ trợ loss='lambdaloss' (listnet+doc để sau; "
            f"bce vô nghĩa với max-pool) — nhận loss={loss!r}"
        )
    use_listwise = loss in LISTWISE_LOSSES
    if (use_listwise or doc_level) and max_train_samples is not None:
        raise ValueError("listwise/doc-level cấm --max-train-samples (xé group) — smoke bằng --max-steps")
    logger.info("Objective=%s (bce champion | listwise theo group câu)", loss)
    try:
        import torch
        from peft import LoraConfig, TaskType
        from sentence_transformers.cross_encoder import (
            CrossEncoder,
            CrossEncoderTrainer,
            CrossEncoderTrainingArguments,
        )
        from sentence_transformers.cross_encoder.losses import (
            BinaryCrossEntropyLoss,
            LambdaLoss,
            ListNetLoss,
        )
    except ImportError as exc:
        raise RuntimeError("Cài extra ML bằng: uv sync --extra ml") from exc

    rows = _load_pairs(pairs_path)
    rows = _cap_pairs_per_question(
        rows, pos_per_question, neg_hard_per_question, neg_random_per_question,
        pos_per_doc,
    )
    if max_train_samples is not None and not use_listwise:
        rows = rows[:max_train_samples]
        if not rows:
            raise ValueError("max_train_samples phải lớn hơn 0")
    train_rows, eval_rows = _split_eval(rows, eval_fraction, seed)
    if upsample_multi is not None and upsample_multi > 1:
        n_before = len(train_rows)
        train_rows = _upsample_multi_gold(train_rows, upsample_multi)
        logger.info(
            "Upsample multi-gold ×%d: %d → %d train rows (eval giữ nguyên %d)",
            upsample_multi, n_before, len(train_rows), len(eval_rows),
        )
    _assert_no_leak(
        [row["question_id"] for row in train_rows],
        [row["question_id"] for row in eval_rows],
        forbidden_question_ids,
    )
    n_pos = sum(int(row["label"]) for row in train_rows)
    n_neg = len(train_rows) - n_pos
    if n_pos == 0:
        raise ValueError(
            "Train set 0 positive — cap sai? (None = giữ hết, 0 = bỏ hết; "
            "kiểm tra training.pos_per_question trong config/--override)"
        )
    if n_neg == 0:
        raise ValueError(
            "Train set 0 negative — retrieval_score rơi hết vào nhóm random "
            "(bug 19/09: hardness âm + neg_random=0 cắt sạch) hoặc caps sai? "
            "kiểm tra mine retrieval_score và training.neg_*_per_question"
        )
    logger.info(
        "Nạp %d reranker training pairs (%d positive / %d negative, %d câu eval held-out)",
        len(train_rows),
        n_pos,
        len(train_rows) - n_pos,
        len({row["question_id"] for row in eval_rows}),
    )

    from datasets import Dataset

    if doc_level:
        train_ds = Dataset.from_list(
            _to_doc_listwise_rows(train_rows, doc_chunk_cap)
        )
        eval_dataset = (
            Dataset.from_list(_to_doc_listwise_rows(eval_rows, doc_chunk_cap))
            if eval_rows
            else None
        )
        n_docs = sum(len(r["docs"]) for r in train_ds)
        n_chunks = sum(len(c) for r in train_ds for c in r["docs"])
        logger.info(
            "Doc-level: %d groups / %d docs (TB %.1f/group) / %d chunks "
            "(TB %.1f/doc) — label doc thật, max-pool lúc loss",
            len(train_ds),
            n_docs,
            n_docs / max(1, len(train_ds)),
            n_chunks,
            n_chunks / max(1, n_docs),
        )
    elif use_listwise:
        train_ds = Dataset.from_list(_to_listwise_rows(train_rows))
        eval_dataset = Dataset.from_list(_to_listwise_rows(eval_rows)) if eval_rows else None
    else:
        train_ds = Dataset.from_list(_to_bce_rows(train_rows))
        eval_dataset = Dataset.from_list(_to_bce_rows(eval_rows)) if eval_rows else None
    logger.info(
        "Dataset: %d train rows / %d eval — loss %s",
        len(train_ds),
        len(eval_dataset) if eval_dataset is not None else 0,
        loss,
    )

    # ---- Model + LoRA: path chính thức ST add_adapter (KHÔNG get_peft_model tay —
    # BaseModel.forward truyền BatchEncoding positional, PEFT reject, ST #3916).
    model = CrossEncoder(
        base_model,
        num_labels=1,
        activation_fn=torch.nn.Identity(),  # logits thô — Sigmoid làm ranking collapse
        model_kwargs={"torch_dtype": torch.float32},
    )
    model.max_length = max_length
    model.add_adapter(
        LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            target_modules=LORA_TARGET_MODULES,
            modules_to_save=["classifier"],
        )
    )
    if gradient_checkpointing:
        # enable_input_require_grads + GC SAU adapter; non-reentrant tránh
        # DDP "marked ready twice" (TRL #835).
        model.model.enable_input_require_grads()
        model.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    trainable = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.model.parameters())
    logger.info("Params trainable %d/%d (%.2f%%)", trainable, total, 100.0 * trainable / max(1, total))


    # ---- Loss ----
    positives = sum(int(row["label"]) for row in train_rows)
    negatives = len(train_rows) - positives
    positive_weight = max(1.0, negatives / max(1, positives))
    if loss == "bce":
        loss_fn = BinaryCrossEntropyLoss(model, pos_weight=torch.tensor(positive_weight))
    elif loss == "lambdaloss":
        if doc_level:
            loss_fn = _doc_lambda_loss_class()(model)  # max-pool doc + math Lambda ST
        else:
            loss_fn = LambdaLoss(model)  # NDCGLoss2PPScheme mặc định — mạnh nhất trong paper gốc
    else:
        loss_fn = ListNetLoss(model)
    logger.info("Loss=%s (pos_weight=%.2f nếu BCE)", loss, positive_weight)

    # ---- Trainer: DDP/fp16/GC handled native ----
    bf16 = cuda_supports_bf16()
    if save_steps:
        save_args: dict[str, Any] = {"save_strategy": "steps", "save_steps": int(save_steps)}
    else:
        save_args = {"save_strategy": "epoch"}
    eval_args: dict[str, Any] = {}
    if eval_dataset is not None:
        eval_args = {"eval_strategy": save_args["save_strategy"]}
        if "save_steps" in save_args:
            eval_args["eval_steps"] = save_args["save_steps"]
    best_args = _best_checkpoint_args(eval_dataset is not None, best_checkpoint)
    logger.info(
        "Best-checkpoint=%s (metric=eval_loss, càng thấp càng tốt)",
        best_args["load_best_model_at_end"],
    )
    arguments = CrossEncoderTrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_steps=max_steps,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        lr_scheduler_type=lr_scheduler_type,
        fp16=bool(torch.cuda.is_available() and not bf16),
        bf16=bf16,
        logging_steps=logging_steps,
        ddp_find_unused_parameters=False,
        save_total_limit=save_total_limit,
        report_to="none",
        seed=seed,
        remove_unused_columns=False,
        **save_args,
        **eval_args,
        **best_args,
    )
    trainer = CrossEncoderTrainer(
        model=model,
        args=arguments,
        train_dataset=train_ds,
        eval_dataset=eval_dataset,
        loss=loss_fn,
    )
    started = time.perf_counter()
    trainer.train(resume_from_checkpoint=True if resume else None)
    logger.info(
        "Transformer train runtime %.1fs (%d optimizer steps)",
        time.perf_counter() - started,
        trainer.state.global_step,
    )

    # ---- Save: ST/transformers tự ghi PEFT adapter (adapter_config.json +
    # adapter_model.safetensors) — đúng layout mà TransformerReranker đọc ----
    if os.environ.get("LOCAL_RANK", "0") == "0":
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(output_path))
        model.tokenizer.save_pretrained(str(output_path))
        logger.info("Đã save adapter vào %s", output_path)
    else:
        logger.info("Rank phụ — bỏ qua save adapter (rank 0 đã ghi)")
