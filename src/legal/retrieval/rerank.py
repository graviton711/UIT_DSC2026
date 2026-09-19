from __future__ import annotations

# Tắt "Loading weights: X%..." khi Transformers materialize model (spam log
# kernel 100+ dòng mỗi lần load). TRANSFORMERS_TQDM_DISABLE chỉ tắt tqdm
# thường; còn thanh này do tqdm trong `modeling_utils` — chặn bằng
# `transformers.utils.logging.disable_progress_bar()` ngay lúc import.
import os as _os

_os.environ.setdefault("TRANSFORMERS_TQDM_DISABLE", "1")
try:
    from transformers.utils import logging as _hf_logging

    _hf_logging.disable_progress_bar()
except ImportError:
    pass  # Transformers chưa cài (unit test env): env var lo phần còn lại
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np

from legal.chunking.metadata import metadata_match_score
from legal.chunking.passage import best_passage
from legal.utils.models import Document
from legal.utils.text import (
    _score_references,
    extract_references,
    normalize_text,
    tokenize,
)

_os.environ.setdefault("TRANSFORMERS_TQDM_DISABLE", "1")

FEATURE_NAMES = [
    "retrieval_score",
    "reference_score",
    "metadata_match",
    "token_recall",
    "token_jaccard",
    "title_recall",
    "sequence_ratio",
    "document_number_exact",
    "article_exact",
    "year_overlap",
    "log_length",
]

_DOC_FEATURE_CACHE: dict[str, tuple] = {}


def _doc_static_features(document: Document) -> tuple:
    """Phần feature KHÔNG phụ thuộc query — cache theo document_id.

    pair_features được gọi ~20K lần trên ~6K docs unique (mỗi dump):
    extract_references quét toàn văn 3 lần/call (2 lần qua searchable property
    join lại mỗi lần truy cập) là chi phí chủ đạo. Memoization thuần — kết
    quả giống hệt. Không cache token set toàn văn (RAM quá lớn cho 6K docs).
    """
    cached = _DOC_FEATURE_CACHE.get(document.document_id)
    if cached is None:
        searchable = document.searchable_text
        cached = (
            frozenset(tokenize(document.title)),
            extract_references(searchable),
            normalize_text(document.title),
            np.log1p(len(document.content)) / 12.0,
        )
        _DOC_FEATURE_CACHE[document.document_id] = cached
    return cached


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float32), -30, 30)
    return 1.0 / (1.0 + np.exp(-values))


def pair_features(query: str, document: Document, retrieval_score: float = 0.0) -> np.ndarray:
    query_tokens = set(tokenize(query))
    document_tokens = set(tokenize(document.searchable_text))
    title_tokens, doc_refs, normalized_title, log_length = _doc_static_features(document)
    intersection = query_tokens & document_tokens
    query_refs = extract_references(query)
    values = [
        float(retrieval_score),
        _score_references(query_refs, doc_refs),
        metadata_match_score(query, document.metadata),
        len(intersection) / max(1, len(query_tokens)),
        len(intersection) / max(1, len(query_tokens | document_tokens)),
        len(query_tokens & title_tokens) / max(1, len(query_tokens)),
        SequenceMatcher(None, normalize_text(query), normalized_title).ratio(),
        float(bool(query_refs["numbers"]) and query_refs["numbers"] <= doc_refs["numbers"]),
        float(bool(query_refs["articles"]) and bool(query_refs["articles"] & doc_refs["articles"])),
        len(query_refs["years"] & doc_refs["years"]) / max(1, len(query_refs["years"])),
        log_length,
    ]
    return np.asarray(values, dtype=np.float32)


class TransformerReranker:
    def __init__(self, model_path: str | Path, batch_size: int = 4, max_length: int = 1024):
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Cài extra ML bằng: uv sync --extra ml") from exc
        self.torch = torch
        self.batch_size = batch_size
        self.max_length = max_length
        model_path = str(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        load_kwargs: dict[str, Any] = {}
        if torch.cuda.is_available():
            load_kwargs["torch_dtype"] = torch.float16
        adapter_config = Path(model_path) / "adapter_config.json"
        if adapter_config.exists():
            try:
                from peft import AutoPeftModelForSequenceClassification
            except ImportError as exc:
                raise RuntimeError("Model là PEFT adapter; cần cài package peft") from exc
            self.model = AutoPeftModelForSequenceClassification.from_pretrained(
                model_path, num_labels=1, **load_kwargs
            )
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_path, trust_remote_code=True, **load_kwargs
            )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def score(
        self, query: str, documents: list[Document], retrieval_scores: list[float]
    ) -> np.ndarray:
        del retrieval_scores
        passages = [best_passage(query, document, max_chars=4500) for document in documents]
        return self._score_passages(query, passages)

    def score_chunks(self, query: str, passages: list[str]) -> np.ndarray:
        """Score các passage/chunk đã được chọn sẵn (bởi sparse index)."""
        return self._score_passages(query, passages)

    def _score_passages(self, query: str, passages: list[str]) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        order = sorted(range(len(passages)), key=lambda index: len(passages[index]))
        scores = np.zeros(len(passages), dtype=np.float32)
        for start in range(0, len(order), self.batch_size):
            batch_indices = order[start : start + self.batch_size]
            batch_passages = [passages[index] for index in batch_indices]
            queries = [query] * len(batch_passages)
            encoded = self.tokenizer(
                queries,
                batch_passages,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with self.torch.inference_mode():
                logits = self.model(**encoded).logits.reshape(-1).float().cpu().numpy()
            scores[batch_indices] = _sigmoid(logits)
        return scores


def _resolve_path(value: str | Path, project_root: str | Path | None) -> Path:
    path = Path(value)
    if path.is_absolute() or project_root is None:
        return path
    return Path(project_root) / path


def build_reranker(
    config: dict[str, Any] | None,
    project_root: str | Path | None = None,
) -> TransformerReranker | None:
    """Build a reranker from the `reranker` config section, or None when disabled.

    Relative model paths are resolved against `project_root`; if the local path
    does not exist, transformer models fall back to the value as a model name
    (Hugging Face hub or an absolute path).
    """

    config = config or {}
    reranker_type = config.get("type", "none")
    if reranker_type == "none":
        return None
    if reranker_type == "transformer":
        local_model = _resolve_path(config["model_path"], project_root)
        if local_model.exists():
            model_path = local_model
        else:
            raw = str(config["model_path"])
            if raw.startswith(("artifacts/", "artifacts\\", "models/", "./", "../")) or Path(raw).is_absolute():
                raise FileNotFoundError(
                    f"reranker.model_path không tồn tại: {local_model} — "
                    "dataset adapter mount/extract sai layout? (vụ eval-v5 19/09: "
                    "zip bung sai tầng nhưng không báo lỗi)"
                )
            model_path = config["model_path"]  # Hub id — để transformers tự tải
        return TransformerReranker(
            model_path,
            batch_size=int(config.get("batch_size", 4)),
            max_length=int(config.get("max_length", 1024)),
        )
    raise ValueError(f"Loại reranker không hỗ trợ: {reranker_type}")
