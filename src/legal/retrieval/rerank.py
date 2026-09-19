from __future__ import annotations

import time
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from legal.chunking.metadata import metadata_match_score
from legal.chunking.passage import best_passage
from legal.utils.logging import get_logger, log_progress
from legal.utils.models import Document
from legal.utils.text import (
    _score_references,
    extract_references,
    normalize_text,
    tokenize,
)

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
LOGGER = get_logger("reranker")


@dataclass(frozen=True)
class PassageScoreBatch:
    """Raw and sigmoid scores for passages in their original input order."""

    raw_logits: np.ndarray
    sigmoid_scores: np.ndarray


def _doc_static_features(document: Document) -> tuple:
    """Phần feature KHÔNG phụ thuộc query — cache theo document_id.

    pair_features được gọi ~20K lần trên ~6K docs unique (dump LTR):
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


class FeatureReranker:
    def __init__(self, model_path: str | Path):
        payload = joblib.load(model_path)
        self.model = payload["model"] if isinstance(payload, dict) else payload

    def score(
        self, query: str, documents: list[Document], retrieval_scores: list[float]
    ) -> np.ndarray:
        features = np.vstack(
            [pair_features(query, document, score) for document, score in zip(documents, retrieval_scores)]
        )
        if hasattr(self.model, "predict_proba"):
            return np.asarray(self.model.predict_proba(features)[:, 1], dtype=np.float32)
        return _sigmoid(np.asarray(self.model.decision_function(features), dtype=np.float32))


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
        started = time.perf_counter()
        LOGGER.info(
            "Reranker init: model=%s, batch_size=%d, max_length=%d, cuda=%s, gpus=%d",
            model_path,
            batch_size,
            max_length,
            torch.cuda.is_available(),
            torch.cuda.device_count() if torch.cuda.is_available() else 0,
        )
        tokenizer_started = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        LOGGER.info("Reranker tokenizer ready sau %.1fs", time.perf_counter() - tokenizer_started)
        load_kwargs: dict[str, Any] = {}
        if torch.cuda.is_available():
            load_kwargs["torch_dtype"] = torch.float16
        adapter_config = Path(model_path) / "adapter_config.json"
        weights_started = time.perf_counter()
        LOGGER.info(
            "Reranker materialize weights: source=%s, peft_adapter=%s",
            model_path,
            adapter_config.exists(),
        )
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
        LOGGER.info("Reranker weights materialized sau %.1fs", time.perf_counter() - weights_started)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        move_started = time.perf_counter()
        LOGGER.info("Reranker move model -> %s", self.device)
        self.model.to(self.device)
        self.model.eval()
        memory = ""
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(self.device) / (1024**3)
            reserved = torch.cuda.memory_reserved(self.device) / (1024**3)
            memory = f", cuda_allocated={allocated:.2f}GiB, cuda_reserved={reserved:.2f}GiB"
        LOGGER.info(
            "Reranker ready sau %.1fs (move=%.1fs%s)",
            time.perf_counter() - started,
            time.perf_counter() - move_started,
            memory,
        )

    def score(
        self, query: str, documents: list[Document], retrieval_scores: list[float]
    ) -> np.ndarray:
        del retrieval_scores
        passages = [best_passage(query, document, max_chars=4500) for document in documents]
        return self._score_passages(query, passages)

    def score_chunks(self, query: str, passages: list[str]) -> np.ndarray:
        """Score các passage/chunk đã được chọn sẵn (bởi sparse index)."""
        return self._score_passages(query, passages)

    def score_chunks_raw(self, query: str, passages: list[str]) -> np.ndarray:
        """Return unmodified model logits in the supplied passage order.

        D1 mining needs the latent score rather than a value reconstructed from
        clipped sigmoid probabilities. Exceptions intentionally propagate so a
        challenger can never fall back to sparse scores.
        """

        return self._score_passages_raw(query, passages)

    def score_chunks_with_logits(
        self, query: str, passages: list[str]
    ) -> PassageScoreBatch:
        """Return raw logits and legacy sigmoid scores from one model pass."""

        raw_logits = self._score_passages_raw(query, passages)
        return PassageScoreBatch(raw_logits=raw_logits, sigmoid_scores=_sigmoid(raw_logits))

    def _score_passages(self, query: str, passages: list[str]) -> np.ndarray:
        return _sigmoid(self._score_passages_raw(query, passages))

    def _score_passages_raw(self, query: str, passages: list[str]) -> np.ndarray:
        logits_out: list[float] = []
        total_batches = (len(passages) + self.batch_size - 1) // self.batch_size
        started = time.perf_counter()
        last_heartbeat = started
        for batch_index, start in enumerate(
            range(0, len(passages), self.batch_size), start=1
        ):
            batch_passages = passages[start : start + self.batch_size]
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
            logits_out.extend(np.asarray(logits, dtype=np.float32).tolist())
            now = time.perf_counter()
            if now - last_heartbeat >= 60.0:
                log_progress(
                    LOGGER,
                    "reranker batches",
                    batch_index,
                    total_batches,
                    started,
                    extra=f"passages={len(logits_out)}/{len(passages)}, device={self.device}",
                )
                last_heartbeat = now
        return np.asarray(logits_out, dtype=np.float32)


def _resolve_path(value: str | Path, project_root: str | Path | None) -> Path:
    path = Path(value)
    if path.is_absolute() or project_root is None:
        return path
    return Path(project_root) / path


def build_reranker(
    config: dict[str, Any] | None,
    project_root: str | Path | None = None,
) -> FeatureReranker | TransformerReranker | None:
    """Build a reranker from the `reranker` config section, or None when disabled.

    Relative model paths are resolved against `project_root`; if the local path
    does not exist, transformer models fall back to the value as a model name
    (Hugging Face hub or an absolute path).
    """

    config = config or {}
    reranker_type = config.get("type", "none")
    if reranker_type == "none":
        return None
    if reranker_type == "feature":
        model_path = _resolve_path(config["model_path"], project_root)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Chưa có feature reranker tại {model_path}. Hãy chạy lệnh train-feature trước."
            )
        return FeatureReranker(model_path)
    if reranker_type == "transformer":
        local_model = _resolve_path(config["model_path"], project_root)
        model_path = local_model if local_model.exists() else config["model_path"]
        return TransformerReranker(
            model_path,
            batch_size=int(config.get("batch_size", 4)),
            max_length=int(config.get("max_length", 1024)),
        )
    raise ValueError(f"Loại reranker không hỗ trợ: {reranker_type}")
