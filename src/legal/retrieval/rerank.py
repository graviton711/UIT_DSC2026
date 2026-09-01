from __future__ import annotations

import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from legal.chunking.metadata import metadata_match_score
from legal.chunking.passage import best_passage
from legal.utils.logging import get_logger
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


QWEN_RERANK_INSTRUCTION = (
    "Given a Vietnamese legal question, retrieve legal documents that directly answer it, "
    "including relevant legal provisions."
)
QWEN_RERANK_PREFIX = (
    '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query '
    'and the Instruct provided. Note that the answer can only be "yes" or "no".'
    '<|im_end|>\n<|im_start|>user\n'
)
QWEN_RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def qwen_reranker_prompt(instruction: str, query: str, passage: str) -> str:
    """Format one Qwen3-Reranker pair before its official yes/no suffix."""
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {passage}"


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
        scores: list[float] = []
        for start in range(0, len(passages), self.batch_size):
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
            scores.extend(_sigmoid(logits).tolist())
        return np.asarray(scores, dtype=np.float32)


class QwenReranker:
    """Qwen3 causal-LM reranker scored by the probability of the `yes` token."""

    def __init__(
        self,
        model_path: str | Path,
        batch_size: int = 2,
        max_length: int = 2048,
        passage_max_chars: int = 10000,
        max_content_chars: int = 1_000_000,
        instruction: str = QWEN_RERANK_INSTRUCTION,
    ):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Cài extra ML bằng: uv sync --extra ml") from exc
        self.torch = torch
        self.batch_size = batch_size
        self.max_length = max_length
        self.passage_max_chars = passage_max_chars
        self.max_content_chars = max_content_chars
        self.instruction = instruction
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_path = str(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, padding_side="left", trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        load_args: dict[str, Any] = {"trust_remote_code": True}
        if self.device.type == "cuda":
            load_args["torch_dtype"] = torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(model_path, **load_args)
        self.model.to(self.device)
        self.model.eval()
        self.prefix_tokens = self.tokenizer.encode(QWEN_RERANK_PREFIX, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(QWEN_RERANK_SUFFIX, add_special_tokens=False)
        self.true_token_id = self.tokenizer("yes", add_special_tokens=False).input_ids[0]
        self.false_token_id = self.tokenizer("no", add_special_tokens=False).input_ids[0]
        self.content_max_length = max_length - len(self.prefix_tokens) - len(self.suffix_tokens)
        if self.content_max_length < 1:
            raise ValueError("max_length quá nhỏ cho Qwen reranker prompt")

    def _encode(self, prompts: list[str]):
        tokenized = self.tokenizer(
            prompts,
            padding=False,
            truncation=True,
            max_length=self.content_max_length,
            return_attention_mask=False,
        )
        input_ids = [
            self.prefix_tokens + ids + self.suffix_tokens for ids in tokenized["input_ids"]
        ]
        return self.tokenizer.pad({"input_ids": input_ids}, padding=True, return_tensors="pt").to(
            self.device
        )

    def score(
        self, query: str, documents: list[Document], retrieval_scores: list[float]
    ) -> np.ndarray:
        del retrieval_scores
        passages = [
            best_passage(
                query,
                document,
                max_chars=self.passage_max_chars,
                max_content_chars=self.max_content_chars,
            )
            for document in documents
        ]
        return self.score_chunks(query, passages)

    def score_chunks(self, query: str, passages: list[str]) -> np.ndarray:
        """Score các passage/chunk đã được chọn sẵn (bởi sparse index)."""
        scores: list[float] = []
        for start in range(0, len(passages), self.batch_size):
            prompts = [
                qwen_reranker_prompt(self.instruction, query, passage)
                for passage in passages[start : start + self.batch_size]
            ]
            started = time.perf_counter()
            encoded = self._encode(prompts)
            with self.torch.inference_mode():
                final_logits = self.model(**encoded).logits[:, -1, :].float()
                yes_no_logits = self.torch.stack(
                    [final_logits[:, self.false_token_id], final_logits[:, self.true_token_id]], dim=1
                )
                probabilities = self.torch.nn.functional.softmax(yes_no_logits, dim=1)[:, 1]
            if self.device.type == "cuda":
                self.torch.cuda.synchronize()
            if start == 0:
                get_logger("retrieval").info(
                    "Qwen batch đầu: %.2fs cho %d passage (seq %d token)",
                    time.perf_counter() - started,
                    len(prompts),
                    encoded["input_ids"].shape[1],
                )
            scores.extend(probabilities.cpu().tolist())
        return np.asarray(scores, dtype=np.float32)


def _resolve_path(value: str | Path, project_root: str | Path | None) -> Path:
    path = Path(value)
    if path.is_absolute() or project_root is None:
        return path
    return Path(project_root) / path


def build_reranker(
    config: dict[str, Any] | None,
    project_root: str | Path | None = None,
) -> FeatureReranker | TransformerReranker | QwenReranker | None:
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
    if reranker_type == "qwen":
        local_model = _resolve_path(config["model_path"], project_root)
        model_path = local_model if local_model.exists() else config["model_path"]
        return QwenReranker(
            model_path,
            batch_size=int(config.get("batch_size", 2)),
            max_length=int(config.get("max_length", 2048)),
            passage_max_chars=int(config.get("passage_max_chars", 10000)),
            max_content_chars=int(config.get("max_content_chars", 1_000_000)),
            instruction=str(config.get("instruction", QWEN_RERANK_INSTRUCTION)),
        )
    raise ValueError(f"Loại reranker không hỗ trợ: {reranker_type}")
