from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from .features import pair_features
from .models import Document
from .text import best_passage


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float32), -30, 30)
    return 1.0 / (1.0 + np.exp(-values))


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
            raise RuntimeError("Cài extra ML bằng: pip install -e .[ml]") from exc
        self.torch = torch
        self.batch_size = batch_size
        self.max_length = max_length
        model_path = str(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        adapter_config = Path(model_path) / "adapter_config.json"
        if adapter_config.exists():
            try:
                from peft import AutoPeftModelForSequenceClassification
            except ImportError as exc:
                raise RuntimeError("Model là PEFT adapter; cần cài package peft") from exc
            self.model = AutoPeftModelForSequenceClassification.from_pretrained(model_path)
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_path, trust_remote_code=True
            )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def score(
        self, query: str, documents: list[Document], retrieval_scores: list[float]
    ) -> np.ndarray:
        del retrieval_scores
        passages = [best_passage(query, document, max_chars=4500) for document in documents]
        scores: list[float] = []
        for start in range(0, len(documents), self.batch_size):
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

