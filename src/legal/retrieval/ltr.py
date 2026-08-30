"""LTR combiner cho tầng inference — xếp lại head candidates bằng booster LightGBM.

Feature order KHỚP 1:1 với scripts/train_ltr.py: 6 scores của RankedDocument +
11 pair_features (rerank.py). Model file do step `train-ltr` train (OOF gate
+0.3 ròng ĐẠT) và phân phối qua dataset out-rankings vào
`artifacts/ltr_rerank.txt`; bật bằng config `reranker.ltr_model`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from legal.retrieval.rerank import FEATURE_NAMES as PAIR_FEATURE_NAMES
from legal.retrieval.rerank import pair_features
from legal.utils.logging import get_logger
from legal.utils.models import Document, RankedDocument

SCORE_KEYS = (
    "score",
    "lexical_score",
    "dense_score",
    "reference_score",
    "metadata_score",
    "reranker_score",
)
FEATURE_NAMES = list(SCORE_KEYS) + list(PAIR_FEATURE_NAMES)


class LTRRescorer:
    """Booster LightGBM xếp lại head candidates theo query-document features."""

    def __init__(self, model_path: str | Path):
        self.logger = get_logger("retrieval")
        try:
            import lightgbm as lgb
        except ImportError as error:
            raise RuntimeError(
                "reranker.ltr_model cần lightgbm — đã có trong install_deps runtime"
            ) from error
        self.booster = lgb.Booster(model_file=str(model_path))
        self.logger.info("LTR rescorer nạp: %s", model_path)

    def rescore(
        self,
        query: str,
        rows: list[RankedDocument],
        documents_by_id: dict[str, Document],
    ) -> np.ndarray:
        """Điểm LTR cho từng row (thứ tự giữ nguyên so với input)."""
        import pandas as pd

        features = np.zeros((len(rows), len(FEATURE_NAMES)), dtype=np.float32)
        for index, row in enumerate(rows):
            document = documents_by_id.get(row.document_id)
            if document is None:
                continue
            values = [float(getattr(row, key) or 0.0) for key in SCORE_KEYS]
            values.extend(
                float(v)
                for v in pair_features(query, document, float(row.lexical_score))
            )
            features[index] = values
        frame = pd.DataFrame(features, columns=FEATURE_NAMES)
        return np.asarray(self.booster.predict(frame), dtype=np.float32)
