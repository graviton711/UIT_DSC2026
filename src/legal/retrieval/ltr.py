"""LTR combiner cho tầng inference — xếp lại head candidates bằng booster LightGBM.

Feature order KHỚP 1:1 với scripts/train_ltr.py: 6 scores của RankedDocument +
11 pair_features (rerank.py) + 6 cross-candidate hierarchy features (lý do:
pattern miss 02/09 — gold "văn bản hướng dẫn/sửa đổi" thua "văn bản mẹ" trên
MỌI score channel 9-10/21 miss tuyệt đối; tín hiệu phân biệt nằm trong title:
số hiệu được nhắc chéo + flag hướng dẫn/sửa đổi + vintage trong nhóm).
Model file do step `train-ltr` train (OOF gate +0.3 ròng ĐẠT) và phân phối qua
dataset out-rankings vào `artifacts/ltr_rerank.txt`; bật bằng config
`reranker.ltr_model`.
"""

from __future__ import annotations

import re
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
CROSS_FEATURE_NAMES = [
    "referenced_by_top40",
    "references_top40",
    "flag_huong_dan",
    "flag_sua_doi",
    "flag_quy_che",
    "year_delta_max",
]
FEATURE_NAMES = list(SCORE_KEYS) + list(PAIR_FEATURE_NAMES) + CROSS_FEATURE_NAMES

_ALNUM_RE = re.compile(r"[^a-z0-9]")
_NUM_YEAR_RE = re.compile(r"(\d+)\s+(\d{4})\b")


def _alnum(text: str) -> str:
    return _ALNUM_RE.sub("", str(text).lower().replace("đ", "d"))


def _doc_number_year(document: Document | None) -> tuple[str, str | None, str | None]:
    """(alnum title, sig chính, sig phụ) — sig = doc_number+year; metadata rỗng
    thì fallback regex từ title (TCVN: doc_number '')."""
    if document is None:
        return "", None, None
    title = document.title or ""
    number = str(document.metadata.get("doc_number", "") or "")
    year = document.metadata.get("year", None)
    year_s = str(int(year)) if year else None
    if not number or not year_s:
        match = _NUM_YEAR_RE.search(title.lower())
        if match:
            number = number or match.group(1)
            year_s = year_s or match.group(2)
    if not number or not year_s:
        return _alnum(title), None, None
    strict = _alnum(number)
    loose = _alnum(f"{number.split('/')[0]}{year_s}")
    return _alnum(title), strict, loose


def cross_candidate_block(documents: list[Document | None]) -> np.ndarray:
    """(n, 6) tín hiệu hierarchy pháp lý giữa candidates CÙNG NHÓM (head-40):

    - referenced_by_top40: số doc khác có title nhắc số hiệu của doc này
      (văn bản mẹ/hướng dẫn bị nhắc tới bởi con của nó)
    - references_top40: doc này nhắc số hiệu của doc khác (con trỏ tới mẹ)
    - flag_huong_dan / flag_sua_doi / flag_quy_che: title chứa cụm tương ứng
    - year_delta_max: year - max(year nhóm) (vintage; 0 khi thiếu year)

    ĐÃ THỬ và BỎ (02/09): contained_by_ratio + family_size (v4) — model không
    dùng, OOF 0.9437; title_jaccard_head1 (v3.1) — backfire qua đúng cấu trúc
    gây bệnh (gold-con chứa title head-1=mẹ → jaccard cao → demote gold-con),
    OOF 0.9437. Chuẩn so mọi variant: tổng OOF tốt nhất (0.9477).
    """
    n = len(documents)
    titles, stricts, looses, years = [], [], [], []
    for document in documents:
        t_alnum, strict, loose = _doc_number_year(document)
        titles.append(t_alnum)
        stricts.append(strict)
        looses.append(loose)
        year = document.metadata.get("year") if document else None
        if year is None and document is not None:
            match = _NUM_YEAR_RE.search(document.title.lower())
            year = int(match.group(2)) if match else None
        years.append(int(year) if year else None)
    max_year = max((y for y in years if y is not None), default=None)
    block = np.zeros((n, len(CROSS_FEATURE_NAMES)), dtype=np.float32)
    for i in range(n):
        referenced = 0
        references = 0
        for j in range(n):
            # GUARD gốc (đừng đổi — v4 vô tình bỏ và trả giá 0.9477→0.9437):
            # doc j không có sig số hiệu-năm → bỏ qua CẢ HAI chiều đếm
            if j == i or stricts[j] is None:
                continue
            if stricts[j] in titles[i] or (looses[j] and looses[j] in titles[i]):
                references += 1
            if stricts[i] and (stricts[i] in titles[j] or (looses[i] and looses[i] in titles[j])):
                referenced += 1
        flags = titles[i]
        block[i] = (
            referenced,
            references,
            1.0 if "huong dan" in flags else 0.0,
            1.0 if "sua doi" in flags else 0.0,
            1.0 if "quy che" in flags else 0.0,
            (years[i] - max_year) if (years[i] is not None and max_year is not None) else 0.0,
        )
    return block


def unique_feature_names() -> list[str]:
    """FEATURE_NAMES có tên trùng (reference/metadata nằm ở cả 2 nhóm) — lightgbm
    mới từ chối feature_name trùng khi tạo Dataset; thêm hậu tố số, thứ tự giữ
    nguyên (names chỉ cosmetic, predict theo vị trí)."""
    seen: dict[str, int] = {}
    names: list[str] = []
    for name in FEATURE_NAMES:
        count = seen.get(name, 0)
        names.append(name if count == 0 else f"{name}#{count}")
        seen[name] = count + 1
    return names


def ltr_feature_matrix(
    query: str,
    rows: list[RankedDocument],
    documents_by_id: dict[str, Document],
) -> np.ndarray:
    """Ma trận 23 features cho các rows của MỘT query (dùng chung rescore + gate OOF)."""
    docs_in_order = [documents_by_id.get(row.document_id) for row in rows]
    cross_block = cross_candidate_block(docs_in_order)
    features = np.zeros((len(rows), len(FEATURE_NAMES)), dtype=np.float32)
    for index, row in enumerate(rows):
        document = docs_in_order[index]
        if document is None:
            continue
        values = [float(getattr(row, key) or 0.0) for key in SCORE_KEYS]
        values.extend(
            float(v)
            for v in pair_features(query, document, float(row.lexical_score))
        )
        values.extend(float(v) for v in cross_block[index])
        features[index] = values
    return features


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

        features = ltr_feature_matrix(query, rows, documents_by_id)
        frame = pd.DataFrame(features, columns=FEATURE_NAMES)
        return np.asarray(self.booster.predict(frame), dtype=np.float32)
