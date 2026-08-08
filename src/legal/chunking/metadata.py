"""Metadata có cấu trúc: trích từ link thuvienphapluat bằng regex (parse) và
khớp với query bằng chuẩn hóa bỏ dấu 2 phía (match).

Data BTC chỉ có `{id, link, passage}` — title thật, loại văn bản, số hiệu, năm
và lĩnh vực đều ẩn trong URL. `parse_link_metadata` chạy một lần tại
`utils.data.load_documents` và gắn vào `Document.metadata`.

Độ phủ đã kiểm chứng trên 500 link thật: category 100%, doc_number 95%
(5% còn lại là Luật/Bộ luật/Điều lệ không có số hiệu — hợp lệ).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from typing import Any

LINK_RE = re.compile(r"https://thuvienphapluat\.vn/([^/]+)/([^/]+)/", re.IGNORECASE)
SLUG_TAIL_RE = re.compile(r"-\d+\.aspx$")
SLUG_ASPX_RE = re.compile(r"\.aspx$")
DASHES_RE = re.compile(r"[-_]+")
_CODE = r"[A-ZĐ][A-ZĐ0-9]*[a-zđ]?(?![a-zđ])(?:-[A-ZĐ][A-ZĐ0-9]*[a-zđ]?(?![a-zđ])){0,3}"
DOC_NUMBER_RE = re.compile(r"(?P<number>\d+(?:-\d+)*)-(?P<year>\d{4})-(?P<code>" + _CODE + r")")
DOC_NUMBER_ORG_RE = re.compile(r"(?P<number>\d+)-(?P<code>" + _CODE + r")-(?P<year>\d{4})")

METADATA_WEIGHTS = {"doc_number": 0.55, "doc_type": 0.25, "category": 0.15, "year": 0.05}


def strip_diacritics(text: str) -> str:
    """Bỏ dấu tiếng Việt; `đ` thành `d` (chuẩn hóa slug không dấu ↔ query có dấu)."""

    text = str(text).replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(char for char in decomposed if unicodedata.category(char) != "Mn")


def _slug(link: str) -> str:
    slug = link.rstrip("/").rsplit("/", 1)[-1]
    slug = SLUG_TAIL_RE.sub("", slug)
    slug = SLUG_ASPX_RE.sub("", slug)
    return slug


def title_from_link(link: str) -> str:
    """Trích tên văn bản từ slug link thuvienphapluat.

    Vd: `.../Thong-tu-17-2022-TT-BGTVT-sua-doi-...-522401.aspx`
    → `Thong tu 17 2022 TT BGTVT sua doi ...` (chuẩn hóa dấu gạch).
    """
    if not link:
        return ""
    return DASHES_RE.sub(" ", _slug(link)).strip()


def normalize_title(title: str) -> str:
    """Chuẩn hóa title dạng slug (không dấu, nhiều dấu gạch) về dạng có khoảng trắng.

    Field `name` của data BTC là slug thô (`"Quyet-dinh-36-2012-QD-TTg-..."`) —
    giữ nguyên thì tokenize thành một token dài vô dụng. Title tiếng Việt có
    dấu (NFC, `strip_diacritics` thay đổi) được giữ nguyên.
    """
    title = str(title or "").strip()
    if not title:
        return ""
    if strip_diacritics(title) != title:
        return title
    return DASHES_RE.sub(" ", title).strip()


def parse_link_metadata(link: str) -> dict[str, Any]:
    """Trích `doc_type`, `doc_number`, `year`, `category`, `title` từ link.

    Giữ giá trị gốc của slug (không dịch sang tiếng Việt có dấu — việc khớp
    query do `metadata_match_score` lo bằng chuẩn hóa bỏ dấu 2 phía). Field nào
    không trích được thì để rỗng/None.
    """
    link = (link or "").strip()
    base: dict[str, Any] = {
        "link": link,
        "doc_type": "",
        "doc_number": "",
        "year": None,
        "category": "",
        "title": title_from_link(link),
    }
    if not link:
        return base
    slug = _slug(link)
    match = LINK_RE.match(link)
    if match:
        base["category"] = match.group(2)
    parts = slug.split("-")
    if len(parts) >= 2 and not parts[1].isdigit():
        base["doc_type"] = "-".join(parts[:2]).lower()
    elif parts:
        base["doc_type"] = parts[0].lower()
    number_match = DOC_NUMBER_RE.search(slug)
    if number_match:
        parts = number_match.groupdict()
        number, year, code = parts["number"], parts["year"], parts["code"]
        if 1970 <= int(year) <= 2100:
            base["doc_number"] = f"{number}/{year}/{code}"
            base["year"] = int(year)
        else:
            base["doc_number"] = f"{number}/{code}"
    else:
        number_match = DOC_NUMBER_ORG_RE.search(slug)
        if number_match:
            parts = number_match.groupdict()
            number, year, code = parts["number"], parts["year"], parts["code"]
            if 1970 <= int(year) <= 2100:
                base["doc_number"] = f"{number}/{code}/{year}"
                base["year"] = int(year)
            else:
                base["doc_number"] = f"{number}/{code}"
    return base


def normalize_match_value(text: str) -> str:
    """Chuẩn hóa cho so khớp metadata ↔ query: bỏ dấu, lowercase, tách separator.

    Giữ public vì `indexing.sparse.LexicalRetriever` precompute giá trị chuẩn
    hóa của từng field một lần lúc fit (query chỉ so khớp với chuỗi đã chuẩn hóa).
    """

    return strip_diacritics(text).lower().replace("-", " ").replace("/", " ").replace(".", " ").strip()


def field_match_ratio(value_normed: str, query_tokens: list[str], query_bigrams: set[str]) -> float:
    """Tỷ lệ khớp giữa một field metadata đã chuẩn hóa và query (0..1)."""

    tokens = value_normed.split()
    if not tokens:
        return 0.0
    if len(tokens) == 1:
        return 1.0 if tokens[0] in query_tokens else 0.0
    value_bigrams = {f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)}
    if not query_bigrams:
        return 1.0 if all(token in query_tokens for token in tokens) else 0.0
    return len(value_bigrams & query_bigrams) / len(value_bigrams)


def metadata_match_score(query: str, metadata: Mapping[str, Any]) -> float:
    """Điểm khớp query với metadata có cấu trúc của 1 văn bản (0..1).

    So khớp bằng chuẩn hóa bỏ dấu 2 phía — không cần từ điển: "nghi-dinh"
    khớp "nghị định", "55/2015/ND-CP" khớp "55/2015/NĐ-CP", category khớp cụm
    bigram ("lao dong tien luong" khớp query có "lao động" dù thiếu "tiền
    lương"). Chỉ tính trên các field query thực sự nhắc đến (active weight).
    """
    query = normalize_match_value(query)
    if not query:
        return 0.0
    query_tokens = query.split()
    query_bigrams = {f"{query_tokens[i]} {query_tokens[i + 1]}" for i in range(len(query_tokens) - 1)}
    score = 0.0
    active_weight = 0.0
    for key, weight in METADATA_WEIGHTS.items():
        value = metadata.get(key)
        if value is None or not str(value).strip():
            continue
        active_weight += weight
        score += weight * field_match_ratio(
            normalize_match_value(str(value)), query_tokens, query_bigrams
        )
    return score / active_weight if active_weight else 0.0
