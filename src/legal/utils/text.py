from __future__ import annotations

import re
import unicodedata

SPACE_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ỹĐđ]+(?:[-/.][0-9A-Za-zÀ-ỹĐđ]+)*", re.UNICODE)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text)).replace("\u00a0", " ")
    return SPACE_RE.sub(" ", text).strip().lower()


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(normalize_text(text))]


DOC_NUMBER_RE = re.compile(
    r"\b\d{1,4}\s*/\s*\d{4}\s*/\s*[A-ZĐa-zđ0-9-]+(?:\s*-\s*[A-ZĐa-zđ0-9-]+)*\b",
    re.IGNORECASE,
)
ARTICLE_RE = re.compile(r"\bđiều\s+(\d+[a-z]?)\b", re.IGNORECASE)
CLAUSE_RE = re.compile(r"\bkhoản\s+(\d+[a-z]?)\b", re.IGNORECASE)
POINT_RE = re.compile(r"\bđiểm\s+([a-zđ])\b", re.IGNORECASE)
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
DOC_TYPE_RE = re.compile(
    r"\b(luật|bộ luật|nghị định|thông tư|quyết định|nghị quyết|chỉ thị|công văn)\b",
    re.IGNORECASE,
)


def extract_references(text: str) -> dict[str, set[str]]:
    normalized = normalize_text(text)
    return {
        "numbers": {SPACE_RE.sub("", item).upper() for item in DOC_NUMBER_RE.findall(text)},
        "articles": {item.lower() for item in ARTICLE_RE.findall(normalized)},
        "clauses": {item.lower() for item in CLAUSE_RE.findall(normalized)},
        "points": {item.lower() for item in POINT_RE.findall(normalized)},
        "years": set(YEAR_RE.findall(normalized)),
        "types": {item.lower() for item in DOC_TYPE_RE.findall(normalized)},
    }


REFERENCE_WEIGHTS = {"numbers": 0.55, "articles": 0.18, "clauses": 0.10, "points": 0.05, "years": 0.07, "types": 0.05}


def _score_references(query_refs: dict[str, set[str]], document_refs: dict[str, set[str]]) -> float:
    score = 0.0
    active_weight = 0.0
    for key, weight in REFERENCE_WEIGHTS.items():
        wanted = query_refs[key]
        if not wanted:
            continue
        active_weight += weight
        score += weight * len(wanted & document_refs[key]) / len(wanted)
    return score / active_weight if active_weight else 0.0


def reference_match_score(query: str, document: str) -> float:
    query_refs = extract_references(query)
    document_refs = extract_references(document)
    return _score_references(query_refs, document_refs)
