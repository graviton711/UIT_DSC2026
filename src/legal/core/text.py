from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

from .data import Document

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


def reference_match_score(query: str, document: str) -> float:
    query_refs = extract_references(query)
    document_refs = extract_references(document)
    weights = {"numbers": 0.55, "articles": 0.18, "clauses": 0.10, "points": 0.05, "years": 0.07, "types": 0.05}
    score = 0.0
    active_weight = 0.0
    for key, weight in weights.items():
        wanted = query_refs[key]
        if not wanted:
            continue
        active_weight += weight
        score += weight * len(wanted & document_refs[key]) / len(wanted)
    return score / active_weight if active_weight else 0.0


ARTICLE_BOUNDARY_RE = re.compile(r"(?im)(?=^\s*(?:điều\s+\d+[a-z]?\b|chương\s+[ivxlcdm\d]+\b))")


def split_legal_text(text: str, max_chars: int = 3500, overlap_chars: int = 250) -> list[str]:
    text = str(text).strip()
    if not text:
        return [""]
    sections = [part.strip() for part in ARTICLE_BOUNDARY_RE.split(text) if part.strip()]
    if not sections:
        sections = [text]
    chunks: list[str] = []
    for section in sections:
        if len(section) <= max_chars:
            chunks.append(section)
            continue
        start = 0
        while start < len(section):
            end = min(len(section), start + max_chars)
            if end < len(section):
                boundary = section.rfind(". ", start + max_chars // 2, end)
                if boundary > start:
                    end = boundary + 1
            chunks.append(section[start:end].strip())
            if end >= len(section):
                break
            start = max(start + 1, end - overlap_chars)
    return chunks or [text]


def best_passage(query: str, document: Document, max_chars: int = 3500) -> str:
    query_tokens = set(tokenize(query))
    candidates = split_legal_text(document.content, max_chars=max_chars)
    best = candidates[0]
    best_score = -1.0
    for passage in candidates:
        passage_tokens = set(tokenize(passage))
        overlap = len(query_tokens & passage_tokens) / max(1, len(query_tokens))
        refs = reference_match_score(query, f"{document.title}\n{passage}")
        sequence = SequenceMatcher(None, normalize_text(query), normalize_text(passage[:1000])).ratio()
        score = 0.60 * overlap + 0.35 * refs + 0.05 * sequence
        if score > best_score:
            best_score = score
            best = passage
    prefix = document.title.strip()
    return f"{prefix}\n{best}".strip()[: max_chars + len(prefix) + 1]
