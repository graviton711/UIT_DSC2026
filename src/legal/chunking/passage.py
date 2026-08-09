from __future__ import annotations

from difflib import SequenceMatcher

from legal.utils.models import Document
from legal.utils.text import normalize_text, reference_match_score, tokenize

from .chunking import split_legal_text


def best_passage(
    query: str, document: Document, max_chars: int = 3500, max_content_chars: int | None = None
) -> str:
    content = (
        document.content
        if max_content_chars is None
        else document.content[:max_content_chars]
    )
    query_tokens = set(tokenize(query))
    candidates = split_legal_text(content, max_chars=max_chars)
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
