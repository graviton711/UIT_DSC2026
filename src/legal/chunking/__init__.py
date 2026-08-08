"""Chunk văn bản pháp luật + metadata có cấu trúc."""

from .chunking import (
    Chunk,
    chunk_documents,
    chunks_fingerprint,
    load_chunks,
    split_legal_text,
)
from .metadata import (
    METADATA_WEIGHTS,
    field_match_ratio,
    metadata_match_score,
    normalize_match_value,
    normalize_title,
    parse_link_metadata,
    strip_diacritics,
    title_from_link,
)
from .passage import best_passage

__all__ = [
    "METADATA_WEIGHTS",
    "Chunk",
    "best_passage",
    "chunk_documents",
    "chunks_fingerprint",
    "field_match_ratio",
    "load_chunks",
    "metadata_match_score",
    "normalize_match_value",
    "normalize_title",
    "parse_link_metadata",
    "split_legal_text",
    "strip_diacritics",
    "title_from_link",
]
