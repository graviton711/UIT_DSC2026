from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from legal.utils.io import write_atomic
from legal.utils.logging import get_logger, stage
from legal.utils.models import Document

from .metadata import title_from_link

DEFAULT_MAX_CHARS = 3500
DEFAULT_OVERLAP_CHARS = 250

ARTICLE_BOUNDARY_RE = re.compile(r"(?im)(?=^\s*(?:điều\s+\d+[a-z]?\b|chương\s+[ivxlcdm\d]+\b))")
NUMBERED_BOUNDARY_RE = re.compile(r"(?im)(?=^\s*\d+\.\s)")
HEADING_RE = re.compile(r"^\s*(?:điều\s+\d+[a-z]?\b|chương\s+[ivxlcdm\d]+\b)", re.IGNORECASE)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


def split_legal_text(text: str, max_chars: int = DEFAULT_MAX_CHARS, overlap_chars: int = DEFAULT_OVERLAP_CHARS) -> list[str]:
    """Tách văn bản pháp luật — nguồn duy nhất cho chunking và best_passage.

    Thứ tự ưu tiên: ranh giới Điều/Chương → ranh giới đánh số `^N.` (văn bản
    không có Điều như TCVN/chỉ thị) → cắt theo câu gần nhất khi section quá dài.
    """
    text = str(text).strip()
    if not text:
        return [""]
    sections = [part.strip() for part in ARTICLE_BOUNDARY_RE.split(text) if part.strip()]
    if len(sections) <= 1:
        numbered = [part.strip() for part in NUMBERED_BOUNDARY_RE.split(text) if part.strip()]
        if len(numbered) > 1:
            sections = numbered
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
            chunk = section[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end >= len(section):
                break
            start = max(start + 1, end - overlap_chars)
    return chunks or [text]


def chunk_documents(
    documents: list[Document],
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[Chunk]:
    """Chunk toàn bộ corpus theo ranh giới pháp lý.

    Thứ tự ưu tiên: ranh giới Điều/Chương → ranh giới đánh số `^N.` (văn bản
    không có Điều như TCVN/chỉ thị) → cắt theo câu gần nhất khi section quá dài.
    Passage rỗng bị loại; title lấy từ `Document.title`, fallback slug link.
    """
    chunks: list[Chunk] = []
    for document in documents:
        text = (document.content or "").strip()
        if not text:
            continue
        title = document.title.strip() or title_from_link(str(document.metadata.get("link", "")))
        link = document.metadata.get("link", "")
        for index, part in enumerate(split_legal_text(text, max_chars, overlap_chars)):
            heading = HEADING_RE.match(part)
            start = text.find(part)
            chunks.append(
                Chunk(
                    chunk_id=f"{document.document_id}:{index}",
                    doc_id=document.document_id,
                    title=title,
                    content=part,
                    metadata={
                        "link": link,
                        "char_start": start,
                        "char_end": start + len(part),
                        "heading": heading.group(0).strip() if heading else "",
                    },
                )
            )
    return chunks


def chunks_fingerprint(chunks: list[Chunk], extra: str = "") -> str:
    digest = hashlib.sha256()
    digest.update(extra.encode("utf-8"))
    for chunk in chunks:
        digest.update(chunk.doc_id.encode("utf-8"))
        digest.update(chunk.title.encode("utf-8"))
        digest.update(chunk.content.encode("utf-8"))
    return digest.hexdigest()[:20]


def _documents_fingerprint(documents: list[Document], extra: str) -> str:
    digest = hashlib.sha256()
    digest.update(extra.encode("utf-8"))
    for document in documents:
        digest.update(document.document_id.encode("utf-8"))
        digest.update(document.title.encode("utf-8"))
        digest.update(document.content.encode("utf-8"))
    return digest.hexdigest()[:20]


def load_chunks(
    documents: list[Document],
    chunking: dict[str, Any] | None,
    cache_dir: str | Path | None = None,
) -> tuple[list[Chunk], str]:
    """Chunk corpus, dùng cache JSONL theo fingerprint (nội dung + tham số chunking).

    Trả về `(chunks, fingerprint)`; fingerprint dùng chung cho cache lexical
    (joblib), dense (npz) và store (DuckDB) nên artifact copy giữa các máy đều
    tái dùng được.
    """
    logger = get_logger("chunking")
    max_chars = int(chunking.get("max_chars", DEFAULT_MAX_CHARS)) if chunking else DEFAULT_MAX_CHARS
    overlap_chars = (
        int(chunking.get("overlap_chars", DEFAULT_OVERLAP_CHARS)) if chunking else DEFAULT_OVERLAP_CHARS
    )
    extra = json.dumps({"max_chars": max_chars, "overlap_chars": overlap_chars}, sort_keys=True)
    cache_dir = Path(cache_dir) if cache_dir else None
    cache_path = None
    if cache_dir:
        cache_path = cache_dir / f"chunks_{_documents_fingerprint(documents, extra)}.jsonl"
        if cache_path.exists():
            logger.info("Cache chunks hit: %s", cache_path.name)
            chunks = []
            with cache_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        chunks.append(Chunk(**json.loads(line)))
            logger.info("Đã nạp %d chunks từ cache", len(chunks))
            return chunks, chunks_fingerprint(chunks, extra)
        logger.info("Cache chunks miss, chunk %d documents (%s=%d, overlap=%d)",
                    len(documents), "max_chars", max_chars, overlap_chars)

    with stage(logger, "chunk corpus"):
        chunks = chunk_documents(documents, max_chars=max_chars, overlap_chars=overlap_chars)
    if cache_path:
        logger.info("Ghi cache chunks (%d chunks): %s", len(chunks), cache_path.name)
        write_atomic(
            cache_path,
            lambda path: path.write_text(
                "".join(json.dumps(asdict(chunk), ensure_ascii=False) + "\n" for chunk in chunks),
                encoding="utf-8",
            ),
        )
    return chunks, chunks_fingerprint(chunks, extra)
