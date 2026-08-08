from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import duckdb

from legal.chunking.chunking import Chunk
from legal.utils.logging import get_logger, stage
from legal.utils.models import Document


class ChunkStore:
    """DuckDB chunk store — nơi tầng `chunking` (chunks + metadata) được
    materialize để `retrieval` truy vấn theo document_id / metadata.

    Một file .duckdb chứa 2 bảng:

    * `documents` (document_id PK, title, content, metadata JSON) — bản copy
      dữ liệu source để khai thác tệp rời / metadata mà không cần đọc lại.
    * `chunks` (chunk_id PK, document_id, position, title, content, metadata
      JSON) — đúng output của tầng `chunking` (chia sẻ fingerprint nên không
      bao giờ lệch với index sparse/dense đang được build từ cache).

    Sử dụng database (không phải JSONL như index vector) vì cần truy vấn lọc
    metadata trực tiếp (JSON path) và ngẫu nhiên theo document_id — file base
    và database base là hai hướng bổ sung, không thay thế nhau. Database
    giữ trạng thái dữ liệu "đã qua chunking" nên `legal index-dense` dùng để
    tạo dữ liệu phục vụ giai đoạn sau (index + submission) chạy nhanh hơn.
    """

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)

    def exists(self) -> bool:
        return self.db_path.exists()

    def metadata(self) -> dict[str, Any]:
        """Đọc row metadata của db (chứa fingerprint — không phải data metadata)."""
        if not self.exists():
            return {}
        connection = duckdb.connect(str(self.db_path), read_only=True)
        try:
            rows = connection.execute("SELECT name, value FROM meta").fetchall()
            return {name: value for name, value in rows}
        except duckdb.Error:
            return {}
        finally:
            connection.close()

    def build(self, documents: list[Document], chunks: list[Chunk], fingerprint: str) -> None:
        """Tạo db nếu chưa có hoặc fingerprint khác. Build lại khi fingerprint
        thay đổi; nếu fingerprint giống, chỉ ghi nhận meta bổ sung."""
        logger = get_logger("indexing")
        if self.exists():
            meta = self.metadata()
            if meta.get("fingerprint") == fingerprint:
                logger.info("ChunkStore đã có, fingerprint khớp — bỏ qua build")
                return
            logger.info("Fingerprint cũ khác — rebuild ChunkStore")
            self.db_path.unlink(missing_ok=True)
        logger.info("Tạo ChunkStore: %s (%d docs, %d chunks)", self.db_path, len(documents), len(chunks))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = duckdb.connect(str(self.db_path))
        try:
            with stage(logger, "create schema"):
                connection.execute(
                    """
                    CREATE TABLE meta (name VARCHAR PRIMARY KEY, value VARCHAR);
                    CREATE TABLE documents (
                        document_id VARCHAR PRIMARY KEY,
                        title VARCHAR,
                        content VARCHAR,
                        metadata JSON
                    );
                    CREATE TABLE chunks (
                        chunk_id VARCHAR PRIMARY KEY,
                        document_id VARCHAR,
                        position INTEGER,
                        title VARCHAR,
                        content VARCHAR,
                        metadata JSON
                    );
                    CREATE INDEX chunks_document_id ON chunks (document_id);
                    """
                )
                connection.execute("INSERT INTO meta (name, value) VALUES ('fingerprint', ?)", [fingerprint])
                connection.execute("INSERT INTO meta (name, value) VALUES ('created_at', ?)", [time.strftime("%Y-%m-%dT%H:%M:%S")])
            with stage(logger, "insert documents"):
                connection.executemany(
                    "INSERT INTO documents (document_id, title, content, metadata) VALUES (?, ?, ?, ?)",
                    [
                        (d.document_id, d.title, d.content, json.dumps(d.metadata, ensure_ascii=False))
                        for d in documents
                    ],
                )
            with stage(logger, "insert chunks"):
                connection.executemany(
                    "INSERT INTO chunks (chunk_id, document_id, position, title, content, metadata) VALUES (?, ?, ?, ?, ?, ?)",
                    [
                        (
                            c.chunk_id,
                            c.doc_id,
                            position,
                            c.title,
                            c.content,
                            json.dumps(c.metadata, ensure_ascii=False),
                        )
                        for position, c in enumerate(chunks)
                    ],
                )
            connection.execute("CHECKPOINT")
        finally:
            connection.close()

    def get_documents(self, document_ids: list[str] | None = None) -> list[Document]:
        """Đọc lại documents (đã qua chunking) từ db."""
        connection = duckdb.connect(str(self.db_path), read_only=True)
        try:
            if document_ids:
                query = "SELECT document_id, title, content, metadata FROM documents WHERE document_id = ANY(?) ORDER BY document_id"
                rows = connection.execute(query, [document_ids]).fetchall()
            else:
                rows = connection.execute("SELECT document_id, title, content, metadata FROM documents ORDER BY document_id").fetchall()
            return [
                Document(
                    document_id=str(row[0]),
                    title=str(row[1]),
                    content=str(row[2]),
                    metadata=json.loads(row[3]) if row[3] else {},
                )
                for row in rows
            ]
        finally:
            connection.close()

    def get_chunks(self, document_ids: list[str] | None = None) -> list[Chunk]:
        """Đọc chunks từ db, giữ thứ tự position."""
        connection = duckdb.connect(str(self.db_path), read_only=True)
        try:
            if document_ids:
                query = "SELECT chunk_id, document_id, position, title, content, metadata FROM chunks WHERE document_id = ANY(?) ORDER BY document_id, position"
                rows = connection.execute(query, [document_ids]).fetchall()
            else:
                query = "SELECT chunk_id, document_id, position, title, content, metadata FROM chunks ORDER BY document_id, position"
                rows = connection.execute(query).fetchall()
            return [
                Chunk(
                    chunk_id=str(row[0]),
                    doc_id=str(row[1]),
                    title=str(row[3]),
                    content=str(row[4]),
                    metadata=json.loads(row[5]) if row[5] else {},
                )
                for row in rows
            ]
        finally:
            connection.close()

    def search_document_ids(
        self,
        metadata: dict[str, str] | None = None,
        title_contains: str | None = None,
        limit: int | None = None,
    ) -> list[str]:
        """Lọc document_id theo metadata JSON path (doc_type, category...) hoặc
        substring title — dùng cho retrieval metadata boost và debug."""
        connection = duckdb.connect(str(self.db_path), read_only=True)
        try:
            conditions: list[str] = []
            params: list[Any] = []
            if metadata:
                for key, value in metadata.items():
                    conditions.append(f"json_extract_string(metadata, '$.{key}') = ?")
                    params.append(value)
            if title_contains:
                conditions.append("title ILIKE ?")
                params.append(f"%{title_contains}%")
            where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
            query = f"SELECT document_id FROM documents {where} ORDER BY document_id"
            if limit:
                query += " LIMIT ?"
                params.append(limit)
            return [str(row[0]) for row in connection.execute(query, params).fetchall()]
        finally:
            connection.close()
