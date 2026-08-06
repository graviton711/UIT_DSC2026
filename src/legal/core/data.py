from __future__ import annotations

import json
import zipfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DOCUMENT_ID_KEYS = ("document_id", "doc_id", "id", "documentId", "docid")
TITLE_KEYS = ("title", "name", "document_title", "tieu_de", "trich_yeu")
CONTENT_KEYS = (
    "passage",
    "content",
    "text",
    "body",
    "full_text",
    "document_text",
    "noi_dung",
    "articles",
    "sections",
)
QUESTION_ID_KEYS = ("id", "question_id", "query_id", "qid")
QUESTION_TEXT_KEYS = ("question", "query", "text", "content", "cau_hoi")
POSITIVE_KEYS = (
    "answer",
    "document_id",
    "doc_id",
    "answer_document_id",
    "gold_document_id",
    "positive_document_id",
    "label",
)


@dataclass(frozen=True)
class Document:
    document_id: str
    title: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def searchable_text(self) -> str:
        metadata_text = " ".join(
            f"{key}: {value}"
            for key, value in self.metadata.items()
            if isinstance(value, (str, int, float)) and str(value).strip()
        )
        return "\n".join(part for part in (self.title, metadata_text, self.content) if part)


@dataclass(frozen=True)
class Question:
    question_id: str
    text: str
    positive_document_id: str | None = None
    positive_document_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Preserve every warm-up label while keeping the single-label API."""

        positives = self.positive_document_ids
        if isinstance(positives, str):
            positives = (positives,)
        else:
            positives = tuple(str(item) for item in positives)
        primary = str(self.positive_document_id) if self.positive_document_id is not None else None
        if primary is not None and primary not in positives:
            positives = (primary, *positives)
        if primary is None and positives:
            primary = positives[0]
        object.__setattr__(self, "positive_document_id", primary)
        object.__setattr__(self, "positive_document_ids", positives)


@dataclass(frozen=True)
class RankedDocument:
    document_id: str
    score: float
    lexical_score: float = 0.0
    dense_score: float = 0.0
    reference_score: float = 0.0
    reranker_score: float = 0.0


def _records_from_payload(payload: Any, source: str) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("data", "documents", "questions", "items", "records"):
            if isinstance(payload.get(key), list):
                return payload[key]
        # A single context_*.json object from selected-contexts.zip.
        if any(key in payload for key in DOCUMENT_ID_KEYS) and any(
            key in payload for key in (*TITLE_KEYS, *CONTENT_KEYS)
        ):
            return [payload]
        if any(key in payload for key in QUESTION_ID_KEYS) and any(
            key in payload for key in QUESTION_TEXT_KEYS
        ):
            return [payload]
        # Organizer question files are mappings keyed by question_id.
        if payload and all(isinstance(value, dict) for value in payload.values()):
            output = []
            for record_id, value in payload.items():
                row = dict(value)
                row.setdefault("id", record_id)
                output.append(row)
            return output
        if not payload:
            return []
    raise ValueError(f"JSON phải là mảng, một record, hoặc object chứa records: {source}")


def _read_zip_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with zipfile.ZipFile(path, "r") as archive:
        members = sorted(
            (
                item
                for item in archive.infolist()
                if not item.is_dir()
                and Path(item.filename).suffix.lower() in {".json", ".jsonl", ".ndjson"}
            ),
            key=lambda item: item.filename,
        )
        if not members:
            raise ValueError(f"ZIP không có JSON/JSONL: {path}")
        for member in members:
            try:
                text = archive.read(member).decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                raise ValueError(f"{member.filename} trong {path} không phải UTF-8") from exc
            source = f"{path}!{member.filename}"
            if Path(member.filename).suffix.lower() in {".jsonl", ".ndjson"}:
                for line_number, line in enumerate(text.splitlines(), start=1):
                    if line.strip():
                        value = json.loads(line)
                        if not isinstance(value, dict):
                            raise TypeError(f"{source}:{line_number} không phải object JSON")
                        records.append(value)
            else:
                records.extend(_records_from_payload(json.loads(text), source))
    return records


def _read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu: {path}")
    if path.is_dir():
        records: list[dict[str, Any]] = []
        files = sorted(
            item for item in path.rglob("*") if item.suffix.lower() in {".json", ".jsonl", ".ndjson"}
        )
        if not files:
            raise ValueError(f"Thư mục không có JSON/JSONL: {path}")
        for item in files:
            records.extend(_read_records(item))
        return records

    if path.suffix.lower() == ".zip":
        return _read_zip_records(path)

    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        with path.open("r", encoding="utf-8-sig") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    with path.open("r", encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    return _records_from_payload(payload, str(path))


def read_records(path: str | Path) -> list[dict[str, Any]]:
    """Read organizer JSON/JSONL/directory/ZIP inputs into record dictionaries."""

    return _read_records(Path(path))


def _first(record: dict[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        value = record.get(key)
        if value is not None and value != "":
            return value
    return None


def _flatten_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, list):
        return "\n".join(part for item in value if (part := _flatten_text(item)))
    if isinstance(value, dict):
        preferred = []
        for key in ("title", "heading", "name", "article", "content", "text", "body", "noi_dung"):
            if key in value:
                part = _flatten_text(value[key])
                if part:
                    preferred.append(part)
        if preferred:
            return "\n".join(preferred)
        return "\n".join(part for item in value.values() if (part := _flatten_text(item)))
    return str(value)


def flatten_text(value: Any) -> str:
    """Flatten nested organizer fields while preserving readable line breaks."""

    return _flatten_text(value)


def load_documents(path: str | Path) -> list[Document]:
    records = _read_records(Path(path))
    documents: list[Document] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise TypeError(f"Document thứ {index} không phải object JSON")
        document_id = _first(record, DOCUMENT_ID_KEYS)
        if document_id is None:
            raise ValueError(f"Không tìm thấy document_id ở document thứ {index}; keys={list(record)}")
        document_id = str(document_id)
        if document_id in seen:
            raise ValueError(f"Trùng document_id: {document_id}")
        seen.add(document_id)
        title = _flatten_text(_first(record, TITLE_KEYS))
        content_parts = [_flatten_text(record.get(key)) for key in CONTENT_KEYS if key in record]
        content = "\n".join(dict.fromkeys(part for part in content_parts if part))
        if not content:
            excluded = set(DOCUMENT_ID_KEYS) | set(TITLE_KEYS)
            content = "\n".join(
                part for key, value in record.items() if key not in excluded and (part := _flatten_text(value))
            )
        if not title and not content:
            raise ValueError(f"Document {document_id} không có nội dung")
        excluded = set(DOCUMENT_ID_KEYS) | set(TITLE_KEYS) | set(CONTENT_KEYS)
        metadata = {key: value for key, value in record.items() if key not in excluded}
        documents.append(Document(document_id, title, content, metadata))
    if len(documents) < 3:
        raise ValueError("Corpus phải có ít nhất 3 văn bản để tạo bài nộp hợp lệ")
    return documents


def _extract_positives(record: dict[str, Any]) -> tuple[str, ...]:
    positive = _first(record, POSITIVE_KEYS)
    if positive is None and isinstance(record.get("documents"), list) and record["documents"]:
        # Useful for reading organizer-style labeled files; never used for unlabeled test data.
        positive = record["documents"][0]
    if isinstance(positive, dict):
        positive = _first(positive, DOCUMENT_ID_KEYS)
    if isinstance(positive, list):
        values: list[str] = []
        for item in positive:
            if isinstance(item, dict):
                item = _first(item, DOCUMENT_ID_KEYS)
            if item is not None and str(item) not in values:
                values.append(str(item))
        return tuple(values)
    return (str(positive),) if positive is not None else ()


def load_questions(path: str | Path, require_labels: bool = False) -> list[Question]:
    records = _read_records(Path(path))
    questions: list[Question] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise TypeError(f"Question thứ {index} không phải object JSON")
        question_id = _first(record, QUESTION_ID_KEYS)
        text = _first(record, QUESTION_TEXT_KEYS)
        if question_id is None or text is None:
            raise ValueError(f"Thiếu id/question ở phần tử {index}; keys={list(record)}")
        question_id = str(question_id)
        if question_id in seen:
            raise ValueError(f"Trùng question id: {question_id}")
        seen.add(question_id)
        positives = _extract_positives(record)
        if require_labels and not positives:
            raise ValueError(f"Question {question_id} không có document_id đúng")
        questions.append(
            Question(
                question_id,
                _flatten_text(text),
                positives[0] if positives else None,
                positives,
            )
        )
    if not questions:
        raise ValueError(f"Không có câu hỏi trong dữ liệu: {path}")
    return questions


def write_json(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def loads_json_strict(text: str) -> Any:
    def reject_duplicates(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"Trùng khóa JSON: {key}")
            value[key] = item
        return value

    return json.loads(text, object_pairs_hook=reject_duplicates)


def write_submission_files(
    payload: Mapping[str, Any], json_path: str | Path, zip_path: str | Path
) -> None:
    """Write a submission JSON and a ZIP that contains only submission.json."""

    json_path = Path(json_path)
    zip_path = Path(zip_path)
    write_json(json_path, payload)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(json_path, arcname="submission.json")
