from __future__ import annotations

import json
import os
import zipfile
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any


def write_json(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def write_atomic(target: str | Path, writer: Callable[[Path], None]) -> None:
    """Ghi file qua bản tạm rồi rename atomic.

    Khi pipeline bị ngắt (Ctrl+C, crash) giữa chừng, cache đích không bao giờ
    bị corrupt — chỉ có file `.tmp` thừa có thể bị bỏ lại.
    """
    destination = Path(target)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    writer(temporary)
    os.replace(temporary, destination)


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
