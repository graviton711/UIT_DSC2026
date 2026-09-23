"""Gzip sidecar I/O, disk guard, checkpoint index/export cho D1-C streaming.

Định dạng sidecar v1: dãy gzip member độc lập nối tiếp, mỗi member là một
canonical JSON line (``gzip.compress(line_bytes)``). Member độc lập giúp:
torn tail chỉ mất đúng member cuối (truncate chính xác tới boundary),
member giữa file hỏng CRC thì fail closed thay vì bỏ qua lặng lẽ.

Đọc bằng :func:`iter_gz_rows` — streaming thực sự: file đọc theo block giới
hạn, member boundary xác định bằng parse gzip header + inflate từng đoạn
nhỏ, chỉ giữ một record trong RAM. File ``.jsonl`` thường vẫn đọc được qua
cùng interface (back-compat với fixture/artifact cũ).
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import logging
import os
import shutil
import subprocess
import time
import zlib
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Self

logger = logging.getLogger("legal.training.d1_sidecar")

GZ_SUFFIX = ".jsonl.gz"
PLAIN_SUFFIX = ".jsonl"


class SidecarError(ValueError):
    """Lỗi sidecar (fail closed)."""


class SidecarCorruptError(SidecarError):
    """Member giữa file hỏng CRC/parse — không được bỏ qua lặng lẽ."""

    def __init__(self, path: str | Path, member_index: int, detail: str = "") -> None:
        super().__init__(f"Sidecar hỏng {path} tại member {member_index}: {detail}")
        self.path = str(path)
        self.member_index = member_index


class TornTailError(SidecarError):
    """Member cuối dở dang (crash giữa write) — caller được truncate tới offset."""

    def __init__(self, path: str | Path, good_offset: int) -> None:
        super().__init__(f"Sidecar {path} dở dang tại byte {good_offset}")
        self.path = str(path)
        self.good_offset = good_offset


class DiskFullError(RuntimeError):
    """Disk guard chặn ghi có kiểm soát (phân biệt với ENOSPC bất ngờ)."""

    def __init__(self, path: str | Path, free_bytes: int, need_bytes: int, purpose: str) -> None:
        super().__init__(
            f"Disk guard: {path} còn {free_bytes} bytes, cần {need_bytes} cho {purpose}"
        )
        self.path = str(path)
        self.free_bytes = free_bytes
        self.need_bytes = need_bytes
        self.purpose = purpose


def _canonical_line_bytes(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


class FramedGzipWriter:
    """Ghi sidecar: mỗi record một gzip member độc lập, fsync theo batch.

    Commit point của part = close() thành công + validate read-back.
    Torn tail luôn nằm gọn trong đúng 1 member cuối.
    """

    def __init__(self, path: str | Path, *, compresslevel: int = 6, fsync_each: int = 50,
                 mode: str = "wb") -> None:
        if mode not in ("wb", "ab"):
            raise ValueError(f"FramedGzipWriter mode phải là wb/ab, nhận {mode}")
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self._path.open(mode)
        self._compresslevel = compresslevel
        self._fsync_each = max(1, fsync_each)
        self.records = 0
        self.bytes_raw = 0
        self._since_fsync = 0
        self._closed = False

    def write_row(self, value: Mapping[str, Any]) -> int:
        if self._closed:
            raise ValueError("Ghi vào writer đã đóng")
        data = _canonical_line_bytes(value)
        member = gzip.compress(data, compresslevel=self._compresslevel)
        self._handle.write(member)
        self.records += 1
        self.bytes_raw += len(data)
        self._since_fsync += 1
        if self._since_fsync >= self._fsync_each:
            self._handle.flush()
            os.fsync(self._handle.fileno())
            self._since_fsync = 0
        return len(data)

    def close(self) -> dict[str, Any]:
        if self._closed:
            return part_meta_for_file(self._path, records=self.records, bytes_raw=self.bytes_raw)
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._handle.close()
        self._closed = True
        return part_meta_for_file(self._path, records=self.records, bytes_raw=self.bytes_raw)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        if self._closed:
            return
        try:
            self._handle.flush()
            try:
                os.fsync(self._handle.fileno())
            except (OSError, ValueError):
                pass
        finally:
            try:
                self._handle.close()
            except ValueError:
                pass
            self._closed = True


def part_meta_for_file(path: str | Path, *, records: int, bytes_raw: int) -> dict[str, Any]:
    target = Path(path)
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "path": target.name,
        "records": records,
        "bytes_raw": bytes_raw,
        "bytes_gz": target.stat().st_size,
        "sha256": digest.hexdigest(),
    }


_GZ_MAGIC = b"\x1f\x8b"
_GZ_METHOD_DEFLATE = 8
# Block đọc file mỗi lần — giới hạn RAM của reader, độc lập với kích thước
# record (record lớn hơn buffer vẫn đọc được, ghép từ nhiều block).
_READ_CHUNK_SIZE = 64 * 1024


class _NeedMoreBytes(Exception):
    """Hết bytes giữa lúc parse header — caller quyết torn-tail."""


class _StreamReader:
    """Buffer giới hạn trên file binary: đọc thêm theo block khi cần.

    Không bao giờ giữ quá ~2 block + bytes của member đang inflate.
    ``absolute()`` là offset file của byte chưa đọc tiếp theo.
    """

    def __init__(self, handle: Any) -> None:
        self._handle = handle
        self._buf = bytearray()
        self._off = 0
        self._absolute = 0
        self.eof = False

    def _compact(self) -> None:
        if self._off > 0:
            del self._buf[: self._off]
            self._off = 0

    def _fill(self, need: int) -> None:
        while len(self._buf) - self._off < need and not self.eof:
            chunk = self._handle.read(_READ_CHUNK_SIZE)
            if not chunk:
                self.eof = True
                break
            self._buf += chunk

    def ensure(self, need: int) -> bool:
        """True nếu có ít nhất ``need`` bytes khả dụng (đọc thêm nếu cần)."""

        self._compact()
        self._fill(need)
        return len(self._buf) - self._off >= need

    def available(self) -> int:
        return len(self._buf) - self._off

    def absolute(self) -> int:
        return self._absolute

    def peek(self, need: int) -> bytes:
        return bytes(self._buf[self._off : self._off + need])

    def take(self, need: int) -> bytes:
        out = bytes(self._buf[self._off : self._off + need])
        self._off += need
        self._absolute += need
        return out

    def skip(self, need: int) -> None:
        self._off += need
        self._absolute += need


def _parse_gzip_header(
    reader: _StreamReader, target: Path, index: int, member_start: int
) -> int:
    """Trả về độ dài header; raise _NeedMoreBytes nếu EOF giữa header.

    Raise SidecarCorruptError nếu magic/method sai (gọi khi đã ensure ≥2 và
    magic đã kiểm tra — method sai là corrupt chắc chắn).
    """

    if not reader.ensure(10):
        raise _NeedMoreBytes()
    header = reader.peek(10)
    if header[2] != _GZ_METHOD_DEFLATE:
        raise SidecarCorruptError(
            str(target), index,
            f"gzip method {header[2]} lạ ở offset {member_start}")
    flags = header[3]
    header_len = 10
    if flags & 0x04:  # FEXTRA
        if not reader.ensure(header_len + 2):
            raise _NeedMoreBytes()
        extra_len = int.from_bytes(reader.peek(header_len + 2)[header_len:], "little")
        header_len += 2 + extra_len
        if not reader.ensure(header_len):
            raise _NeedMoreBytes()
    if flags & 0x08:  # FNAME — quét tới byte 0 trong buffer hiện có.
        header_len = _scan_zero_terminated(reader, target, index, header_len, "FNAME")
    if flags & 0x10:  # FCOMMENT — quét tới byte 0 trong buffer hiện có.
        header_len = _scan_zero_terminated(reader, target, index, header_len, "FCOMMENT")
    if flags & 0x02:  # FHCRC
        header_len += 2
        if not reader.ensure(header_len):
            raise _NeedMoreBytes()
    return header_len


def _scan_zero_terminated(
    reader: _StreamReader, target: Path, index: int, start: int, field: str
) -> int:
    """Tìm byte 0 từ offset ``start``; trả về vị trí sau byte 0."""

    while True:
        if not reader.ensure(start + 1):
            raise _NeedMoreBytes()
        available = reader.peek(reader.available())
        zero = available.find(b"\x00", start)
        if zero != -1:
            if zero > 64 * 1024:
                raise SidecarCorruptError(
                    str(target), index, f"gzip {field} quá dài (rác?)")
            return zero + 1
        if reader.eof:
            raise _NeedMoreBytes()
        if len(available) > 64 * 1024:
            raise SidecarCorruptError(
                str(target), index, f"gzip {field} quá dài (rác?)")
        start = len(available)


def _inflate_one_member(
    reader: _StreamReader, target: Path, index: int, member_start: int
) -> tuple[dict[str, Any], int]:
    """Inflate một member từ vị trí hiện tại; trả về (record, end_offset)."""

    inflater = zlib.decompressobj(-15)  # raw deflate (header đã parse riêng).
    out = bytearray()
    pending = b""
    while not inflater.eof:
        if not reader.ensure(1):
            # Hết bytes vật lý giữa deflate mà chưa lỗi zlib → chắc chắn torn.
            raise TornTailError(target, member_start)
        take = min(_READ_CHUNK_SIZE, reader.available())
        chunk = reader.peek(take)
        try:
            out += inflater.decompress(chunk)
        except zlib.error:
            # Lỗi khi vẫn còn bytes (trong buffer hoặc file chưa đọc hết)
            # → corruption chắc chắn, fail closed (kể cả member cuối).
            raise SidecarCorruptError(
                str(target), index,
                f"deflate lỗi ở offset {reader.absolute()}") from None
        consumed = take - len(inflater.unused_data)
        reader.skip(consumed)
        pending = inflater.unused_data
        if len(out) > 256 * 1024 * 1024:
            raise SidecarCorruptError(
                str(target), index, "record giải nén >256MB (rác?)")
    # Trailer CRC32 + ISIZE (8 bytes): thiếu → torn; sai → corrupt.
    # 8 bytes đầu của pending (nếu có) chính là trailer; phần còn lại của
    # pending thuộc về members tiếp theo, phải giữ nguyên trong buffer.
    trailer = bytearray(pending[:8])
    reader.skip(min(8, len(pending)))
    while len(trailer) < 8:
        if not reader.ensure(1):
            raise TornTailError(target, member_start)
        take = min(8 - len(trailer), reader.available())
        trailer += reader.take(take)
    reader_absolute_end = reader.absolute()
    stored_crc, stored_size = int.from_bytes(trailer[:4], "little"), int.from_bytes(trailer[4:8], "little")
    if (zlib.crc32(out) & 0xFFFFFFFF) != stored_crc or (len(out) & 0xFFFFFFFF) != stored_size:
        raise SidecarCorruptError(
            str(target), index, f"CRC/ISIZE không khớp ở member kết thúc offset {reader_absolute_end}")
    try:
        record = json.loads(bytes(out))
    except ValueError as exc:
        raise SidecarCorruptError(str(target), index, f"JSON: {exc}") from exc
    if not isinstance(record, dict):
        raise SidecarCorruptError(str(target), index, "record không phải object")
    return record, reader_absolute_end


def iter_gz_members(path: str | Path) -> Iterator[tuple[int, dict[str, Any], int, int]]:
    """Yield (member_index, record, start_offset, end_offset) — streaming thực sự.

    File đọc theo block giới hạn (:data:`_READ_CHUNK_SIZE`); member boundary
    xác định bằng parse gzip header (RFC 1952) + inflate raw deflate từng
    đoạn nhỏ; chỉ giữ một record trong RAM.

    Phân loại lỗi:
    - Hết bytes giữa deflate/trailer (chưa lỗi zlib) → chắc chắn torn tail
      → :class:`TornTailError` kèm offset tốt cuối cùng.
    - ``zlib.error`` khi vẫn còn bytes trong file → corruption giữa file
      → :class:`SidecarCorruptError` (fail closed).
    - ``zlib.error`` ngay tại EOF vật lý → fail closed (không thể chứng minh
      là torn tail) → :class:`SidecarCorruptError`.
    - Trailer CRC/ISIZE sai (đủ 8 bytes) → corrupt (fail closed).
    - Bytes không phải gzip magic ở vị trí member → rác → corrupt.
    - JSON parse/record không phải object → corrupt.

    Chỉ caller nắm checkpoint state (active part đuôi shard) mới được
    truncate trên TornTailError; committed parts phải fail closed
    (xem :func:`verify_committed_part`).
    """

    target = Path(path)
    with target.open("rb") as handle:
        reader = _StreamReader(handle)
        index = 0
        while True:
            member_start = reader.absolute()
            if not reader.ensure(1):
                break  # EOF sạch giữa các members.
            if not reader.ensure(2):
                # 1 byte lẻ cuối file — không phải member hoàn chỉnh.
                raise TornTailError(target, member_start)
            if reader.peek(2) != _GZ_MAGIC:
                raise SidecarCorruptError(
                    str(target), index,
                    f"bytes rác ở offset {member_start} (không phải gzip member)")
            try:
                header_len = _parse_gzip_header(reader, target, index, member_start)
            except _NeedMoreBytes:
                raise TornTailError(target, member_start) from None
            reader.skip(header_len)
            record, member_end = _inflate_one_member(reader, target, index, member_start)
            yield index, record, member_start, member_end
            index += 1


def iter_gz_rows(path: str | Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield (member_index, record); torn tail cuối -> TornTailError (kèm offset tốt).

    Member giữa file hỏng -> SidecarCorruptError (fail closed, không skip lặng).
    Streaming thực sự — xem :func:`iter_gz_members`.
    """

    for index, record, _start, _end in iter_gz_members(path):
        yield index, record


def truncate_to_offset(path: str | Path, offset: int) -> None:
    """Cắt file về offset (dùng sau TornTailError)."""

    target = Path(path)
    with target.open("r+b") as handle:
        handle.truncate(offset)


def repair_gz_part(path: str | Path, *, allow_truncate: bool = True) -> int:
    """Kiểm tra part gzip, trả về số records còn lại.

    - ``allow_truncate=True`` (mặc định, chỉ dùng cho active/uncommitted part
      ở đuôi shard): torn tail → truncate về member tốt cuối.
    - ``allow_truncate=False``: torn tail cũng fail closed như corruption
      (dùng cho committed parts đã validate).
    - Corrupt giữa file → luôn :class:`SidecarCorruptError`.
    """

    target = Path(path)
    try:
        kept = 0
        for _index, _row in iter_gz_rows(target):
            kept += 1
        return kept
    except TornTailError as exc:
        if not allow_truncate:
            raise SidecarCorruptError(
                str(target), -1,
                f"committed part dở dang ở byte {exc.good_offset} — fail closed") from exc
        truncate_to_offset(target, exc.good_offset)
        kept = 0
        for _index, _row in iter_gz_rows(target):
            kept += 1
        return kept


def verify_committed_part(path: str | Path, expected_records: int | None = None) -> dict[str, Any]:
    """Xác minh part đã commit: toàn vẹn tuyệt đối, KHÔNG truncate.

    Torn tail trong committed part là fail-closed (không tự sửa), khác với
    :func:`repair_gz_part` chỉ dùng cho active part. Trả về metadata
    ``{records, bytes_gz, sha256}`` (sha tính streaming theo block).
    """

    target = Path(path)
    try:
        count = 0
        for _index, _row in iter_gz_rows(target):
            count += 1
    except TornTailError as exc:
        raise SidecarCorruptError(
            str(target), -1,
            f"committed part dở dang ở byte {exc.good_offset} — fail closed") from exc
    if expected_records is not None and count != expected_records:
        raise SidecarCorruptError(
            str(target), count, f"records={count} != expected {expected_records}")
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"records": count, "bytes_gz": target.stat().st_size,
            "sha256": digest.hexdigest()}


class SidecarWriter:
    """Writer dispatch theo suffix: .jsonl.gz (framed gzip) hoặc .jsonl (plain).

    Dùng cho mọi phase mới; plain giữ nguyên để tương thích fixture/test cũ.
    """

    def __init__(self, path: str | Path, *, compresslevel: int = 6,
                 fsync_each: int = 50, mode: str = "wb") -> None:
        if mode not in ("wb", "ab"):
            raise ValueError(f"SidecarWriter mode phải là wb/ab, nhận {mode}")
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self.records = 0
        self.bytes_raw = 0
        self._writer: FramedGzipWriter | None = None
        self._handle: Any = None
        self._digest: Any = None
        self._closed = False
        if str(self._path).endswith(GZ_SUFFIX):
            self._writer = FramedGzipWriter(
                self._path, compresslevel=compresslevel, fsync_each=fsync_each,
                mode=mode)
            self._gz = True
        else:
            self._handle = self._path.open(mode)
            self._digest = hashlib.sha256()
            self._gz = False

    def write_row(self, value: Mapping[str, Any]) -> int:
        if self._closed:
            raise ValueError("Ghi vào writer đã đóng")
        data = _canonical_line_bytes(value)
        if self._gz:
            assert self._writer is not None
            self._writer.write_row(value)
        else:
            assert self._handle is not None and self._digest is not None
            self._handle.write(data)
            self._digest.update(data)
        self.records += 1
        self.bytes_raw += len(data)
        return len(data)

    def close(self) -> dict[str, Any]:
        if self._closed:
            target = self._path
            if self._gz:
                return part_meta_for_file(
                    target, records=self.records, bytes_raw=self.bytes_raw)
            digest = hashlib.sha256()
            with target.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            return {"path": target.name, "records": self.records,
                    "bytes_raw": self.bytes_raw, "bytes_gz": target.stat().st_size,
                    "sha256": digest.hexdigest()}
        if self._gz:
            assert self._writer is not None
            result = self._writer.close()
            self._closed = True
            return result
        assert self._handle is not None
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._handle.close()
        self._closed = True
        target = self._path
        digest = hashlib.sha256()
        with target.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return {"path": target.name, "records": self.records,
                "bytes_raw": self.bytes_raw, "bytes_gz": target.stat().st_size,
                "sha256": digest.hexdigest()}

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        if self._closed:
            return
        if self._gz:
            assert self._writer is not None
            try:
                self._writer.close()
            except ValueError:
                pass
        else:
            assert self._handle is not None
            try:
                try:
                    self._handle.flush()
                except ValueError:
                    pass
            finally:
                try:
                    self._handle.close()
                except ValueError:
                    pass
        self._closed = True


def iter_records(path: str | Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Đọc sidecar theo suffix: .jsonl.gz (framed) hoặc .jsonl (plain)."""

    if str(path).endswith(GZ_SUFFIX):
        yield from iter_gz_rows(path)
    else:
        yield from iter_plain_rows(path)


class PartRecorder:
    """Ghi các part bất biến + index, dùng chung cho shard scoring và export.

    Mỗi part đóng lại là một checkpoint ứng viên: validate read-back đầy đủ
    rồi mới ghi index entry. Không bao giờ sửa part đã đóng.
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        prefix: str,
        shard: int,
        compresslevel: int = 6,
        fsync_each: int = 50,
    ) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.shard = shard
        self.compresslevel = compresslevel
        self.fsync_each = fsync_each
        self._writer: FramedGzipWriter | None = None
        self._seq = 0
        self._index_path = self.directory / f"parts_index_{shard}.json"
        self.parts: list[dict[str, Any]] = []
        if self._index_path.is_file():
            raise FileExistsError(f"Part index đã tồn tại: {self._index_path}")

    def _part_path(self, seq: int) -> Path:
        return self.directory / f"{self.prefix}_{self.shard:02d}_{seq:06d}.jsonl.gz"

    def _open_new(self) -> None:
        path = self._part_path(self._seq)
        if path.exists():
            raise FileExistsError(f"Part đã tồn tại, không ghi đè: {path}")
        self._writer = FramedGzipWriter(path, compresslevel=self.compresslevel,
                                        fsync_each=self.fsync_each)

    def write_row(self, value: Mapping[str, Any]) -> None:
        if self._writer is None:
            self._open_new()
        assert self._writer is not None
        self._writer.write_row(value)

    def rotate(self) -> dict[str, Any] | None:
        """Đóng part hiện tại, validate read-back, ghi index. Trả về PartMeta."""

        if self._writer is None:
            return None
        meta = self._writer.close()
        self._writer = None
        path = self._part_path(self._seq)
        # Validate read-back đầy đủ trước khi coi là committed.
        checked = validate_gz_part(path, expected_records=meta["records"])
        if checked["sha256"] != meta["sha256"]:
            raise SidecarCorruptError(str(path), -1, "sha256 sau close không khớp")
        entry = {
            "path": path.name,
            "shard": self.shard,
            "seq": self._seq,
            "records": meta["records"],
            "bytes_raw": meta["bytes_raw"],
            "bytes_gz": meta["bytes_gz"],
            "sha256": meta["sha256"],
            "status": "committed",
        }
        self.parts.append(entry)
        self._seq += 1
        self._save_index()
        return entry

    def _save_index(self) -> None:
        tmp = self._index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"parts": self.parts}, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        os.replace(tmp, self._index_path)

    def close(self) -> list[dict[str, Any]]:
        """Đóng part đang mở (nếu có records) rồi trả về toàn bộ index."""

        if self._writer is not None and self._writer.records > 0:
            self.rotate()
        elif self._writer is not None:
            # Part rỗng (0 records): đóng và xóa để không tạo part rác.
            empty_path = self._part_path(self._seq)
            self._writer.close()
            self._writer = None
            if empty_path.is_file():
                empty_path.unlink()
        return list(self.parts)

    def committed_unexported(self, exported_names: set[str]) -> list[dict[str, Any]]:
        return [p for p in self.parts
                if p["status"] == "committed" and p["path"] not in exported_names]


def part_index_path(parts_dir: str | Path, shard: int) -> Path:
    """Đường dẫn index file của một shard trong thư mục parts."""

    return Path(parts_dir) / f"parts_index_{shard:02d}.json"


def load_part_index(parts_dir: str | Path, shard: int) -> dict[str, Any]:
    """Đọc part index; thiếu file → index rỗng (parts cũ không có index)."""

    target = part_index_path(parts_dir, shard)
    if not target.is_file():
        return {"experiment": None, "parts": []}
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("parts"), list):
        raise SidecarCorruptError(str(target), -1, "part index không đúng schema")
    return {"experiment": data.get("experiment"), "parts": data["parts"]}


def save_part_index(parts_dir: str | Path, shard: int, index: Mapping[str, Any]) -> None:
    """Ghi part index atomic (tmp + os.replace)."""

    target = part_index_path(parts_dir, shard)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(dict(index), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, target)


def commit_part_index_entry(
    parts_dir: str | Path,
    shard: int,
    entry: Mapping[str, Any],
    *,
    experiment: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Append một part entry đã commit vào index (ghi atomic). Trả về index mới."""

    index = load_part_index(parts_dir, shard)
    if experiment is not None:
        if index["experiment"] is not None and index["experiment"] != dict(experiment):
            raise SidecarCorruptError(
                str(part_index_path(parts_dir, shard)), -1,
                "experiment identity đổi giữa chừng trong cùng shard")
        index["experiment"] = dict(experiment)
    parts = list(index["parts"])
    if any(p.get("seq") == entry.get("seq") for p in parts):
        raise SidecarCorruptError(
            str(part_index_path(parts_dir, shard)), -1,
            f"trùng seq {entry.get('seq')} trong part index")
    parts.append(dict(entry))
    index["parts"] = parts
    save_part_index(parts_dir, shard, index)
    return index


def iter_plain_rows(path: str | Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Đọc sidecar .jsonl thường (back-compat fixture/artifact cũ)."""

    with Path(path).open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise SidecarCorruptError(str(path), index, "record không phải object")
            yield index, record


def iter_sidecar_rows(path: str | Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Dispatch theo suffix: .jsonl.gz (framed) hoặc .jsonl (plain)."""

    if str(path).endswith(GZ_SUFFIX):
        yield from iter_gz_rows(path)
    else:
        yield from iter_plain_rows(path)


def count_sidecar_records(path: str | Path) -> int:
    return sum(1 for _ in iter_sidecar_rows(path))


def iter_merged_part_groups(
    groups: list[list[str | Path]],
) -> Iterator[tuple[int, int, dict[str, Any]]]:
    """Yield (shard, seq, row) theo đúng thứ tự round-robin gốc, O(1) RAM.

    Mỗi shard duyệt parts theo seq tăng dần; vòng ngoài luân phiên các shard.
    Dùng cho merge lẫn select trực tiếp từ parts mà không cần file gộp.
    """

    streams = [[iter_sidecar_rows(p) for p in group] for group in groups]
    current = [0] * len(groups)
    alive_shards = [bool(group) for group in groups]
    while any(alive_shards):
        progressed = False
        for shard, group in enumerate(groups):
            if not alive_shards[shard]:
                continue
            advanced = False
            while current[shard] < len(group):
                try:
                    _, row = next(streams[shard][current[shard]])
                except StopIteration:
                    current[shard] += 1
                    continue
                yield shard, current[shard], row
                advanced = True
                progressed = True
                break
            if not advanced:
                alive_shards[shard] = False
        if not progressed:
            break






def merge_part_groups(
    groups: list[list[str | Path]],
    out_path: str | Path,
    *,
    expect_total: int | None = None,
    check_qids_unique: bool = True,
) -> int:
    """Gộp parts nhiều shards/seqs thành một sidecar, giữ đúng thứ tự gốc.

    Mỗi shard duyệt parts theo seq tăng dần; vòng ngoài luân phiên các shard
    (đúng thứ tự round-robin position%shard_count). Streaming O(1) RAM.
    """

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    for group in groups:
        for part in group:
            if not Path(part).is_file():
                raise FileNotFoundError(f"Thiếu part file {part} — shard chưa ghi xong")
    seen: set[str] = set()
    merged = 0
    is_gz = str(out_path).endswith(GZ_SUFFIX)
    with out.open("wb") as out_handle:
        for _shard, _seq, row in iter_merged_part_groups(groups):
            qid = str(row.get("query_id", ""))
            if check_qids_unique:
                if qid in seen:
                    raise SidecarCorruptError(
                        str(out), merged, f"trùng query_id {qid} khi merge")
                seen.add(qid)
            data = _canonical_line_bytes(row)
            if is_gz:
                # Framed format: mỗi record một gzip member độc lập (không dùng
                # gzip.open để tránh double-compress).
                out_handle.write(gzip.compress(data))
            else:
                out_handle.write(data)
            merged += 1
    if expect_total is not None and merged != expect_total:
        raise ValueError(f"Gộp thiếu: {merged}/{expect_total}")
    if not merged:
        raise ValueError("Merge rỗng — mọi part đều trống?")
    return merged


LIGHT_MANIFEST_SCHEMA = "d1-sidecar-v1"


def write_light_manifest(
    path: str | Path,
    *,
    phase: str,
    manifest_type: str,
    seed: int,
    header: Mapping[str, Any],
    array_key: str,
    counts: Mapping[str, Any],
    digests: Mapping[str, Any],
    sidecars: list[Mapping[str, Any]],
    provenance: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Ghi lightweight manifest (KB): header đầy đủ + counts + digest, không rows.

    ``header`` là dict header chính xác dùng cho ``ManifestCanonicalHasher``
    (để validate có thể dựng lại framing và kiểm tra digest chain).
    """

    manifest: dict[str, Any] = {
        "schema_version": LIGHT_MANIFEST_SCHEMA,
        "manifest_type": manifest_type,
        "phase": phase,
        "seed": seed,
        "header": dict(header),
        "array_key": array_key,
        "counts": dict(counts),
        "digests": dict(digests),
        "sidecars": [dict(entry) for entry in sidecars],
    }
    if provenance is not None:
        manifest["provenance"] = copy.deepcopy(provenance)
    if extra:
        manifest.update(dict(extra))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, target)
    return manifest


def validate_light_manifest(
    path: str | Path,
    row_validator: Callable[[dict[str, Any]], None] | None = None,
    *,
    expected_records: int | None = None,
) -> dict[str, Any]:
    """Validate manifest nhẹ: schema, counts, digest chain (streaming), từng row."""

    from legal.training.d1_frozen_stream import ManifestCanonicalHasher

    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if manifest.get("schema_version") != LIGHT_MANIFEST_SCHEMA:
        raise ValueError(f"Schema manifest lạ: {manifest.get('schema_version')}")
    header = manifest.get("header") or {}
    array_key = manifest.get("array_key", "queries")
    hasher = ManifestCanonicalHasher(header, array_key)
    base = Path(path).parent
    total = 0
    for entry in manifest.get("sidecars", []):
        sidecar = base / entry["path"] if not os.path.isabs(entry["path"]) else Path(entry["path"])
        for _index, row in iter_sidecar_rows(sidecar):
            if row_validator is not None:
                row_validator(row)
            hasher.update_item(_canonical_line_bytes(row))
            total += 1
    if expected_records is not None and total != expected_records:
        raise ValueError(f"Sidecar records={total} != expected {expected_records}")
    counts = manifest.get("counts", {})
    if "records" in counts and int(counts["records"]) != total:
        raise ValueError(f"Manifest counts.records={counts['records']} != thực tế {total}")
    digest = hasher.hexdigest()
    stored = (manifest.get("digests", {}) or {}).get("content_sha256")
    if stored is not None and stored != digest:
        raise ValueError("Content digest không khớp sidecar (dữ liệu đã đổi?)")
    return {"records": total, "content_digest": digest}


def validate_gz_part(path: str | Path, expected_records: int | None = None) -> dict[str, Any]:
    """Read-back toàn part: đếm records + sha256 file. Dùng khi commit part.

    Streaming: rows đọc incremental, sha tính theo block 1MB (không giữ
    toàn file trong RAM).
    """

    count = 0
    for _index, _row in iter_gz_rows(path):
        count += 1
    if expected_records is not None and count != expected_records:
        raise SidecarCorruptError(str(path), count, f"records={count} != expected {expected_records}")
    target = Path(path)
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"records": count, "bytes_gz": target.stat().st_size,
            "sha256": digest.hexdigest(), "bytes_raw": 0}


# ---------------------------------------------------------------------------
# Disk guard
# ---------------------------------------------------------------------------


@dataclass
class DiskStatus:
    path: str
    total_bytes: int
    free_bytes: int


def disk_status(path: str | Path) -> DiskStatus:
    total, _used, free = shutil.disk_usage(Path(path))
    return DiskStatus(path=str(path), total_bytes=total, free_bytes=free)


def require_free_bytes(
    path: str | Path,
    need_bytes: int,
    purpose: str,
    *,
    reserve_bytes: int = 0,
    check: Callable[[str | Path], DiskStatus] = disk_status,
) -> DiskStatus:
    """Fail closed có kiểm soát khi disk không đủ (thay vì ENOSPC giữa write)."""

    status = check(path)
    if status.free_bytes < need_bytes + reserve_bytes:
        raise DiskFullError(path, status.free_bytes, need_bytes + reserve_bytes, purpose)
    return status


def plan_thresholds(
    *,
    part_close_bytes: int,
    export_staging_bytes: int,
    downstream_bytes: int,
    reserve_bytes: int,
) -> dict[str, int]:
    """Cộng các nhu cầu đã biết thành ngưỡng guard (không lẫn compressed/raw)."""

    return {
        "part_close_bytes": part_close_bytes,
        "export_staging_bytes": export_staging_bytes,
        "downstream_bytes": downstream_bytes,
        "reserve_bytes": reserve_bytes,
        "hard_min_free": part_close_bytes + export_staging_bytes + downstream_bytes + reserve_bytes,
    }


class DiskGuard:
    """Guard dung lượng khả dụng, fail closed có kiểm soát (thay vì ENOSPC).

    ``reserve_bytes`` là biên an toàn luôn giữ lại; ``need_fn`` ước lượng nhu
    cầu sắp tới (part mới, export staging...). Gọi ``check()`` định kỳ và
    trước mọi thao tác tạo file lớn.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        reserve_bytes: int,
        check: Callable[[str | Path], DiskStatus] = disk_status,
    ) -> None:
        self.root = Path(root)
        self.reserve_bytes = int(reserve_bytes)
        self._check = check

    def status(self) -> DiskStatus:
        return self._check(self.root)

    def require(self, need_bytes: int, purpose: str) -> DiskStatus:
        return require_free_bytes(
            self.root, need_bytes, purpose, reserve_bytes=self.reserve_bytes,
            check=self._check,
        )

    def check_heartbeat(self, need_bytes: int, purpose: str) -> DiskStatus:
        """Biến thể nhẹ cho vòng lặp dài: trả status, raise DiskFullError khi cạn."""

        return self.require(need_bytes, purpose)


# ---------------------------------------------------------------------------
# Checkpoint index + export (Kaggle Dataset)
# ---------------------------------------------------------------------------


@dataclass
class UploaderReceipt:
    ok: bool
    version: int | None = None
    files: list[str] = field(default_factory=list)
    detail: str = ""


class DatasetUploader(Protocol):
    """Hợp đồng upload, implement thật/mock trong test."""

    def current_version(self, dataset: str) -> int | None:
        """Version hiện tại hoặc None nếu dataset chưa tồn tại / không đọc được."""
        ...

    def push_version(
        self, dataset: str, staging: Path, title: str, *, new_dataset: bool
    ) -> bool:
        """Đẩy version mới; True khi CLI accept (chưa phải ACK cuối)."""
        ...

    def wait_ready(self, dataset: str, version_before: int, timeout_s: int = 600) -> bool:
        """Poll tới khi version mới ready. True = ACK đầy đủ."""
        ...

    def list_files(self, dataset: str) -> list[tuple[str, int]]:
        """Liệt kê (name, bytes) của version mới nhất để đối chiếu."""
        ...

    def download(self, dataset: str, dest_dir: str | Path) -> bool:
        """Tải toàn bộ dataset mới nhất về thư mục đích (cho resume)."""
        ...


class SubprocessKaggleUploader:
    """Uploader thật: gọi `kaggle` CLI qua subprocess (chạy trong Kaggle job)."""

    def __init__(self, timeout_s: int = 120, poll_deadline_s: int = 600) -> None:
        self.timeout_s = timeout_s
        self.poll_deadline_s = poll_deadline_s

    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["kaggle", *args],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=self.timeout_s, check=False,
        )

    def current_version(self, dataset: str) -> int | None:
        result = self._run("datasets", "status", dataset, "--format", "json")
        if result.returncode != 0:
            return None
        try:
            info = json.loads(result.stdout)
        except ValueError:
            return None
        version = info.get("current_version_number", info.get("currentVersionNumber", 0))
        status = info.get("status", "")
        if status == "error":
            return None
        return int(version or 0)

    def push_version(self, dataset: str, staging: Path, title: str, *, new_dataset: bool) -> bool:
        meta = {"id": dataset, "title": title, "licenses": [{"name": "unknown"}]}
        (staging / "dataset-metadata.json").write_text(
            json.dumps(meta), encoding="utf-8")
        if new_dataset:
            cmd = ["kaggle", "datasets", "create", "-p", str(staging), "--dir-mode", "zip"]
        else:
            cmd = ["kaggle", "datasets", "version", "-p", str(staging),
                   "-m", "update", "--dir-mode", "zip"]
        return self._run(*cmd[1:]).returncode == 0

    def wait_ready(self, dataset: str, version_before: int, timeout_s: int = 600) -> bool:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            result = self._run("datasets", "status", dataset, "--format", "json")
            if result.returncode != 0:
                time.sleep(15)
                continue
            try:
                info = json.loads(result.stdout)
            except ValueError:
                time.sleep(15)
                continue
            status = info.get("status", "")
            version = info.get("current_version_number", info.get("currentVersionNumber", 0))
            try:
                version = int(version or 0)
            except (TypeError, ValueError):
                time.sleep(15)
                continue
            if status == "ready" and version > version_before:
                return True
            if status == "error" and version > version_before:
                return False
            time.sleep(15)
        return False

    def list_files(self, dataset: str) -> list[tuple[str, int]]:
        result = self._run("datasets", "files", "-d", dataset, "--format", "json")
        if result.returncode != 0:
            return []
        try:
            items = json.loads(result.stdout)
        except ValueError:
            return []
        out = []
        for item in items if isinstance(items, list) else []:
            name = item.get("name") or item.get("fileName", "")
            size = item.get("size") or item.get("totalBytes", 0)
            try:
                out.append((str(name), int(size or 0)))
            except (TypeError, ValueError):
                continue
        return out

    def download(self, dataset: str, dest_dir: str | Path) -> bool:
        """Tải version mới nhất về thư mục đích (cho resume xuyên jobs).

        Không có version pin trong CLI download — dựa vào quy ước versions
        cumulative self-contained: latest luôn đủ để khôi phục. Caller phải
        verify checkpoint-index + checksums sau download.
        """

        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        return self._run(
            "datasets", "download", "-d", dataset, "-p", str(dest), "--unzip",
        ).returncode == 0


def load_checkpoint_index(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    if not target.is_file():
        return {"parts": [], "exported_versions": []}
    return json.loads(target.read_text(encoding="utf-8"))


def save_checkpoint_index(path: str | Path, index: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, target)


def export_checkpoint(
    uploader: DatasetUploader,
    *,
    dataset: str,
    title: str,
    staging_dir: str | Path,
    parts: list[dict[str, Any]],
    index_path: str | Path,
    timeout_s: int = 600,
    experiment: Mapping[str, Any] | None = None,
) -> UploaderReceipt:
    """Export các part đã commit thành version dataset mới, full-snapshot.

    Quy tắc version: mỗi version chứa TOÀN BỘ parts committed (self-contained);
    không bao giờ deleteOldVersions; chỉ mark exported sau khi verify.
    Trả receipt; KHÔNG xóa local (caller xóa sau khi receipt ok).

    Khi ACK đầy đủ, ``index_path`` được cập nhật (atomic) với version record
    mới — tham số này trước đây bị bỏ qua, nay là commit point của checkpoint.
    """

    staging = Path(staging_dir)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    for part in parts:
        source = Path(part["local_path"])
        if not source.is_file():
            return UploaderReceipt(ok=False, detail=f"part thiếu: {source}")
        shutil.copy2(source, staging / source.name)
    _write_index_copy(staging, parts)
    version_before = uploader.current_version(dataset)
    new_dataset = version_before in (None, 0)
    if not uploader.push_version(dataset, staging, title, new_dataset=new_dataset):
        return UploaderReceipt(ok=False, detail="push CLI thất bại")
    base_version = 0 if version_before is None else version_before
    if not uploader.wait_ready(dataset, base_version, timeout_s=timeout_s):
        return UploaderReceipt(ok=False, detail="version mới không ready kịp")
    listed = {name: size for name, size in uploader.list_files(dataset)}
    missing = [
        p["name"] for p in _staged_names(parts)
        if p["name"] not in listed or listed[p["name"]] != p["bytes"]
    ]
    if missing:
        return UploaderReceipt(ok=False, detail=f"verify thiếu/sai size: {missing}")
    version_now = uploader.current_version(dataset)
    receipt = UploaderReceipt(ok=True, version=version_now, files=sorted(listed),
                              detail="ACK đầy đủ: ready + file list khớp")
    _record_exported_version(index_path, receipt, parts, experiment=experiment)
    return receipt


def _record_exported_version(
    index_path: str | Path,
    receipt: UploaderReceipt,
    parts: list[dict[str, Any]],
    *,
    experiment: Mapping[str, Any] | None = None,
) -> None:
    """Ghi version record vào checkpoint index (chỉ gọi sau ACK đầy đủ)."""

    import time as _time

    index = load_checkpoint_index(index_path)
    exported = list(index.get("exported_versions", []))
    exported.append({
        "version": receipt.version,
        "files": list(receipt.files),
        "parts": [
            {"name": Path(p["local_path"]).name, "bytes_gz": int(p["bytes_gz"]),
             "sha256": str(p.get("sha256", ""))}
            for p in parts
        ],
        "experiment": dict(experiment) if experiment is not None else None,
        "committed_at": _time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    index["exported_versions"] = exported
    known = {str(p.get("path", p.get("local_path", ""))) for p in index.get("parts", [])}
    for part in parts:
        name = Path(part["local_path"]).name
        if name not in known and str(part["local_path"]) not in known:
            index.setdefault("parts", []).append({
                "path": name, "local_path": str(part["local_path"]),
                "bytes_gz": int(part["bytes_gz"]),
                "sha256": str(part.get("sha256", "")),
                "status": "exported",
            })
    save_checkpoint_index(index_path, index)


class CheckpointCoordinator:
    """Đầu mối export duy nhất (parent-side): serialize mọi Dataset update.

    Hai shards không bao giờ tự upload; chúng chỉ ghi parts local. Parent thu
    thập metadata parts đã commit rồi gọi coordinator (sau khi shards join —
    không race vì shards đã thoát). Coordinator:

    - verify sha/size local của từng part trước khi queue (fail closed);
    - từ chối part trùng hoặc thuộc experiment khác;
    - chỉ thực hiện một version update tại một thời điểm (serialize);
    - mỗi version là full snapshot (toàn bộ parts đã durable + pending) nên
      các versions không bao giờ ghi đè/làm mất dữ liệu của nhau;
    - không bao giờ ra lệnh xóa local (caller tự quyết sau ACK).
    """

    def __init__(
        self,
        *,
        dataset: str,
        title: str,
        uploader: DatasetUploader,
        index_path: str | Path,
        staging_dir: str | Path,
        experiment: Mapping[str, Any] | None = None,
        timeout_s: int = 600,
    ) -> None:
        self.dataset = dataset
        self.title = title
        self.uploader = uploader
        self.index_path = Path(index_path)
        self.staging_dir = Path(staging_dir)
        self.experiment = dict(experiment) if experiment is not None else None
        self.timeout_s = timeout_s
        self._pending: list[dict[str, Any]] = []
        self._exported: dict[str, dict[str, Any]] = {}
        self._resolve_error = ""
        for record in load_checkpoint_index(self.index_path).get("exported_versions", []):
            record_experiment = record.get("experiment")
            if (self.experiment is not None and record_experiment is not None
                    and dict(record_experiment) != self.experiment):
                raise SidecarCorruptError(
                    str(self.index_path), -1,
                    "checkpoint index thuộc experiment khác — không tái sử dụng")
            for part in record.get("parts", []):
                name = str(part.get("name", ""))
                if not name:
                    continue
                entry = {"name": name, "bytes_gz": part.get("bytes_gz"),
                         "sha256": str(part.get("sha256", ""))}
                prev = self._exported.get(name)
                if prev is not None and (prev.get("bytes_gz") != entry["bytes_gz"]
                                         or prev.get("sha256") != entry["sha256"]):
                    raise SidecarCorruptError(
                        str(self.index_path), -1,
                        f"part {name} không nhất quán giữa các version records")
                self._exported.setdefault(name, entry)

    def offer_part(self, part: Mapping[str, Any]) -> bool:
        """Queue một committed part. False nếu không hợp lệ/trùng/khác experiment.

        Verify sha local (streaming) trước khi nhận — corrupt part không bao
        giờ vào checkpoint.
        """

        try:
            local = Path(part["local_path"])
        except (KeyError, TypeError):
            return False
        if not local.is_file():
            return False
        name = local.name
        if name in self._exported or any(
                Path(p["local_path"]).name == name for p in self._pending):
            return False
        if (self.experiment is not None and part.get("experiment") is not None
                and dict(part["experiment"]) != self.experiment):
            return False
        try:
            if local.stat().st_size != int(part["bytes_gz"]):
                return False
        except (TypeError, ValueError):
            return False
        expected_sha = str(part.get("sha256", ""))
        if expected_sha:
            digest = hashlib.sha256()
            with local.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != expected_sha:
                return False
        self._pending.append(dict(part))
        return True

    def pending(self) -> list[dict[str, Any]]:
        return list(self._pending)

    def exported_names(self) -> set[str]:
        return set(self._exported)

    def export_pending(self) -> UploaderReceipt:
        """Đẩy một version full-snapshot gồm mọi part đã durable + pending.

        Snapshot dựng từ cả ``_exported`` (các version trước) và ``_pending``
        (part mới): mỗi version đều self-contained nên các versions không bao
        giờ ghi đè/làm mất dữ liệu của nhau.
        """

        if not self._pending:
            return UploaderReceipt(ok=False, detail="không có part nào chờ export")
        anchor = Path(self._pending[0]["local_path"]).parent
        snapshot: dict[str, dict[str, Any]] = {}
        for name, part in self._exported.items():
            snapshot[name] = dict(part)
        for part in self._pending:
            snapshot[Path(part["local_path"]).name] = dict(part)
        parts: list[dict[str, Any]] = []
        for name in sorted(snapshot):
            resolved = self._resolve_snapshot_entry(snapshot[name], anchor=anchor)
            if resolved is None:
                return UploaderReceipt(ok=False, detail=self._resolve_error or
                                       f"part {name} không khôi phục được nguồn local")
            parts.append(resolved)
        receipt = export_checkpoint(
            self.uploader, dataset=self.dataset, title=self.title,
            staging_dir=self.staging_dir, parts=parts,
            index_path=self.index_path, timeout_s=self.timeout_s,
            experiment=self.experiment,
        )
        if receipt.ok:
            for entry in parts:
                self._exported[Path(entry["local_path"]).name] = dict(entry)
            self._pending = []
        return receipt

    def _resolve_snapshot_entry(
        self, entry: Mapping[str, Any], *, anchor: Path
    ) -> dict[str, Any] | None:
        """Chuẩn hóa một snapshot entry thành {local_path, bytes_gz, sha256}.

        Entry đã có ``local_path`` (trong process) được verify trực tiếp.
        Entry khôi phục từ checkpoint index (chỉ name/bytes/sha) được tái dựng
        ``local_path`` từ layout hiện tại (cùng thư mục parts đang offer),
        không hardcode đường dẫn kernel cũ. Trả về None + ghi
        ``_resolve_error`` khi thiếu/sai — caller fail closed, giữ nguyên state.
        """

        self._resolve_error = ""
        name = str(entry.get("name") or "")
        local = entry.get("local_path")
        if local is None:
            if not name:
                self._resolve_error = "part thiếu tên trong checkpoint index"
                return None
            local = anchor / name
        local_path = Path(local)
        if not local_path.is_file():
            self._resolve_error = (
                f"mất nguồn local cho part đã export {name or local_path.name} "
                "— dừng để giữ hợp đồng latest-self-contained")
            return None
        if not name:
            name = local_path.name
        try:
            size_ok = local_path.stat().st_size == int(entry["bytes_gz"])
        except (TypeError, ValueError):
            size_ok = False
        if not size_ok:
            self._resolve_error = f"part {name} sai kích thước so với metadata"
            return None
        expected_sha = str(entry.get("sha256", ""))
        if expected_sha:
            digest = hashlib.sha256()
            with local_path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != expected_sha:
                self._resolve_error = f"part {name} sai checksum so với metadata"
                return None
        else:
            self._resolve_error = f"part {name} thiếu checksum trong metadata"
            return None
        part_experiment = entry.get("experiment")
        if (self.experiment is not None and part_experiment is not None
                and dict(part_experiment) != self.experiment):
            self._resolve_error = f"part {name} thuộc experiment khác"
            return None
        resolved = dict(entry)
        resolved["local_path"] = str(local_path)
        resolved["name"] = name
        return resolved


def _staged_names(parts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"name": Path(p["local_path"]).name, "bytes": int(p["bytes_gz"])}
            for p in parts]


def _write_index_copy(staging: Path, parts: list[dict[str, Any]]) -> None:
    (staging / "checkpoint-index.json").write_text(
        json.dumps({"parts": parts}, ensure_ascii=False, indent=2), encoding="utf-8")
