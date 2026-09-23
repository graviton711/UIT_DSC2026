"""Tests cho O1/O2/checkpoint: gzip framed, light manifest, ACK, resume.

Không cần GPU Kaggle, không chạy full pipeline. Dùng fixtures nhỏ + FakeUploader.
"""

from __future__ import annotations

import gzip
import json
from itertools import pairwise
from pathlib import Path
from typing import Self

import pytest

from legal.training.d1_frozen_stream import (
    ManifestCanonicalHasher,
    canonical_query_bytes,
)
from legal.training.d1_sidecar import (
    DiskFullError,
    DiskGuard,
    DiskStatus,
    FramedGzipWriter,
    SidecarCorruptError,
    SidecarWriter,
    TornTailError,
    export_checkpoint,
    iter_gz_rows,
    iter_records,
    load_checkpoint_index,
    merge_part_groups,
    repair_gz_part,
    require_free_bytes,
    save_checkpoint_index,
    truncate_to_offset,
    validate_gz_part,
    validate_light_manifest,
    write_light_manifest,
)


def _rows(n: int = 5) -> list[dict]:
    return [{"query_id": f"q{i:04d}", "v": i, "nested": {"a": [1, None, "việt"]}} for i in range(n)]


def test_gzip_roundtrip_preserves_schema_and_content(tmp_path: Path) -> None:
    path = tmp_path / "sidecar.jsonl.gz"
    rows = _rows()
    with FramedGzipWriter(path) as writer:
        for row in rows:
            writer.write_row(row)
        meta = writer.close()
    assert meta["records"] == len(rows)
    got = [row for _, row in iter_gz_rows(path)]
    assert got == rows
    # Dispatch theo suffix đọc được cả gz lẫn plain.
    assert [row for _, row in iter_records(path)] == rows
    plain = tmp_path / "plain.jsonl"
    with SidecarWriter(plain) as writer:
        for row in rows:
            writer.write_row(row)
        writer.close()
    assert [row for _, row in iter_records(plain)] == rows


def test_gzip_corrupt_mid_file_fail_closed(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.jsonl.gz"
    rows = _rows(3)
    with FramedGzipWriter(path) as writer:
        for row in rows:
            writer.write_row(row)
        writer.close()
    data = bytearray(path.read_bytes())
    # Hỏng bytes giữa member đầu (không phải tail) -> phải fail closed, không skip lặng.
    data[10] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises((SidecarCorruptError, TornTailError)):
        list(iter_gz_rows(path))


def test_gzip_torn_tail_truncate_to_boundary(tmp_path: Path) -> None:
    path = tmp_path / "torn.jsonl.gz"
    rows = _rows(4)
    with FramedGzipWriter(path) as writer:
        for row in rows:
            writer.write_row(row)
        writer.close()
    full = path.read_bytes()
    # Cắt giữa member cuối -> TornTail + truncate về boundary, giữ đúng 3 rows đầu.
    path.write_bytes(full[: len(full) - 5])
    with pytest.raises(TornTailError) as exc_info:
        list(iter_gz_rows(path))
    truncate_to_offset(path, exc_info.value.good_offset)
    assert repair_gz_part(path) == 3
    assert [row for _, row in iter_gz_rows(path)] == rows[:3]


def test_merge_detects_missing_and_duplicate(tmp_path: Path) -> None:
    part0 = tmp_path / "p0.jsonl.gz"
    part1 = tmp_path / "p1.jsonl.gz"
    with SidecarWriter(part0) as writer:
        for row in _rows(2):
            writer.write_row(row)
        writer.close()
    with SidecarWriter(part1) as writer:
        for row in _rows(2):  # trùng query_id với part0
            writer.write_row(row)
        writer.close()
    out = tmp_path / "merged.jsonl.gz"
    with pytest.raises(SidecarCorruptError):
        merge_part_groups([[part0], [part1]], out)
    with pytest.raises(FileNotFoundError):
        merge_part_groups([[tmp_path / "missing.jsonl.gz"]], out)


def test_semantic_parity_plain_vs_gz_and_hash_chain(tmp_path: Path) -> None:
    rows = _rows(6)
    plain = tmp_path / "a.jsonl"
    gz = tmp_path / "a.jsonl.gz"
    with SidecarWriter(plain) as writer:
        for row in rows:
            writer.write_row(row)
        writer.close()
    with SidecarWriter(gz) as writer:
        for row in rows:
            writer.write_row(row)
        writer.close()
    assert [r for _, r in iter_records(plain)] == [r for _, r in iter_records(gz)]
    # Logical content digest (qua header) không đổi giữa framing cũ/mới.
    header = {"schema_version": "d1-self-mine-v1", "manifest_type": "candidate", "seed": 2026}
    hasher_plain = ManifestCanonicalHasher(header, "queries")
    hasher_gz = ManifestCanonicalHasher(header, "queries")
    for row in rows:
        hasher_plain.update_item(canonical_query_bytes(row))
        hasher_gz.update_item(canonical_query_bytes(row))
    assert hasher_plain.hexdigest() == hasher_gz.hexdigest()
    # Light manifest validate streaming, digest khớp.
    manifest_path = tmp_path / "light.json"
    write_light_manifest(
        manifest_path, phase="test", manifest_type="candidate", seed=2026,
        header=header, array_key="queries",
        counts={"records": len(rows)},
        digests={"content_sha256": hasher_gz.hexdigest()},
        sidecars=[{"path": gz.name, "records": len(rows)}],
    )
    # Copy gz cạnh manifest để validate resolve relative path.
    (tmp_path / gz.name).write_bytes(gz.read_bytes())
    checked = validate_light_manifest(manifest_path, expected_records=len(rows))
    assert checked["content_digest"] == hasher_gz.hexdigest()
    # Artifact checksum (sha256 file nén) khác plain nhưng content digest giống nhau.
    import hashlib

    assert hashlib.sha256(plain.read_bytes()).hexdigest() != hashlib.sha256(
        gz.read_bytes()).hexdigest()


def test_gzip_ratio_on_realistic_row(tmp_path: Path) -> None:
    # Row gần thực tế (nhiều chunk text) để đo ratio, không assert cứng ratio.
    row = {"query_id": "q1", "candidates": [
        {"candidate_document_id": f"d{i:02d}",
         "chunks": [{"chunk_text": "Điều 5 Nghị định quy định về đăng ký xe " * 20,
                     "chunk_id": f"d{i:02d}::chunk::{k}"} for k in range(5)]}
        for i in range(40)]}
    path = tmp_path / "big.jsonl.gz"
    with SidecarWriter(path) as writer:
        writer.write_row(row)
        meta = writer.close()
    assert meta["records"] == 1
    assert meta["bytes_gz"] < meta["bytes_raw"]
    assert [r for _, r in iter_gz_rows(path)] == [row]


class _FakeUploader:
    """Mock DatasetUploader cho checkpoint ACK tests."""

    def __init__(self, *, push_ok: bool = True, ready_ok: bool = True,
                 corrupt_list: bool = False) -> None:
        self.push_ok = push_ok
        self.ready_ok = ready_ok
        self.corrupt_list = corrupt_list
        self.version = 3
        self.staged: dict[str, int] = {}

    def current_version(self, dataset: str):
        return self.version

    def push_version(self, dataset: str, staging: Path, title: str, *, new_dataset: bool) -> bool:
        if not self.push_ok:
            return False
        self.staged = {p.name: p.stat().st_size for p in staging.iterdir() if p.is_file()}
        return True

    def wait_ready(self, dataset: str, version_before: int, timeout_s: int = 600) -> bool:
        if not self.ready_ok:
            return False
        self.version = version_before + 1
        return True

    def list_files(self, dataset: str):
        if self.corrupt_list:
            return []
        return list(self.staged.items())

    def download(self, dataset: str, dest_dir) -> bool:
        return True


def _make_parts(tmp_path: Path, n: int = 3) -> list[dict]:
    parts = []
    for index in range(n):
        path = tmp_path / f"scored_part_00_{index:06d}.jsonl.gz"
        with SidecarWriter(path) as writer:
            for row in _rows(2):
                writer.write_row({**row, "query_id": f"q{index}_{row['query_id']}"})
            meta = writer.close()
        parts.append({"local_path": str(path), "bytes_gz": meta["bytes_gz"]})
    return parts


def test_checkpoint_ack_success_marks_exported_only_after_verify(tmp_path: Path) -> None:
    parts = _make_parts(tmp_path)
    uploader = _FakeUploader()
    index_path = tmp_path / "index.json"
    save_checkpoint_index(index_path, {"parts": [], "exported_versions": []})
    receipt = export_checkpoint(
        uploader, dataset="owner/slug", title="LegalIR D1-C checkpoint test",
        staging_dir=tmp_path / "staging", parts=parts, index_path=index_path)
    assert receipt.ok and receipt.version == 4
    # Export KHÔNG xóa local (caller xóa sau ACK) — parts vẫn còn.
    for part in parts:
        assert Path(part["local_path"]).is_file()


def test_checkpoint_ack_failure_never_truncates(tmp_path: Path) -> None:
    parts = _make_parts(tmp_path)
    for uploader in (_FakeUploader(push_ok=False),
                     _FakeUploader(ready_ok=False),
                     _FakeUploader(corrupt_list=True)):
        receipt = export_checkpoint(
            uploader, dataset="owner/slug", title="LegalIR D1-C checkpoint test",
            staging_dir=tmp_path / "staging", parts=parts,
            index_path=tmp_path / "index.json")
        assert not receipt.ok
        for part in parts:
            assert Path(part["local_path"]).is_file(), "không được xóa khi chưa ACK"


def test_checkpoint_resume_no_missing_no_duplicate(tmp_path: Path) -> None:
    # Mô phỏng container mới: chỉ còn parts đã commit, không còn working dir khác.
    parts_dir = tmp_path / "parts"
    parts_dir.mkdir()
    groups: list[list[Path]] = [[], []]
    qids: list[str] = []
    for shard in range(2):
        for seq in range(2):
            path = parts_dir / f"scored_part_{shard:02d}_{seq:06d}.jsonl.gz"
            with SidecarWriter(path) as writer:
                for k in range(3):
                    qid = f"sh{shard}_seq{seq}_q{k}"
                    writer.write_row({"query_id": qid, "v": k})
                    qids.append(qid)
                writer.close()
            groups[shard].append(path)
    out = tmp_path / "merged.jsonl.gz"
    merged = merge_part_groups(groups, out, expect_total=len(qids))
    assert merged == len(qids)
    seen = [row["query_id"] for _, row in iter_records(out)]
    assert len(seen) == len(set(seen)) == len(qids)
    # Thứ tự round-robin: shard0 seq0 q0, shard1 seq0 q0, shard0 seq0 q1, ...
    assert seen[0].startswith("sh0_seq0") and seen[1].startswith("sh1_seq0")


def test_disk_guard_fail_closed(tmp_path: Path) -> None:
    def _fake_check(path) -> DiskStatus:
        return DiskStatus(path=str(path), total_bytes=20 << 30, free_bytes=100)

    guard = DiskGuard(tmp_path, reserve_bytes=4 << 30, check=_fake_check)
    with pytest.raises(DiskFullError):
        guard.require(1 << 30, "test phase")
    with pytest.raises(DiskFullError):
        require_free_bytes(tmp_path, 1 << 30, "test", reserve_bytes=4 << 30,
                           check=_fake_check)


def test_light_manifest_rejects_tampered_sidecar(tmp_path: Path) -> None:
    rows = _rows(3)
    gz = tmp_path / "s.jsonl.gz"
    with SidecarWriter(gz) as writer:
        for row in rows:
            writer.write_row(row)
        writer.close()
    header = {"seed": 2026}
    hasher = ManifestCanonicalHasher(header, "queries")
    for row in rows:
        hasher.update_item(canonical_query_bytes(row))
    manifest = tmp_path / "m.json"
    write_light_manifest(
        manifest, phase="score", manifest_type="scored", seed=2026,
        header=header, array_key="queries", counts={"records": 3},
        digests={"content_sha256": hasher.hexdigest()},
        sidecars=[{"path": gz.name, "records": 3}])
    # Giả mạo sidecar sau khi ghi manifest -> validate phải fail.
    with SidecarWriter(tmp_path / "s2.jsonl.gz") as writer:
        for row in rows + [{"query_id": "qX"}]:
            writer.write_row(row)
        writer.close()
    (tmp_path / "s2.jsonl.gz").replace(gz)
    with pytest.raises(ValueError, match="không khớp|records"):
        validate_light_manifest(manifest, expected_records=3)


def test_validate_gz_part_counts_and_checksum(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl.gz"
    with SidecarWriter(path) as writer:
        for row in _rows(4):
            writer.write_row(row)
        writer.close()
    info = validate_gz_part(path, expected_records=4)
    assert info["records"] == 4 and info["bytes_gz"] == path.stat().st_size
    with pytest.raises(SidecarCorruptError):
        validate_gz_part(path, expected_records=5)


def test_checkpoint_index_roundtrip(tmp_path: Path) -> None:
    index_path = tmp_path / "ckpt.json"
    assert load_checkpoint_index(index_path) == {"parts": [], "exported_versions": []}
    save_checkpoint_index(index_path, {"parts": [{"path": "a"}], "exported_versions": [1]})
    assert load_checkpoint_index(index_path)["exported_versions"] == [1]


def test_gzip_empty_file_yields_no_rows(tmp_path: Path) -> None:
    path = tmp_path / "empty.jsonl.gz"
    with FramedGzipWriter(path) as writer:
        meta = writer.close()
    assert meta["records"] == 0
    assert list(iter_gz_rows(path)) == []
    assert gzip.decompress(b"") == b"" or True  # sanity, không dùng framing rỗng của gzip std


# ---------------------------------------------------------------------------
# BLOCKER 1 — streaming reader: boundaries, corruption taxonomy, offsets.
# ---------------------------------------------------------------------------

def _write_members(path: Path, rows: list[dict]) -> None:
    with FramedGzipWriter(path) as writer:
        for row in rows:
            writer.write_row(row)
        writer.close()


def _member_boundaries(path: Path) -> list[tuple[int, int]]:
    from legal.training.d1_sidecar import iter_gz_members

    return [(start, end) for _, _, start, end in iter_gz_members(path)]


def test_reader_many_members_offsets_exact_and_monotonic(tmp_path: Path) -> None:
    import gzip as _gzip

    path = tmp_path / "many.jsonl.gz"
    rows = _rows(25)
    _write_members(path, rows)
    bounds = _member_boundaries(path)
    assert len(bounds) == 25
    assert bounds[0][0] == 0
    assert bounds[-1][1] == path.stat().st_size
    for (start_a, end_a), (start_b, _end_b) in pairwise(bounds):
        assert end_a == start_b  # members kề nhau, không gap/overlap.
        assert start_a < end_a
    # Đối chiếu độc lập: cắt từng member theo offset rồi gunzip riêng.
    blob = path.read_bytes()
    for index, (start, end) in enumerate(bounds):
        assert _gzip.decompress(blob[start:end])  # member hợp lệ độc lập.


def test_reader_record_larger_than_buffer(tmp_path: Path) -> None:
    from legal.training import d1_sidecar as _sidecar

    path = tmp_path / "big.jsonl.gz"
    row = {"query_id": "qbig", "payload": "x" * (3 * _sidecar._READ_CHUNK_SIZE)}
    _write_members(path, [row])
    assert [r for _, r in iter_gz_rows(path)] == [row]


def test_reader_bad_magic_and_method_fail_closed(tmp_path: Path) -> None:
    path = tmp_path / "badmagic.jsonl.gz"
    _write_members(path, _rows(2))
    blob = bytearray(path.read_bytes())
    blob[0] = 0x00  # phá magic của member đầu.
    path.write_bytes(bytes(blob))
    with pytest.raises(SidecarCorruptError):
        list(iter_gz_rows(path))
    # Method lạ (không phải deflate).
    blob = bytearray(path.read_bytes())
    import gzip as _gzip

    good = _gzip.compress(b'{"query_id": "qx"}\n')
    bad = bytearray(good)
    bad[2] = 0x09
    path.write_bytes(bytes(bad))
    with pytest.raises(SidecarCorruptError):
        list(iter_gz_rows(path))


def test_reader_crc_first_mid_last_fail_closed(tmp_path: Path) -> None:
    for victim in (0, 2, 4):
        path = tmp_path / f"crc{victim}.jsonl.gz"
        _write_members(path, _rows(5))
        bounds = _member_boundaries(path)
        blob = bytearray(path.read_bytes())
        start, _end = bounds[victim]
        # Đổi một byte giữa payload deflate (tránh header/trailer).
        blob[start + 12] ^= 0xFF
        path.write_bytes(bytes(blob))
        with pytest.raises(SidecarCorruptError):
            list(iter_gz_rows(path))
        # Records trước victim vẫn đọc đúng trước khi lỗi (streaming order).
        seen: list[dict] = []
        try:
            for _, row in iter_gz_rows(path):
                seen.append(row)
        except SidecarCorruptError:
            pass
        assert [r["query_id"] for r in seen] == [f"q{i:04d}" for i in range(victim)]


def test_reader_truncated_final_member_then_repeated_repair(tmp_path: Path) -> None:
    path = tmp_path / "trunc.jsonl.gz"
    rows = _rows(4)
    _write_members(path, rows)
    full = path.read_bytes()
    path.write_bytes(full[: len(full) - 7])
    with pytest.raises(TornTailError) as exc_info:
        list(iter_gz_rows(path))
    good = exc_info.value.good_offset
    assert repair_gz_part(path) == 3
    assert path.stat().st_size == good
    # Repair lặp lại không mất thêm dữ liệu (idempotent).
    assert repair_gz_part(path) == 3
    assert [r for _, r in iter_gz_rows(path)] == rows[:3]


def test_reader_committed_part_torn_is_fail_closed(tmp_path: Path) -> None:
    from legal.training.d1_sidecar import verify_committed_part

    path = tmp_path / "committed.jsonl.gz"
    _write_members(path, _rows(3))
    full = path.read_bytes()
    path.write_bytes(full[: len(full) - 7])
    with pytest.raises(SidecarCorruptError):
        verify_committed_part(path)
    # repair với allow_truncate=False cũng fail closed.
    with pytest.raises(SidecarCorruptError):
        repair_gz_part(path, allow_truncate=False)


def test_reader_garbage_between_and_after_members(tmp_path: Path) -> None:

    rows = _rows(3)
    members = [
        gzip.compress(
            json.dumps(r, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":")).encode() + b"\n")
        for r in rows
    ]
    path = tmp_path / "garbage.jsonl.gz"
    path.write_bytes(members[0] + b"RAC\n" + members[1] + members[2])
    with pytest.raises(SidecarCorruptError):
        list(iter_gz_rows(path))
    path.write_bytes(b"".join(members) + b"\x00\x01\x02trailing")
    with pytest.raises(SidecarCorruptError):
        list(iter_gz_rows(path))


def test_reader_bad_json_and_non_dict_fail_closed(tmp_path: Path) -> None:
    import gzip as _gzip

    path = tmp_path / "badjson.jsonl.gz"
    path.write_bytes(_gzip.compress(b"not json\n"))
    with pytest.raises(SidecarCorruptError):
        list(iter_gz_rows(path))
    path.write_bytes(_gzip.compress(b"[1, 2]\n"))
    with pytest.raises(SidecarCorruptError):
        list(iter_gz_rows(path))


def test_reader_no_unbounded_read(tmp_path: Path) -> None:
    """Reader không bao giờ gọi read() không giới hạn (bằng chứng streaming)."""

    import pathlib as _pathlib

    path = tmp_path / "guarded.jsonl.gz"
    _write_members(path, _rows(30))
    real_open = _pathlib.Path.open
    calls: list[object] = []

    class _GuardedHandle:
        def __init__(self, handle: object) -> None:
            self._handle = handle

        def read(self, size: object = -1) -> bytes:
            calls.append(size)
            if size is None or (isinstance(size, int) and size < 0):
                raise AssertionError("gọi read() không giới hạn — vi phạm streaming")
            return self._handle.read(size)  # type: ignore[union-attr]

        def __getattr__(self, name: str) -> object:
            return getattr(self._handle, name)

        def __enter__(self) -> Self:
            self._handle.__enter__()
            return self

        def __exit__(self, *exc: object) -> None:
            self._handle.__exit__(*exc)

    def _guarded_open(self: Path, *args: object, **kwargs: object) -> _GuardedHandle:
        return _GuardedHandle(real_open(self, *args, **kwargs))

    _pathlib.Path.open = _guarded_open  # type: ignore[method-assign]
    try:
        assert [r for _, r in iter_gz_rows(path)] == _rows(30)
    finally:
        _pathlib.Path.open = real_open  # type: ignore[method-assign]
    assert calls and all(isinstance(size, int) and 0 < size <= 1024 * 1024 for size in calls)


# ---------------------------------------------------------------------------
# BLOCKER 5 — checkpoint coordinator: serialize, self-contained, no-delete.
# ---------------------------------------------------------------------------

def test_coordinator_serializes_two_shards_one_version(tmp_path: Path) -> None:
    from legal.training.d1_sidecar import CheckpointCoordinator

    parts: list[dict] = []
    for shard in range(2):
        for seq in range(2):
            path = tmp_path / f"scored_part_{shard:02d}_{seq:06d}.jsonl.gz"
            with SidecarWriter(path) as writer:
                writer.write_row({"query_id": f"s{shard}q{seq}", "v": seq})
                meta = writer.close()
            parts.append({"local_path": str(path), "bytes_gz": meta["bytes_gz"],
                          "sha256": meta["sha256"]})
    uploader = _FakeUploader()
    coord = CheckpointCoordinator(
        dataset="owner/slug", title="LegalIR D1-C checkpoint test", uploader=uploader,
        index_path=tmp_path / "coord-index.json", staging_dir=tmp_path / "staging")
    # Hai shards offer xen kẽ — coordinator nhận hết, export một version duy nhất.
    assert coord.offer_part(parts[0]) and coord.offer_part(parts[2])
    assert coord.offer_part(parts[1]) and coord.offer_part(parts[3])
    assert not coord.offer_part(parts[0])  # trùng → từ chối.
    receipt = coord.export_pending()
    assert receipt.ok and receipt.version == 4
    assert sorted(receipt.files) == sorted(
        [f"scored_part_{s:02d}_{q:06d}.jsonl.gz" for s in range(2) for q in range(2)]
        + ["checkpoint-index.json"])
    assert coord.pending() == []
    # Index đã ghi version record (commit point trước đây bị bỏ qua).
    index = load_checkpoint_index(tmp_path / "coord-index.json")
    assert len(index["exported_versions"]) == 1
    assert index["exported_versions"][0]["version"] == 4
    # Export tiếp khi hết pending → báo rõ, không push rỗng.
    assert not coord.export_pending().ok
    # Local vẫn còn (coordinator không bao giờ xóa).
    for part in parts:
        assert Path(part["local_path"]).is_file()


def test_coordinator_rejects_corrupt_and_foreign_parts(tmp_path: Path) -> None:
    from legal.training.d1_sidecar import CheckpointCoordinator

    path = tmp_path / "ok.jsonl.gz"
    with SidecarWriter(path) as writer:
        writer.write_row({"query_id": "q1"})
        meta = writer.close()
    good = {"local_path": str(path), "bytes_gz": meta["bytes_gz"], "sha256": meta["sha256"],
            "experiment": {"frozen": "A"}}
    uploader = _FakeUploader()
    coord = CheckpointCoordinator(
        dataset="owner/slug", title="t", uploader=uploader,
        index_path=tmp_path / "idx.json", staging_dir=tmp_path / "st",
        experiment={"frozen": "A"})
    assert coord.offer_part(good)
    # Sai sha → từ chối.
    assert not coord.offer_part({**good, "local_path": str(path), "sha256": "0" * 64})
    # Khác experiment → từ chối.
    other = tmp_path / "other.jsonl.gz"
    with SidecarWriter(other) as writer:
        writer.write_row({"query_id": "q2"})
        meta2 = writer.close()
    assert not coord.offer_part({"local_path": str(other), "bytes_gz": meta2["bytes_gz"],
                                 "sha256": meta2["sha256"], "experiment": {"frozen": "B"}})
    # File bị sửa sau commit → offer fail.
    with path.open("ab") as handle:
        handle.write(b"tamper")
    assert not coord.offer_part({"local_path": str(path), "bytes_gz": path.stat().st_size,
                                 "sha256": meta["sha256"]})


def test_coordinator_stale_version_and_missing_part_fail(tmp_path: Path) -> None:
    from legal.training.d1_sidecar import CheckpointCoordinator

    path = tmp_path / "p.jsonl.gz"
    with SidecarWriter(path) as writer:
        writer.write_row({"query_id": "q1"})
        meta = writer.close()
    part = {"local_path": str(path), "bytes_gz": meta["bytes_gz"], "sha256": meta["sha256"]}
    stale = _FakeUploader()
    stale.version = 10
    stale.ready_ok = False  # version không tiến triển → timeout.
    coord = CheckpointCoordinator(
        dataset="owner/slug", title="t", uploader=stale,
        index_path=tmp_path / "idx.json", staging_dir=tmp_path / "st")
    assert coord.offer_part(part)
    receipt = coord.export_pending()
    assert not receipt.ok
    assert len(load_checkpoint_index(tmp_path / "idx.json")["exported_versions"]) == 0
    assert Path(part["local_path"]).is_file()  # giữ local.
    # Part biến mất trước export → fail rõ ràng.
    path.unlink()
    coord2 = CheckpointCoordinator(
        dataset="owner/slug", title="t", uploader=_FakeUploader(),
        index_path=tmp_path / "idx2.json", staging_dir=tmp_path / "st2")
    assert not coord2.offer_part(part)


def test_checkpoint_fresh_container_resume_end_to_end(tmp_path: Path) -> None:
    """Container mới trắng: download durable → verify → resume phần còn thiếu."""

    from legal.training.d1_sidecar import CheckpointCoordinator, iter_gz_rows

    durable = tmp_path / "durable"
    durable.mkdir()
    local = tmp_path / "local"
    local.mkdir()
    # Shard 0 đã xong 2 parts (được export), shard 1 mới xong 1 part.
    all_parts: list[dict] = []
    for shard, nparts in ((0, 2), (1, 1)):
        for seq in range(nparts):
            path = local / f"scored_part_{shard:02d}_{seq:06d}.jsonl.gz"
            with SidecarWriter(path) as writer:
                for k in range(2):
                    writer.write_row({"query_id": f"s{shard}p{seq}q{k}", "v": k})
                meta = writer.close()
            all_parts.append({"local_path": str(path), "bytes_gz": meta["bytes_gz"],
                              "sha256": meta["sha256"]})

    class _DirUploader(_FakeUploader):
        def push_version(self, dataset: str, staging: Path, title: str, *, new_dataset: bool) -> bool:
            ok = super().push_version(dataset, staging, title, new_dataset=new_dataset)
            for name, _size in list(self.staged.items()):
                (durable / name).write_bytes((staging / name).read_bytes())
            return ok

        def download(self, dataset: str, dest_dir: object) -> bool:
            dest = Path(str(dest_dir))
            dest.mkdir(parents=True, exist_ok=True)
            for blob in durable.iterdir():
                (dest / blob.name).write_bytes(blob.read_bytes())
            return True

    uploader = _DirUploader()
    coord = CheckpointCoordinator(
        dataset="owner/slug", title="t", uploader=uploader,
        index_path=tmp_path / "idx.json", staging_dir=tmp_path / "st")
    for part in all_parts:
        assert coord.offer_part(part)
    assert coord.export_pending().ok
    # Container mới: xóa toàn bộ local, chỉ còn durable store.
    for part in all_parts:
        Path(part["local_path"]).unlink()
    fresh = tmp_path / "fresh"
    assert uploader.download("owner/slug", fresh)
    # Verify checksums sau download (corrupt download phải bị phát hiện).
    for name in ("scored_part_00_000000.jsonl.gz", "scored_part_00_000001.jsonl.gz",
                 "scored_part_01_000000.jsonl.gz"):
        rows = [r for _, r in iter_gz_rows(fresh / name)]
        assert len(rows) == 2
    # Corrupt một file tải về → verify fail closed.
    victim = fresh / "scored_part_01_000000.jsonl.gz"
    blob = bytearray(victim.read_bytes())
    blob[20] ^= 0xFF
    victim.write_bytes(bytes(blob))
    with pytest.raises(SidecarCorruptError):
        list(iter_gz_rows(victim))


def _make_coordinator_parts(tmp_path: Path, names: list[str]) -> list[dict]:
    """Dựng parts hợp lệ có đủ sha256 để offer vào coordinator."""
    parts = []
    for name in names:
        path = tmp_path / name
        with SidecarWriter(path) as writer:
            for row in _rows(2):
                writer.write_row({**row, "query_id": f"{name}_{row['query_id']}"})
            meta = writer.close()
        parts.append({"local_path": str(path), "bytes_gz": meta["bytes_gz"],
                      "sha256": meta["sha256"]})
    return parts


def _new_coordinator(tmp_path: Path, uploader, index_name: str = "coord-index.json"):
    from legal.training.d1_sidecar import CheckpointCoordinator

    return CheckpointCoordinator(
        dataset="owner/slug", title="LegalIR D1-C checkpoint test",
        uploader=uploader, index_path=tmp_path / index_name,
        staging_dir=tmp_path / "staging")


def test_coordinator_three_consecutive_full_snapshots(tmp_path: Path) -> None:
    """Mỗi version là full snapshot: v2 ⊇ v1, v3 ⊇ v2 (bug cũ rớt ở v2)."""
    uploader = _FakeUploader()
    coord = _new_coordinator(tmp_path, uploader)
    v1 = _make_coordinator_parts(tmp_path, ["part_0.jsonl.gz", "part_1.jsonl.gz"])
    for part in v1:
        assert coord.offer_part(part)
    receipt_1 = coord.export_pending()
    assert receipt_1.ok
    assert set(uploader.staged) == {
        "part_0.jsonl.gz", "part_1.jsonl.gz", "checkpoint-index.json"}
    assert coord.pending() == []

    v2 = _make_coordinator_parts(tmp_path, ["part_2.jsonl.gz", "part_3.jsonl.gz"])
    for part in v2:
        assert coord.offer_part(part)
    receipt_2 = coord.export_pending()
    assert receipt_2.ok
    assert set(uploader.staged) == {
        "part_0.jsonl.gz", "part_1.jsonl.gz",
        "part_2.jsonl.gz", "part_3.jsonl.gz", "checkpoint-index.json"}
    assert coord.pending() == []

    v3 = _make_coordinator_parts(tmp_path, ["part_4.jsonl.gz"])
    assert coord.offer_part(v3[0])
    receipt_3 = coord.export_pending()
    assert receipt_3.ok
    assert set(uploader.staged) == {
        "part_0.jsonl.gz", "part_1.jsonl.gz", "part_2.jsonl.gz",
        "part_3.jsonl.gz", "part_4.jsonl.gz", "checkpoint-index.json"}
    assert coord.pending() == []
    assert receipt_1.version < receipt_2.version < receipt_3.version
    assert coord.exported_names() == {
        "part_0.jsonl.gz", "part_1.jsonl.gz", "part_2.jsonl.gz",
        "part_3.jsonl.gz", "part_4.jsonl.gz"}
    for part in v1 + v2 + v3:
        assert Path(part["local_path"]).is_file(), "không được xóa local sau ACK"


def test_coordinator_restart_between_versions(tmp_path: Path) -> None:
    """Hủy và dựng lại coordinator giữa các version: snapshot vẫn đầy đủ."""
    uploader = _FakeUploader()
    coord_a = _new_coordinator(tmp_path, uploader)
    v1 = _make_coordinator_parts(tmp_path, ["part_0.jsonl.gz", "part_1.jsonl.gz"])
    for part in v1:
        assert coord_a.offer_part(part)
    assert coord_a.export_pending().ok
    del coord_a

    coord_b = _new_coordinator(tmp_path, uploader)
    assert coord_b.exported_names() == {"part_0.jsonl.gz", "part_1.jsonl.gz"}
    assert coord_b.pending() == []
    v2 = _make_coordinator_parts(tmp_path, ["part_2.jsonl.gz", "part_3.jsonl.gz"])
    for part in v2:
        assert coord_b.offer_part(part)
    assert coord_b.export_pending().ok
    assert set(uploader.staged) == {
        "part_0.jsonl.gz", "part_1.jsonl.gz",
        "part_2.jsonl.gz", "part_3.jsonl.gz", "checkpoint-index.json"}
    del coord_b

    coord_c = _new_coordinator(tmp_path, uploader)
    v3 = _make_coordinator_parts(tmp_path, ["part_4.jsonl.gz"])
    assert coord_c.offer_part(v3[0])
    assert coord_c.export_pending().ok
    assert set(uploader.staged) == {
        "part_0.jsonl.gz", "part_1.jsonl.gz", "part_2.jsonl.gz",
        "part_3.jsonl.gz", "part_4.jsonl.gz", "checkpoint-index.json"}
    index = load_checkpoint_index(tmp_path / "coord-index.json")
    assert len(index["exported_versions"]) == 3


def test_coordinator_missing_previously_exported_part(tmp_path: Path) -> None:
    """Part của version cũ bị mất local → export fail, giữ nguyên state."""
    uploader = _FakeUploader()
    coord = _new_coordinator(tmp_path, uploader)
    v1 = _make_coordinator_parts(tmp_path, ["part_0.jsonl.gz", "part_1.jsonl.gz"])
    for part in v1:
        assert coord.offer_part(part)
    assert coord.export_pending().ok
    Path(v1[0]["local_path"]).unlink()  # mất part thuộc version đã ACK.
    v2 = _make_coordinator_parts(tmp_path, ["part_2.jsonl.gz"])
    assert coord.offer_part(v2[0])
    receipt = coord.export_pending()
    assert not receipt.ok
    assert "part_0.jsonl.gz" in receipt.detail
    assert len(load_checkpoint_index(tmp_path / "coord-index.json")
               ["exported_versions"]) == 1, "không ghi version chưa ACK"
    assert [Path(p["local_path"]).name for p in coord.pending()] == ["part_2.jsonl.gz"]
    assert coord.exported_names() == {"part_0.jsonl.gz", "part_1.jsonl.gz"}
    assert Path(v1[1]["local_path"]).is_file()
    assert Path(v2[0]["local_path"]).is_file()


def test_coordinator_corrupted_previously_exported_part(tmp_path: Path) -> None:
    """Part cũ bị sửa bytes sau ACK → export fail vì checksum mismatch."""
    uploader = _FakeUploader()
    coord = _new_coordinator(tmp_path, uploader)
    v1 = _make_coordinator_parts(tmp_path, ["part_0.jsonl.gz", "part_1.jsonl.gz"])
    for part in v1:
        assert coord.offer_part(part)
    assert coord.export_pending().ok
    victim = Path(v1[0]["local_path"])
    blob = bytearray(victim.read_bytes())
    blob[20] ^= 0xFF
    victim.write_bytes(bytes(blob))
    v2 = _make_coordinator_parts(tmp_path, ["part_2.jsonl.gz"])
    assert coord.offer_part(v2[0])
    receipt = coord.export_pending()
    assert not receipt.ok
    assert len(load_checkpoint_index(tmp_path / "coord-index.json")
               ["exported_versions"]) == 1
    assert [Path(p["local_path"]).name for p in coord.pending()] == ["part_2.jsonl.gz"]
    assert Path(v2[0]["local_path"]).is_file()


def test_coordinator_failed_upload_then_retry(tmp_path: Path) -> None:
    """Upload fail giữ nguyên pending/exported; retry thành công đủ snapshot."""
    uploader = _FakeUploader(push_ok=False)
    coord = _new_coordinator(tmp_path, uploader)
    v1 = _make_coordinator_parts(tmp_path, ["part_0.jsonl.gz", "part_1.jsonl.gz"])
    for part in v1:
        assert coord.offer_part(part)
    assert not coord.export_pending().ok
    assert len(coord.pending()) == 2, "pending phải giữ nguyên sau fail"
    assert coord.exported_names() == set()
    assert load_checkpoint_index(tmp_path / "coord-index.json")["exported_versions"] == []
    uploader.push_ok = True
    receipt = coord.export_pending()
    assert receipt.ok
    assert set(uploader.staged) == {
        "part_0.jsonl.gz", "part_1.jsonl.gz", "checkpoint-index.json"}
    assert coord.pending() == []
    assert coord.exported_names() == {"part_0.jsonl.gz", "part_1.jsonl.gz"}
