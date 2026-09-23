"""Regression tests cho cơ chế đóng gói kernel Kaggle.

Bug 22/09: `render_script` dùng `str.replace` toàn cục trong khi docstring của
`scripts/kaggle_runtime.py` nhắc lại token `__B64_ZIP__` → payload base64
512KB bị nhúng 2 lần → staged `kaggle_run.py` 1.070.927 bytes > giới hạn
source Kaggle ~1 MiB → SaveKernel HTTP 400.
"""

from __future__ import annotations

import base64
import gzip
import importlib.util
import io
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
_RUNTIME = SCRIPTS_DIR / "kaggle_runtime.py"
_CLI = SCRIPTS_DIR / "kaggle_cli.py"

PLACEHOLDERS = (
    "__B64_ZIP__",
    "__MODULE__",
    "__ARGS__",
    "__MOUNTS__",
    "__ENV_VARS__",
    "__PUSH_DATASETS__",
)


def _load_cli():
    spec = importlib.util.spec_from_file_location("kernel_pack_cli", _CLI)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_placeholders_occur_once_in_template() -> None:
    """Mọi placeholder chỉ xuất hiện đúng 1 lần (vị trí gán) — comment/docstring
    không được nhắc lại token, nếu không render nhúng trùng payload."""
    text = _RUNTIME.read_text(encoding="utf-8")
    for placeholder in PLACEHOLDERS:
        assert text.count(placeholder) == 1, (
            f"{placeholder} xuất hiện {text.count(placeholder)} lần "
            f"trong {_RUNTIME.name} (cần đúng 1)"
        )


def test_render_embeds_payload_once() -> None:
    """File render chỉ chứa đúng 1 bản payload base64."""
    cli = _load_cli()
    rendered = cli.render_script(
        "ir",
        "mine-negatives --config configs/production.yaml --use-hybrid-candidates "
        "--inference-window --negatives 15 --random 0 --neg-min-rank 1 "
        "--out artifacts/training_pairs_v6.jsonl "
        "--override training.cap_pos=null --override training.cap_hard=null",
        ["data", "out-index"],
        ["out-pairs-v6"],
    )
    payload = cli.pack_source()
    assert payload not in ("", None)
    assert rendered.count(payload) == 1
    for placeholder in PLACEHOLDERS:
        assert placeholder not in rendered


def test_rendered_size_under_limit() -> None:
    """Staged render + metadata phải dưới giới hạn Kaggle và ngưỡng warn 900KB."""
    cli = _load_cli()
    rendered = cli.render_script("ir", "mine-negatives --help", ["data"], None)
    staged = len(rendered.encode("utf-8")) + 4096  # metadata + headroom
    assert staged < cli.KERNEL_SOURCE_LIMIT_BYTES
    assert staged < cli.KERNEL_SOURCE_WARN_BYTES


def _expected_tree_files() -> dict[str, bytes]:
    cli = _load_cli()
    return {
        path.relative_to(ROOT).as_posix(): path.read_bytes()
        for path in cli._source_files()
    }


def test_pruned_walk_matches_legacy_rglob() -> None:
    """Walk prune (_source_files) phải cho cùng tập file với rglob + filter cũ
    (đổi cách duyệt chỉ tăng tốc, không đổi bundle)."""
    cli = _load_cli()
    legacy = sorted(
        path.relative_to(ROOT).as_posix()
        for path in ROOT.rglob("*")
        if cli._is_source_file(path)
    )
    pruned = sorted(
        path.relative_to(ROOT).as_posix() for path in cli._source_files()
    )
    assert pruned == legacy


def test_pack_roundtrip_matches_tree() -> None:
    """Nội dung giải nén từ pack_source phải byte-identical với cây source
    (đổi compresslevel chỉ thu nhỏ wrapper, không đổi nội dung)."""
    cli = _load_cli()
    expected = _expected_tree_files()
    assert expected, "bundle rỗng — _is_source_file lọc sai?"
    raw = base64.b64decode(cli.pack_source())
    assert raw[:2] == b"\x1f\x8b"
    with zipfile.ZipFile(io.BytesIO(gzip.decompress(raw))) as archive:
        actual = {info.filename: archive.read(info.filename) for info in archive.infolist()}
    assert set(actual) == set(expected)
    for name, data in expected.items():
        assert actual[name] == data, f"lệch nội dung: {name}"


def test_pack_deterministic() -> None:
    """Pack 2 lần (rebuild, không dùng cache) cho cùng base64."""
    cli = _load_cli()
    cli._PACK_SOURCE_CACHE = None
    first = cli.pack_source()
    cli._PACK_SOURCE_CACHE = None
    cli._PACK_SOURCE_MTIME = 0.0
    second = cli.pack_source()
    assert first == second


def test_render_rejects_duplicate_placeholder(tmp_path: Path) -> None:
    """Template có placeholder trùng phải die loud thay vì nhúng payload 2 lần."""
    cli = _load_cli()
    bad = tmp_path / "bad_runtime.py"
    bad.write_text(
        "B64_ZIP = __B64_ZIP__\n# nhắc lại __B64_ZIP__ trong comment\n"
        'MODULE = __MODULE__\nARGS = __ARGS__\nMOUNTS = __MOUNTS__\n'
        "ENV_VARS = __ENV_VARS__\nPUSH_DATASETS = __PUSH_DATASETS__\n",
        encoding="utf-8",
    )
    monkeypatched_runtime = cli.RUNTIME
    cli.RUNTIME = bad
    try:
        with pytest.raises(SystemExit):
            cli.render_script("ir", "cmd", [], None)
    finally:
        cli.RUNTIME = monkeypatched_runtime


def test_check_kernel_size_dies_when_oversized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preflight phải chặn khi staged vượt giới hạn và cho qua khi nhỏ."""
    cli = _load_cli()
    monkeypatch.setattr(cli, "KERNEL_DIR", tmp_path)
    (tmp_path / "kaggle_run.py").write_bytes(b"x" * (cli.KERNEL_SOURCE_LIMIT_BYTES + 1))
    with pytest.raises(SystemExit):
        cli.check_kernel_size()
    (tmp_path / "kaggle_run.py").write_bytes(b"x" * 100)
    assert cli.check_kernel_size() == 100
