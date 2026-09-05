"""Test scripts/split_dev.py — protocol seed 2026 tái lập dev_500 chuẩn."""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_split_dev():
    spec = importlib.util.spec_from_file_location("split_dev", ROOT / "scripts" / "split_dev.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_split_dev_protocol_matches_existing_dev_500() -> None:
    """shuffle(seed 2026).500 đầu phải tái lập chính xác dev_500.json hiện tại."""
    train_path = ROOT / "data" / "legalir" / "train.json"
    dev_path = ROOT / "data" / "legalir" / "dev_500.json"
    if not train_path.exists() or not dev_path.exists():
        import pytest

        pytest.skip("data không có sẵn local")
    train = json.loads(train_path.read_text(encoding="utf-8"))
    dev = json.loads(dev_path.read_text(encoding="utf-8"))
    keys = list(train.keys())
    random.Random(2026).shuffle(keys)
    assert set(keys[:500]) == set(dev.keys())
    assert len(dev) == 500


def test_split_dev_writes_dev_and_rest(tmp_path: Path, capsys) -> None:
    module = _load_split_dev()
    source = tmp_path / "train.json"
    data = {str(index): {"question": f"q{index}"} for index in range(1000)}
    source.write_text(json.dumps(data), encoding="utf-8")
    sys.argv = ["split_dev.py", "--train", str(source), "--dev-size", "100"]
    try:
        module.main()
    finally:
        sys.argv = ["split_dev.py"]
    dev = json.loads((tmp_path / "dev_100.json").read_text(encoding="utf-8"))
    rest = json.loads((tmp_path / "train_rest.json").read_text(encoding="utf-8"))
    assert len(dev) == 100 and len(rest) == 900
    assert not (set(dev) & set(rest))  # không giao nhau
    assert set(dev) | set(rest) == set(data)  # đủ 1000 câu
    # deterministic: chạy lại ra cùng bộ
    random.Random(2026).shuffle(keys := list(data.keys()))
    assert set(keys[:100]) == set(dev)
