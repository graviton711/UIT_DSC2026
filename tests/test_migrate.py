"""Khóa migrate script: coverage datasets sống + marker/title hợp lệ.

Bài học 20/09: script migrate chỉ chuyển 4 datasets cũ (data/index/lexical/
micro-adapter) trong khi chain sống cần 13 — acc mới migrate xong vẫn không
train/eval/predict được gì. Test này bắt mọi dataset IR còn sống phải có mặt
trong SLUGS (trừ retired + Task-2 + baseline cũ, liệt kê rõ ở dưới).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_migrate():
    spec = importlib.util.spec_from_file_location(
        "kaggle_migrate_mod", SCRIPTS / "kaggle_migrate.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


# Dataset IR còn sống = DATASETS trong kaggle_cli.py trừ retired (xem
# RETIRED_DATASETS ở test_no_orphans.py), trừ out-qa-generator (Task 2,
# track khác), trừ out-pairs-v3 + out-reranker (baseline cũ diagnostic —
# rollback bằng git + train lại, không migrate).
def test_slugs_cover_live_datasets() -> None:
    mod = _load_migrate()
    expected = {
        "legalir-data",
        "legalir-out-index",
        "legalir-out-lexical",
        "legalir-out-candidates",
        "legalir-out-pairs-v5",
        "legalir-out-pairs-v6",
        "legalir-out-reranker-v5",
        "legalir-out-reranker-v6",
        "legalir-out-reranker-v7",
        "legalir-out-reranker-v8",
        "legalir-out-reranker-v9",
        "legalir-out-reranker-v10",
        "legalir-out-reranker-vn",
        "legalir-out-reranker-v10ln",
        "legalir-out-pairs-v10c",
        "legalir-out-reranker-v10c",
        "legalir-out-embed-e1",
        "legalir-out-index-e1",
        "legalir-out-pairs-e1",
        "legalir-out-reranker-e1",
        "legalir-out-candidates-e1",
        "legalir-out-qembs",
        "legalir-out-scores",
    }
    assert {slug for slug, _ in mod.SLUGS} == expected


def test_every_slug_has_marker_and_valid_title() -> None:
    mod = _load_migrate()
    for slug, title in mod.SLUGS:
        assert slug in mod.MARKER, f"slug {slug} thiếu MARKER — skip/poll mù"
        assert mod.MARKER[slug], f"marker rỗng cho {slug}"
        assert 6 <= len(title) <= 50, f"title dataset {len(title)} ký tự: {title!r}"


def test_has_marker_ignores_empty_and_keep_only() -> None:
    mod = _load_migrate()
    items = [{"name": "training_pairs_v6.jsonl", "size": 100}, {"name": ".keep", "size": 4}]
    assert mod.has_marker(items, "training_pairs_v6.jsonl")
    assert not mod.has_marker(items, "qembs_train.npz")
    assert not mod.has_marker([{"name": "x.npz", "size": 0}], "x.npz")  # file 0 byte


def test_walk_marker_finds_nested_path(tmp_path) -> None:
    mod = _load_migrate()
    nested = tmp_path / "models" / "reranker-v9"
    nested.mkdir(parents=True)
    (nested / "adapter_model.safetensors").write_bytes(b"0")
    assert mod.walk_marker(str(tmp_path), "reranker-v9/adapter")
    assert not mod.walk_marker(str(tmp_path), "reranker-v5/adapter")
