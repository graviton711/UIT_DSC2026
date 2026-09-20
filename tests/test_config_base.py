"""Test config machinery + 6 file configs (sau 05/09: 1-file-per-profile, không base:)."""

from __future__ import annotations

from pathlib import Path

import pytest

from legal.utils.config import load_config, require_seed

ROOT = Path(__file__).resolve().parents[1]


def test_no_base_machinery(tmp_path: Path) -> None:
    """`base:` đã bỏ — file phải tự chứa; key lạ phải fail-loud."""
    (tmp_path / "solo.yaml").write_text("seed: 7\n", encoding="utf-8")
    assert load_config(tmp_path / "solo.yaml")["seed"] == 7
    (tmp_path / "bad.yaml").write_text("base: solo.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="base"):
        load_config(tmp_path / "bad.yaml")


def test_unknown_top_level_key_fails(tmp_path: Path) -> None:
    """Typo top-level key phải lỗi ngay (trước đây im lặng rơi vào defaults)."""
    (tmp_path / "typo.yaml").write_text("retrievel:\n  candidate_k: 5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="retrievel"):
        load_config(tmp_path / "typo.yaml")


def test_six_config_files_exist() -> None:
    names = {
        "production.yaml",
        "smoke.yaml",
        "qa.yaml",
        "qa_extractive.yaml",
        "legacy_sparse.yaml",
        "legacy_hybrid.yaml",
    }
    for name in names:
        path = ROOT / "configs" / name
        assert path.exists(), name
        config = load_config(path)
        assert "base" not in config


def test_production_bit_identical_to_champion_chain() -> None:
    """production.yaml sections khớp chain hiện tại (adopt v5 19/09)."""
    config = load_config(ROOT / "configs/production.yaml")
    reranker = config["reranker"]
    dense = config["retrieval"]["dense"]
    assert reranker["type"] == "transformer"
    assert reranker["model_path"] == "artifacts/models/reranker-v5"
    assert reranker["candidate_k"] == 40
    assert reranker["batch_size"] == 64
    assert reranker["max_length"] == 2048
    assert reranker["retrieval_blend"] == 0.25
    assert reranker["chunk_k"] == 5
    assert "ltr_model" not in reranker  # LTR gỡ 16/09 — rerank-only
    assert dense["enabled"] is True
    assert dense["model"] == "AITeamVN/Vietnamese_Embedding_v2"
    assert dense["fusion"] == "rrf"
    assert dense["max_length"] == 1024
    assert dense["weight"] == 0.4
    assert config["seed"] == 2026
    assert config["data"]["documents"] == "data/legalir/selected_contexts"
    assert config["data"]["train_questions"] == "data/legalir/train.json"
    assert config["data"]["dev_questions"] == "data/legalir/dev_500.json"
    # Production vẫn rerank-only; section LTR chỉ cung cấp path cho chain
    # optional và không được tự gắn vào reranker.
    assert config["ltr"]["folds"] == 5
    assert config["ltr"]["save_model"] == "artifacts/ltr_rerank_cross_fullv3.txt"
    assert config["training"]["max_steps"] == 2351
    assert config["training"]["pairs_path"] == "artifacts/training_pairs_v3.jsonl"
    assert config["output"]["rankings_out"] == "artifacts/rankings_dev_full.json"
    assert config["output"]["submission"] == "submissions/ir/submission.zip"


def test_legacy_configs_preserved() -> None:
    """2 file biên bản giữ nguyên semantic cũ (sparse 0.8153 / hybrid 0.9277)."""
    sparse = load_config(ROOT / "configs/legacy_sparse.yaml")
    assert sparse["retrieval"]["dense"]["enabled"] is False
    assert sparse["reranker"]["type"] == "none"
    hybrid = load_config(ROOT / "configs/legacy_hybrid.yaml")
    assert hybrid["retrieval"]["dense"]["enabled"] is True
    assert hybrid["reranker"]["model_path"] == "artifacts/models/reranker-lora-micro"


def test_qa_configs_preserved() -> None:
    qa = load_config(ROOT / "configs/qa.yaml")
    assert qa["generation"]["model_path"] == "artifacts/models/qa-lora"
    assert qa["output"]["submission"] == "submissions/qa/submission.zip"
    extractive = load_config(ROOT / "configs/qa_extractive.yaml")
    assert extractive["generation"]["type"] == "extractive"
    assert extractive["retrieval"]["dense"]["enabled"] is False


def test_require_seed_fails_loud(tmp_path: Path) -> None:
    """Fix 14/09: seed là load-bearing — thiếu/sai type phải raise, không
    default câm 2026 (từng che mất config thiếu seed)."""
    assert require_seed(load_config(ROOT / "configs/production.yaml")) == 2026
    (tmp_path / "noseed.yaml").write_text("retrieval: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="seed"):
        require_seed(load_config(tmp_path / "noseed.yaml"))
    with pytest.raises(ValueError, match="seed"):
        require_seed({})
    with pytest.raises(TypeError, match="seed"):
        require_seed({"seed": "2026"})
    with pytest.raises(TypeError, match="seed"):
        require_seed({"seed": True})
