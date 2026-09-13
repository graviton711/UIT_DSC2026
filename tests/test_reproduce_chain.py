"""Test chain reproduce trong README — 0 override, mọi config resolve đúng."""

from __future__ import annotations

from pathlib import Path

import pytest

from legal.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_readme_chain_has_no_overrides_or_training_flags() -> None:
    """Chain reproduce Task 1 trong README phải chỉ gồm lệnh --config (1 param)."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    chain = readme.split("## 3. Reproduce Task 1")[1].split("## 4. Reproduce Task 2")[0]
    assert "--override" not in chain
    assert "--rankings-out" not in chain
    assert "--questions" not in chain
    assert "--submission" not in chain
    assert "--output" not in chain
    assert "--pairs" not in chain
    # Mỗi lệnh legal/train_ltr chỉ có --config (hoặc 0 param)
    commands = [
        line.strip().rstrip("`").strip()
        for line in chain.splitlines()
        if line.strip().startswith("uv run") and "legal --task" in line
    ]
    assert len(commands) >= 5
    for command in commands:
        plain = command.replace("uv run ", "").replace("legal ", "")
        assert "--override" not in plain, command


def test_production_training_config_resolution() -> None:
    """production.yaml training.*: khớp bộ hyperparams production cũ."""
    config = load_config(ROOT / "configs/production.yaml")
    training = config["training"]
    assert training["pairs_path"] == "artifacts/training_pairs_v3.jsonl"
    assert training["output"] == "artifacts/models/reranker-lora"
    assert training["base_model"] == "BAAI/bge-reranker-v2-m3"
    assert training["epochs"] == 1.0
    assert training["max_length"] == 2048
    assert training["batch_size"] == 8
    assert training["gradient_accumulation"] == 1
    assert training["max_steps"] == 2351
    assert training["save_steps"] == 400
    assert training["gradient_checkpointing"] is True
    assert training["group_by_length"] is True
    assert training["pos_per_question"] == 1
    assert training["neg_hard_per_question"] == 5
    assert training["neg_random_per_question"] == 0
    # Champion protocol mine: cap trên thứ tự sample + loại dev ở tầng pairs
    assert training["cap_pos"] == 1
    assert training["cap_hard"] == 5
    assert training["exclude_dev"] is True
    # mine chạy trên FULL train.json (thứ tự gốc — đúng mine gốc 17/08)
    assert config["data"]["train_questions"] == "data/legalir/train.json"


def test_production_ltr_config_resolution() -> None:
    config = load_config(ROOT / "configs/production.yaml")
    assert config["ltr"]["rankings"] == "artifacts/rankings_dev_full.json"
    assert config["ltr"]["save_model"] == "artifacts/ltr_rerank_cross_fullv3.txt"
    assert config["ltr"]["cross_variant"] == "v3"
    assert config["ltr"]["folds"] == 5
    assert config["data"]["dev_questions"] == "data/legalir/dev_500.json"
    # adapter full + chunk_k 5 + dense rrf (khớp dump config)
    assert config["reranker"]["model_path"] == "artifacts/models/reranker-lora"
    assert config["reranker"]["chunk_k"] == 5


def test_production_rankings_out() -> None:
    config = load_config(ROOT / "configs/production.yaml")
    assert config["output"]["rankings_out"] == "artifacts/rankings_dev_full.json"
    assert config["data"]["dev_questions"] == "data/legalir/dev_500.json"


def test_champion_has_submission_default() -> None:
    """validate không cần --submission — config tự suy."""
    config = load_config(ROOT / "configs/production.yaml")
    assert config["output"]["submission"] == "submissions/ir/submission.zip"


def test_qa_generation_path_consistency() -> None:
    """generation.model_path = output của train-generator (hết drift QA)."""
    config = load_config(ROOT / "configs/qa.yaml")
    assert config["generation"]["model_path"] == "artifacts/models/qa-lora"
    assert config["output"]["submission"] == "submissions/qa/submission.zip"


@pytest.mark.parametrize(
    "config_name",
    ["production", "smoke", "qa", "qa_extractive", "legacy_sparse", "legacy_hybrid"],
)
def test_production_configs_exist(config_name: str) -> None:
    path = ROOT / "configs" / f"{config_name}.yaml"
    assert path.exists()
    config = load_config(path)
    assert "base" not in config


# Path output của smoke — KHÔNG được trùng artifact production. model_path kế
# thừa từ base chỉ dùng bởi evaluate/predict (các config đó tự override);
# train_ltr.py không đọc nó. db_path chỉ ghi bởi step index-dense.
SMOKE_OUTPUT_KEYS_BY_STEP = {
    "smoke.mine": [("training", "pairs_path")],
    "smoke.index": [("indexing", "db_path")],
    "smoke.train": [("training", "output")],
    "smoke.preltr": [("output", "rankings_out")],
    "smoke.ltr": [("ltr", "rankings"), ("ltr", "save_model"), ("ltr", "oof_out")],
    "smoke.champion": [("reranker", "model_path"), ("reranker", "ltr_model"),
                          ("output", "submission")],
}

PRODUCTION_ARTIFACTS = {
    "artifacts/training_pairs_v3.jsonl",
    "artifacts/models/reranker-lora",
    "artifacts/rankings_dev_full.json",
    "artifacts/ltr_rerank_cross_fullv3.txt",
    "artifacts/ltr_oof_orders.json",
    "artifacts/index/legal.duckdb",
    "submissions/ir/submission.zip",
    "data/legalir/documents.json",
    "data/legalir/train.json",
    "data/legalir/train_rest.json",
    "data/legalir/dev_500.json",
    "data/legalir/public_test/public-official.json",
}

# Input data mà bước đó thực sự đọc — smoke phải trỏ fixture (nếu step dùng).
SMOKE_INPUT_KEYS = [
    ("data", "documents"),
    ("data", "train_questions"),
    ("data", "dev_questions"),
    ("data", "test_questions"),
]


def _config_value(config: dict, section: str, key: str) -> str | None:
    return (config.get(section) or {}).get(key)


def test_smoke_configs_do_not_clobber_production() -> None:
    """Mọi path data + output của smoke nằm trong vùng smoke — 0 đè production."""
    config = load_config(ROOT / "configs/smoke.yaml")
    smoke_outputs = [
        ("training", "pairs_path"), ("training", "output"),
        ("indexing", "db_path"), ("output", "rankings_out"),
        ("output", "submission"), ("reranker", "model_path"),
        ("reranker", "ltr_model"), ("ltr", "rankings"),
        ("ltr", "save_model"), ("ltr", "oof_out"),
    ]
    for section, key in smoke_outputs:
        value = _config_value(config, section, key)
        if value is not None:
            assert value not in PRODUCTION_ARTIFACTS, f"{section}.{key}={value}"
    for section, key in SMOKE_INPUT_KEYS:
        value = _config_value(config, section, key)
        assert value and "smoke_data" in value, f"{section}.{key}={value}"


def test_smoke_configs_inherit_production_params() -> None:
    """Smoke chỉ đổi data + thời gian/VRAM — semantic params = production."""
    smoke = load_config(ROOT / "configs/smoke.yaml")
    train = smoke["training"]
    assert train["max_steps"] == 20
    # batch 4 × grad-accum 2 = effective 8 = production (giảm VRAM, không đổi semantic)
    assert train["batch_size"] * train["gradient_accumulation"] == 8
    assert train["base_model"] == "BAAI/bge-reranker-v2-m3"
    reranker = smoke["reranker"]
    assert reranker["candidate_k"] == 40  # kế thừa production
    assert reranker["batch_size"] == 4  # VRAM 4GB — throughput knob, không đổi semantic
    assert reranker["max_length"] == 512  # cắt đuôi chunk — eyeball thôi
    assert reranker["chunk_k"] == 5
    assert reranker["type"] == "transformer"
    assert smoke["ltr"]["cross_variant"] == "v3"  # kế thừa production
    assert smoke["ltr"]["folds"] == 5
    assert smoke["output"]["top_k"] == 5
    assert smoke["output"]["minimum_documents"] == 3
    assert smoke["output"]["maximum_documents"] == 5


def test_smoke_dev_questions_match_split_dev_output() -> None:
    """split_dev ghi dev_{dev_size}.json — smoke (dev 20) trỏ dev_20.json."""
    config = load_config(ROOT / "configs/smoke.yaml")
    assert config["data"]["dev_questions"] == "artifacts/smoke_data/dev_20.json"
