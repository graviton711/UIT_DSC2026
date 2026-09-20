from __future__ import annotations

import json
from collections.abc import Iterable
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

# Top-level keys hợp lệ — typo trong yaml phải lỗi ngay thay vì im lặng rơi vào
# defaults (config gộp 1-file-per-profile: sai key = sai pipeline).
KNOWN_TOP_LEVEL_KEYS = frozenset(
    {"seed", "logging", "data", "retrieval", "reranker", "training",
     "generation", "memory", "output"}
)  # "ltr" gỡ 16/09 — section ltr.* cũ giờ fail-loud như typo

DEFAULT_CONFIG: dict[str, Any] = {
    # KHÔNG có "seed" ở đây (fix 14/09): seed là load-bearing, default câm
    # gây lệch reproduce khó truy — thiếu là lỗi ngay qua require_seed().
    # Mọi file configs/ đều đã khai seed.
    "logging": {"level": "INFO", "file": "artifacts/logs/runtime.log"},
    "retrieval": {
        "word_weight": 0.55,
        "char_weight": 0.35,
        "reference_weight": 0.10,
        "word_scoring": "tfidf",
        "bm25": {"k1": 1.2, "b": 0.75},
        "word_ngram_range": [1, 2],
        "char_ngram_range": [3, 5],
        "max_word_features": 250_000,
        "max_char_features": 350_000,
        "candidate_k": 250,
        "dense": {"enabled": False, "weight": 0.4, "batch_size": 8, "max_length": 1024},
    },
    "reranker": {
        "type": "none",
        "candidate_k": 80,
        "batch_size": 4,
        "max_length": 1024,
        "retrieval_blend": 0.2,
    },
    "output": {"top_k": 5, "minimum_documents": 3, "maximum_documents": 5},
}


def _deep_update(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def default_config() -> dict[str, Any]:
    return deepcopy(DEFAULT_CONFIG)


def _apply_overrides(config: dict[str, Any], overrides: Iterable[str]) -> None:
    for item in overrides:
        key, _, raw_value = item.partition("=")
        if not key or not raw_value:
            raise ValueError(f"Override phải có dạng key=value: {item!r}")
        try:
            value = json.loads(raw_value)
        except json.JSONDecodeError:
            value = raw_value
        node = config
        parts = key.split(".")
        for part in parts[:-1]:
            child = node.get(part)
            if not isinstance(child, dict):
                child = {}
                node[part] = child
            node = child
        node[parts[-1]] = value


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> dict[str, Any]:
    config_path = Path(path).resolve()
    user_config = _load_yaml(config_path)
    if "base" in user_config:
        # Kế thừa giữa file đã bỏ 05/09 — 1-file-per-profile, file tự chứa.
        raise ValueError(
            f"{config_path.name}: key 'base' không còn được hỗ trợ — "
            "config phải tự chứa (xem configs/README.md)"
        )
    unknown = set(user_config) - KNOWN_TOP_LEVEL_KEYS - {"_config_path", "_project_root"}
    if unknown:
        raise ValueError(
            f"{config_path.name}: key không hợp lệ: {sorted(unknown)} — "
            f"hợp lệ: {sorted(KNOWN_TOP_LEVEL_KEYS)}"
        )
    config = _deep_update(default_config(), user_config)
    _apply_overrides(config, overrides)
    config["_config_path"] = str(config_path)
    config["_project_root"] = str(config_path.parent.parent)
    return config


def require_seed(config: dict[str, Any]) -> int:
    """Seed BẮT BUỘC — fail-loud thay vì default câm.

    `config.get("seed", 2026)` từng che mất config thiếu seed, gây lệch
    reproduce không truy được nguồn. Thiếu/sai type là lỗi ngay tại load.
    """
    seed = config.get("seed")
    if seed is None:
        raise ValueError(
            f"config thiếu 'seed' integer — mọi file configs/ phải khai "
            f"(nhận được: {seed!r})"
        )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"config 'seed' phải là integer — nhận được {seed!r}")
    return seed


def project_path(config: dict[str, Any], value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return Path(config["_project_root"]) / path
