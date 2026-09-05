from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).parent
_PLACEHOLDER_RE = re.compile(r"{{\s*(\w+)\s*}}")
_CACHE: dict[str, dict[str, Any]] = {}


def load_prompt_payload(name: str) -> dict[str, Any]:
    """Load full prompt payload (system_prompt/few_shot_examples/template...)."""
    payload = _CACHE.get(name)
    if payload is None:
        path = _PROMPTS_DIR / f"{name}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"Không có prompt template: {name}")
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or "template" not in payload:
            raise ValueError(f"Prompt {name} phải có key 'template'")
        _CACHE[name] = payload
    return payload


def load_prompt(name: str) -> str:
    """Load a prompt template from the prompts directory (cached)."""
    return str(load_prompt_payload(name)["template"]).strip()


def render_prompt(name: str, **kwargs: Any) -> str:
    """Render a prompt template. Values may be strings or callables receiving
    the full kwargs dict (used to format list-valued context blocks)."""
    template = load_prompt(name)

    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in kwargs:
            raise KeyError(f"Prompt {name} cần biến: {key}")
        value = kwargs[key]
        if callable(value):
            value = value(kwargs)
        return str(value)

    return _PLACEHOLDER_RE.sub(replace, template)
