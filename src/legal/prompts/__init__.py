from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

PROMPTS_DIR = Path(__file__).parent
_PLACEHOLDER_RE = re.compile(r"{{\s*(\w+)\s*}}")
_CACHE: dict[str, str] = {}


def load_prompt(name: str) -> str:
    """Load a prompt template from the prompts directory (cached)."""
    template = _CACHE.get(name)
    if template is None:
        path = PROMPTS_DIR / f"{name}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"Không có prompt template: {name}")
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or "template" not in payload:
            raise ValueError(f"Prompt {name} phải có key 'template'")
        template = str(payload["template"]).strip()
        _CACHE[name] = template
    return template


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
