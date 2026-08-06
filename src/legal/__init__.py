"""UIT DSC 2026 LegalIR and LegalQA toolkit."""

import os
from pathlib import Path

__version__ = "0.4.0"

_CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "huggingface"
os.environ.setdefault("HF_HOME", str(_CACHE_DIR))
