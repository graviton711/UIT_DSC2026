from __future__ import annotations

import sys
import time
from collections.abc import Callable
from typing import Any

from .logging import get_logger


def force_utf8_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")


def run_cli(func: Callable[[Any], None], args: Any) -> None:
    """Bọc một lệnh CLI: bắt KeyboardInterrupt → log "dừng an toàn", exit 130.

    Cache ghi qua `write_atomic` (`.tmp` + `os.replace`) nên ngắt giữa chừng
    không làm corrupt joblib/npz/JSONL/DuckDB.
    """
    logger = get_logger("cli")
    started = time.perf_counter()
    try:
        func(args)
    except KeyboardInterrupt:
        logger.warning(
            "Bị ngắt bởi Ctrl+C sau %.1fs — dừng an toàn (exit code 130)",
            time.perf_counter() - started,
        )
        raise SystemExit(130) from None
