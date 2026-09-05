from __future__ import annotations

import logging
import sys
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

LOG_FORMAT = "%(asctime)s %(levelname)-7s [%(name)s] %(message)s"
TIME_FORMAT = "%H:%M:%S"


def setup_logging(level: str | int = logging.INFO, log_file: str | Path | None = None) -> None:
    """Cấu hình logging chung cho toàn pipeline.

    Console log ra stderr — stdout chỉ dành cho JSON kết quả để script có thể
    parse. Log file mặc định `artifacts/logs/runtime.log`, ghi append giữa các
    lần chạy. Idempotent: gọi lại chỉ thay đổi level, không nhân đôi handler.
    """
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)
    root = logging.getLogger("legal")
    root.setLevel(level)
    if log_file:
        # mkdir TRƯỚC guard idempotent — lần gọi sau (handlers đã tồn tại)
        # vẫn phải bảo đảm parent tồn tại, không phụ thuộc thứ tự caller.
        destination = Path(log_file)
        destination.parent.mkdir(parents=True, exist_ok=True)
    if root.handlers:
        return
    formatter = logging.Formatter(LOG_FORMAT, datefmt=TIME_FORMAT)
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(formatter)
    root.addHandler(console)
    if log_file:
        destination = Path(log_file)
        file_handler = logging.FileHandler(destination, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"legal.{name}")


@contextmanager
def stage(logger: logging.Logger, message: str) -> Iterator[None]:
    """Log bắt đầu và thời gian hoàn thành của một stage trong pipeline."""
    started = time.perf_counter()
    logger.info("Bắt đầu %s", message)
    try:
        yield
    except BaseException:
        logger.error("Thất bại %s sau %.1fs", message, time.perf_counter() - started)
        raise
    logger.info("Hoàn tất %s sau %.1fs", message, time.perf_counter() - started)


class _FallbackProgress:
    """Progress không phụ thuộc tqdm: log mỗi N phần tử khi tqdm thiếu."""

    def __init__(
        self,
        iterable: Iterable[Any],
        desc: str,
        total: int | None,
        every: int,
        logger: logging.Logger,
    ):
        self._iterable = iterable
        self._desc = desc
        self._total = total
        self._every = every
        self._logger = logger
        self._count = 0

    def __iter__(self) -> Iterator[Any]:
        step = max(self._every, (self._total or 0) // 10)
        for item in self._iterable:
            yield item
            self._count += 1
            if self._total is not None and self._count % step == 0:
                self._logger.info("%s: %d/%d", self._desc, self._count, self._total)


def progress(
    iterable: Iterable[Any],
    desc: str,
    total: int | None = None,
    unit: str = "it",
    every: int = 200,
    logger: logging.Logger | None = None,
) -> Iterable[Any]:
    """Progress bar tqdm ra stderr (không phá stdout JSON); fallback log mỗi N phần tử.

    Khi stderr không phải TTY (pipe qua remote runtime như Kaggle), tqdm
    in mỗi update thành một dòng mới → spam log. Khi đó dùng fallback log.
    """
    if not sys.stderr.isatty():
        fallback = _FallbackProgress(iterable, desc, total, every, logger or get_logger("progress"))
        return fallback
    try:
        from tqdm import tqdm
    except ImportError:
        fallback = _FallbackProgress(iterable, desc, total, every, logger or get_logger("progress"))
        return fallback
    return tqdm(iterable, desc=desc, total=total, unit=unit, file=sys.stderr)
