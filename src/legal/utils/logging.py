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


def memory_snapshot(
    disk_path: str | Path | None = None,
    cgroup_base: str | Path | None = None,
) -> dict[str, Any]:
    """Best-effort process/host/GPU/disk numbers for long-phase heartbeats.

    Mọi field đều optional (None khi không đọc được) để caller không bao giờ
    crash vì instrumentation. Không import torch nếu process chưa import —
    tránh side-effect nặng từ logging helper. ``disk_path`` bật thêm
    disk_used/free; ``cgroup_base`` cho phép test với sysfs giả lập.
    """

    snap: dict[str, Any] = {
        "rss_mb": None,
        "cgroup_current_mb": None,
        "cgroup_max_mb": None,
        "cgroup_anon_mb": None,
        "cgroup_file_mb": None,
        "disk_used_gb": None,
        "disk_free_gb": None,
        "gpu_allocated_mb": None,
        "gpu_reserved_mb": None,
    }
    try:
        import resource

        # Linux ru_maxrss tính bằng KB; Darwin tính bằng bytes.
        scale = 1024.0 if sys.platform.startswith("linux") else (1024.0 * 1024.0)
        snap["rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale, 1)
    except (ImportError, OSError, ValueError):
        pass
    base = Path(cgroup_base) if cgroup_base is not None else None
    pairs = (
        [("memory.current", "memory.max")]
        if base is not None
        else [
            ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.max"),
            (
                "/sys/fs/cgroup/memory/memory.usage_in_bytes",
                "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            ),
        ]
    )
    for current_name, max_name in pairs:
        try:
            if base is not None:
                current = (base / current_name).read_text(encoding="utf-8").strip()
                maximum = (base / max_name).read_text(encoding="utf-8").strip()
            else:
                current = Path(current_name).read_text(encoding="utf-8").strip()
                maximum = Path(max_name).read_text(encoding="utf-8").strip()
            snap["cgroup_current_mb"] = round(int(current) / 1048576.0, 1)
            if maximum != "max":
                snap["cgroup_max_mb"] = round(int(maximum) / 1048576.0, 1)
            break
        except (OSError, ValueError):
            continue
    stat_names = (
        ["memory.stat"]
        if base is not None
        else ["memory.stat", "memory/memory.stat"]
    )
    stat_text: str | None = None
    for name in stat_names:
        try:
            stat_text = (
                (base / name).read_text(encoding="utf-8")
                if base is not None
                else Path(f"/sys/fs/cgroup/{name}").read_text(encoding="utf-8")
            )
            break
        except OSError:
            continue
    if stat_text is not None:
        # v2: anon/file (bytes); v1 fallback: total_rss/total_cache (bytes).
        fields: dict[str, int] = {}
        for line in stat_text.splitlines():
            parts = line.split()
            if len(parts) == 2:
                try:
                    fields[parts[0]] = int(parts[1])
                except ValueError:
                    continue
        anon = fields.get("anon", fields.get("total_rss"))
        file_backed = fields.get("file", fields.get("total_cache"))
        if anon is not None:
            snap["cgroup_anon_mb"] = round(anon / 1048576.0, 1)
        if file_backed is not None:
            snap["cgroup_file_mb"] = round(file_backed / 1048576.0, 1)
    if disk_path is not None:
        try:
            import shutil

            _total, used, free = shutil.disk_usage(Path(disk_path))
            snap["disk_used_gb"] = round(used / 1073741824.0, 2)
            snap["disk_free_gb"] = round(free / 1073741824.0, 2)
        except OSError:
            pass
    torch_module = sys.modules.get("torch")
    if torch_module is not None:
        try:
            if bool(torch_module.cuda.is_available()):
                device = torch_module.cuda.current_device()
                snap["gpu_allocated_mb"] = round(
                    float(torch_module.cuda.memory_allocated(device)) / 1048576.0, 1
                )
                snap["gpu_reserved_mb"] = round(
                    float(torch_module.cuda.memory_reserved(device)) / 1048576.0, 1
                )
        except (RuntimeError, AttributeError, ValueError):
            pass
    return snap


def memory_extra(snap: dict[str, Any] | None = None) -> str:
    """Chuỗi compact cho log heartbeat — chỉ gồm field đọc được."""

    snap = snap if snap is not None else memory_snapshot()
    parts: list[str] = []
    if snap.get("rss_mb") is not None:
        parts.append(f"rss={snap['rss_mb']}MB")
    if snap.get("cgroup_current_mb") is not None:
        maximum = snap.get("cgroup_max_mb")
        parts.append(
            f"cgroup={snap['cgroup_current_mb']}MB"
            + (f"/{maximum}MB" if maximum is not None else "")
        )
    if snap.get("cgroup_anon_mb") is not None or snap.get("cgroup_file_mb") is not None:
        parts.append(f"anon={snap.get('cgroup_anon_mb')}MB/file={snap.get('cgroup_file_mb')}MB")
    if snap.get("disk_free_gb") is not None:
        parts.append(f"disk_free={snap.get('disk_free_gb')}GB")
    if snap.get("gpu_allocated_mb") is not None:
        parts.append(
            f"gpu_alloc={snap['gpu_allocated_mb']}MB/res={snap.get('gpu_reserved_mb')}MB"
        )
    return " ".join(parts)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"legal.{name}")


def log_progress(
    logger: logging.Logger,
    label: str,
    current: int,
    total: int,
    started: float,
    *,
    extra: str | None = None,
) -> None:
    """Log one structured heartbeat with elapsed time, throughput, and ETA.

    Callers choose the cadence (normally the first item, every ten items, and
    the final item). Centralizing the format keeps long Kaggle phases readable
    without tying this helper to a particular model or pipeline.
    """

    elapsed = max(0.0, time.perf_counter() - started)
    safe_total = max(0, int(total))
    safe_current = max(0, int(current))
    if safe_total:
        safe_current = min(safe_current, safe_total)
    rate = safe_current / elapsed if elapsed > 0.0 and safe_current > 0 else 0.0
    remaining = max(0, safe_total - safe_current)
    eta_seconds = remaining / rate if rate > 0.0 else 0.0
    percent = 100.0 * safe_current / safe_total if safe_total else 100.0
    suffix = f", {extra}" if extra else ""
    logger.info(
        "%s: %d/%d (%.1f%%, elapsed=%.1fs, rate=%.3f/s, ETA=%.1fmin%s)",
        label,
        safe_current,
        safe_total,
        percent,
        elapsed,
        rate,
        eta_seconds / 60.0,
        suffix,
    )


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
