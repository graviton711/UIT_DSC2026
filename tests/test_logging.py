import logging
from pathlib import Path

from legal.cli import _logging_path
from legal.utils.io import write_atomic
from legal.utils.logging import (
    _FallbackProgress,
    get_logger,
    log_progress,
    memory_extra,
    memory_snapshot,
    setup_logging,
    stage,
)


def test_get_logger_name_prefix():
    assert get_logger("test") is logging.getLogger("legal.test")


def test_config_free_cli_logging_uses_a_relative_path():
    assert _logging_path({}, "artifacts/logs/runtime.log") == Path("artifacts/logs/runtime.log")


def test_setup_logging_idempotent(tmp_path, caplog):
    log_file = tmp_path / "logs" / "runtime.log"
    setup_logging("INFO", log_file)
    first_handlers = list(logging.getLogger("legal").handlers)
    setup_logging("DEBUG", log_file)
    second_handlers = list(logging.getLogger("legal").handlers)
    assert second_handlers == first_handlers
    assert logging.getLogger("legal").level <= logging.DEBUG
    assert log_file.parent.exists()


def test_stage_logs_start_and_done(tmp_path, caplog):
    log_file = tmp_path / "runtime.log"
    setup_logging("INFO", log_file)
    logger = get_logger("test")
    with caplog.at_level(logging.INFO, logger="legal"), stage(logger, "fit lexical"):
        pass
    messages = " ".join(record.message for record in caplog.records)
    assert "Bắt đầu fit lexical" in messages
    assert "Hoàn tất fit lexical" in messages
    assert "sau" in messages


def test_stage_logs_failure(tmp_path, caplog):
    setup_logging("INFO", tmp_path / "runtime.log")
    logger = get_logger("test")
    with caplog.at_level(logging.INFO, logger="legal"):
        try:
            with stage(logger, "encode embeddings"):
                raise RuntimeError("boom")
        except RuntimeError:
            pass
    messages = " ".join(record.message for record in caplog.records)
    assert "Thất bại encode embeddings" in messages


def test_fallback_progress_logs_every_n(caplog):
    setup_logging("INFO")
    logger = get_logger("test")
    with caplog.at_level(logging.INFO, logger="legal"):
        consumed = list(_FallbackProgress(range(500), "predict", total=500, every=200, logger=logger))
    assert consumed == list(range(500))
    messages = [record.message for record in caplog.records]
    assert "predict: 200/500" in messages
    assert "predict: 400/500" in messages
    assert "predict: 500/500" not in messages


def test_log_progress_includes_eta_rate_and_extra(caplog, monkeypatch):
    logger = get_logger("test")
    monkeypatch.setattr("legal.utils.logging.time.perf_counter", lambda: 160.0)
    with caplog.at_level(logging.INFO, logger="legal"):
        log_progress(
            logger,
            "D0 MaxP",
            20,
            100,
            100.0,
            extra="passages=4000/20000",
        )
    message = caplog.records[-1].message
    assert "D0 MaxP: 20/100 (20.0%" in message
    assert "rate=0.333/s" in message
    assert "ETA=4.0min" in message
    assert "passages=4000/20000" in message


def test_write_atomic_replaces_target(tmp_path):
    target = tmp_path / "lexical.joblib"
    write_atomic(target, lambda path: path.write_bytes(b"payload"))
    assert target.read_bytes() == b"payload"
    assert not list(tmp_path.glob("*.tmp"))


def test_memory_snapshot_returns_expected_keys():
    snap = memory_snapshot()
    assert set(snap) == {
        "rss_mb",
        "cgroup_current_mb",
        "cgroup_max_mb",
        "cgroup_anon_mb",
        "cgroup_file_mb",
        "disk_used_gb",
        "disk_free_gb",
        "gpu_allocated_mb",
        "gpu_reserved_mb",
    }
    for value in snap.values():
        assert value is None or isinstance(value, (int, float))
    # Không bao giờ raise khi format, kể cả môi trường thiếu mọi nguồn.
    assert isinstance(memory_extra(snap), str)
    assert isinstance(memory_extra(), str)
