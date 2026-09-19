import json
import logging
import subprocess
import sys
import types
from pathlib import Path

import pytest

RUNTIME = Path(__file__).resolve().parents[1] / "scripts" / "kaggle_runtime.py"


def _load_runtime() -> types.ModuleType:
    src = RUNTIME.read_text(encoding="utf-8")
    for placeholder in ("__B64_ZIP__", "__ARGS__"):
        src = src.replace(placeholder, "[]")
    for placeholder in ("__MOUNTS__", "__ENV_VARS__", "__PUSH_DATASETS__"):
        src = src.replace(placeholder, "[]")
    src = src.replace("__MODULE__", '"ir"')
    mod = types.ModuleType("legal_kaggle_runtime")
    mod.__dict__["__file__"] = str(RUNTIME)
    sys.modules["legal_kaggle_runtime"] = mod
    exec(compile(src, RUNTIME.name, "exec"), mod.__dict__)  # noqa: S102
    return mod


class FakeSubprocessRun:
    def __init__(self, responses, wall=None):
        self.responses = list(responses)
        self.n = 0
        self.wall = wall

    def __call__(self, cmd, *, capture_output=False, text=False,
                 encoding=None, errors=None, timeout=None, check=False):
        self.n += 1
        if self.wall is not None:
            self.wall["t"] += 15.0
        payload = self.responses.pop(0)
        return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr="")


@pytest.fixture
def rt(tmp_path, monkeypatch):
    mod = _load_runtime()
    mod.WORKING_DIR = tmp_path / "working"
    mod.OUTPUT_DIR = tmp_path / "working" / "output"
    (mod.OUTPUT_DIR / "artifacts" / "dense_cache").mkdir(parents=True)
    (mod.OUTPUT_DIR / "artifacts" / "index").mkdir(parents=True)

    # Kaggle CLI status/version — dùng hàm run() (Popen) của runtime.
    monkeypatch.setattr(mod, "run", lambda cmd, timeout=None: 0)
    monkeypatch.setattr(mod, "_resolve_username", lambda: "testowner")
    # time: gần 0 để deadline xa, mỗi poll +15s.
    wall = {"t": 1750000000.0}

    def _now():
        return wall["t"]

    fake = {"run": None}

    def fake_run_caller(*args, **kwargs):
        return fake["run"](*args, **kwargs)

    monkeypatch.setattr(mod.subprocess, "run", fake_run_caller)
    monkeypatch.setattr(mod.time, "time", _now)
    monkeypatch.setattr(mod.time, "sleep", lambda _: None)
    mod.__dict__["_fake"] = fake
    # FakeSubprocessRun advance wall.time như runtime đang sleep 15s/poll
    return mod, fake, wall


def _push(rt, responses, name="out-index", dataset_exists=True):
    mod, fake, wall = rt
    run_codes = iter([0 if dataset_exists else 1])
    mod.run = lambda _cmd, timeout=None: next(run_codes, 0)
    fake["run"] = FakeSubprocessRun(responses, wall=wall)
    published = mod.push_dataset(name)
    return fake["run"].n, published


def test_poll_chờ_version_mới_không_bắt_version_cũ(rt, caplog):
    # v1 ready (cũ) → poll KHÔNG return; v2 ready mới → return.
    n, published = _push(
        rt,
        [
            json.dumps({"status": "ready", "current_version_number": 1}),
            json.dumps({"status": "processing", "current_version_number": 2}),
            json.dumps({"status": "ready", "current_version_number": 2}),
        ],
    )
    # status được poll 3 lần: _prev + v1(cũ, chờ tiếp) + v2(ready) → n = 3
    assert n == 3, f"return sớm ở v1 ready? n={n}"
    assert published is True
    assert any("sẵn sàng (v2)" in r.message for r in caplog.records)


def test_poll_return_sớm_khi_v1_ready_với_caplt(rt, caplog):
    with caplog.at_level(logging.DEBUG, logger="legal.kaggle"):
        n, published = _push(
            rt,
            [
                json.dumps({"status": "ready", "current_version_number": 1}),
                json.dumps({"status": "ready", "current_version_number": 1}),
                json.dumps({"status": "ready", "current_version_number": 2}),
            ],
        )
        assert n == 3, f"return sớm? n={n}"
        assert published is True
        # có log "chờ tiếp" cho v1
        assert any("chờ tiếp" in r.message for r in caplog.records)


def test_poll_dataset_mới_version1_ready(rt):
    # Không có dataset cũ → push create → version_before=0 → v1 ready hợp lệ.
    mod, _, _ = rt
    (mod.OUTPUT_DIR / "artifacts" / "reranker_scores.jsonl").write_text("[]\n", encoding="utf-8")
    n, published = _push(
        rt,
        [
            json.dumps({"status": "ready", "current_version_number": 1}),
        ],
        name="out-scores",
        dataset_exists=False,
    )
    assert n == 1
    assert published is True


def test_poll_error_version_mới_abort(rt, caplog):
    with caplog.at_level(logging.WARNING, logger="legal.kaggle"):
        _, published = _push(
            rt,
            [
                json.dumps({"status": "ready", "current_version_number": 1}),
                json.dumps({"status": "error", "current_version_number": 2}),
            ],
        )
        assert published is False
        assert any("xử lý thất bại" in r.message for r in caplog.records)


def test_push_dừng_khi_không_đọc_được_version_cũ(rt, caplog):
    with caplog.at_level(logging.WARNING, logger="legal.kaggle"):
        n, published = _push(rt, ["not-json"])
        assert n == 1
        assert published is False
        assert any("Không parse được version" in r.message for r in caplog.records)


def test_chain_handoff_pushes_exact_next_step(monkeypatch):
    mod = _load_runtime()
    calls: list[list[str]] = []
    monkeypatch.setenv("LEGALIR_CHAIN_STEPS", json.dumps(["index-lexical", "index-dense"]))
    monkeypatch.setenv("LEGALIR_CHAIN_INDEX", "0")
    monkeypatch.setattr(
        mod.subprocess,
        "run",
        lambda cmd, check: calls.append(cmd)
        or subprocess.CompletedProcess(cmd, 0),
    )

    assert mod.push_next_chain_step() is True
    assert calls and calls[0][-3:] == ["run", "index-dense", "--push-only"]


def test_chain_handoff_failure_stops_chain(monkeypatch):
    mod = _load_runtime()
    monkeypatch.setenv("LEGALIR_CHAIN_STEPS", json.dumps(["index-lexical", "index-dense"]))
    monkeypatch.setenv("LEGALIR_CHAIN_INDEX", "0")

    def fail(cmd, check):
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(mod.subprocess, "run", fail)
    assert mod.push_next_chain_step() is False


def test_chain_handoff_final_step_is_noop(monkeypatch):
    mod = _load_runtime()
    monkeypatch.setenv("LEGALIR_CHAIN_STEPS", json.dumps(["index-lexical"]))
    monkeypatch.setenv("LEGALIR_CHAIN_INDEX", "0")
    monkeypatch.setattr(
        mod.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("final step không được push kernel khác"),
    )
    assert mod.push_next_chain_step() is True
