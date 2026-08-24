"""Controller local cho Kaggle kernels — mô hình HACKAITHON.

Chạy lệnh trên Kaggle VM T4 bằng `kaggle kernels push` (kernel_type=script):
- Source đóng zip → gzip → base64 nhúng vào `kaggle/kernel/kaggle_run.py`
  (generate từ scripts/kaggle_runtime.py, replace placeholder).
- Dataset chỉ là INPUT (mount read-only), push thủ công từ local:
  `push-dataset <name>` — kernel KHÔNG push dataset (không cần secrets).
- Kết quả: kernel gom vào /kaggle/working/output/ rồi cleanup; local pull
  output sau complete → unpack về artifacts/models/submissions.

Ctrl+C: kernel vẫn chạy ngầm. State ở `kaggle/.run-state.json`; chạy lại
`run <step>` → poll tiếp (không push kernel mới), xóa state sau complete.

Chạy: `python scripts/kaggle_cli.py <cmd>` (Windows) hoặc `./scripts/kaggle.sh <cmd>`
cmd: run <step> | resume | push-dataset <name> | pull-output | status | clear-state
"""

from __future__ import annotations

import base64
import gzip
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from legal.utils.logging import get_logger, setup_logging

logger = get_logger("kaggle")

KAGGLE_DIR = ROOT / "kaggle"
KERNEL_DIR = KAGGLE_DIR / "kernel"
OUTPUT_DIR = KAGGLE_DIR / "output"
STATE_FILE = KAGGLE_DIR / ".run-state.json"
ENV_FILE = ROOT / ".env"
RUNTIME = Path(__file__).resolve().parent / "kaggle_runtime.py"

KERNEL_SLUG_NAME = "legalir-runner"
GPU = os.getenv("KAGGLE_GPU", "NvidiaTeslaT4")
POLL_INTERVAL = 60

# module, args, timeout_h, use_gpu, mounts, push_dataset_name — args chạy nguyên vẹn như local.
# verify dùng reranker.type=none vì smoke chỉ kiểm tra luồng cơ bản.
STEPS: dict[str, tuple[str, str, int, bool, list[str], str | None]] = {
    "verify": (
        "ir",
        "evaluate --config configs/ir_smoke.yaml --override reranker.type=none",
        1,
        False,
        ["data"],
        None,
    ),
    "verify-gpu": (
        "ir",
        (
            "index-dense --config configs/ir_smoke.yaml "
            "--override reranker.type=none --override retrieval.dense.enabled=true"
        ),
        1,
        True,
        ["data"],
        None,
    ),
    "evaluate-sparse": (
        "ir",
        "evaluate --config configs/ir_baseline.yaml --override reranker.type=none",
        3,
        False,
        ["data"],
        None,
    ),
    "evaluate-sparse-candidates": (
        "ir",
        (
            "evaluate-candidates --config configs/ir_baseline.yaml "
            "--override reranker.type=none "
            "--cutoffs 5,10,20,30,40,50,60,80,100,150,250"
        ),
        3,
        False,
        ["data"],
        None,
    ),
    "evaluate-qwen-reranker": (
        "ir",
        (
            "evaluate --config configs/ir_baseline.yaml "
            "--override reranker.type=qwen "
            "--override reranker.model_path=Qwen/Qwen3-Reranker-0.6B "
            "--override reranker.candidate_k=80 "
            "--override reranker.batch_size=2 "
            "--override reranker.max_length=2048 "
            "--override reranker.passage_max_chars=4500 "
            "--override reranker.max_content_chars=1000000"
        ),
        8,
        True,
        ["data"],
        None,
    ),
    "cross-validate-reranker": (
        "ir",
        "cross-validate --config configs/ir_baseline.yaml --folds 5",
        6,
        False,
        ["data"],
        None,
    ),
    "mine-reranker-pairs": (
        "ir",
        "mine-negatives --config configs/ir_baseline.yaml --output artifacts/training_pairs.jsonl",
        4,
        False,
        ["data"],
        "out-pairs",
    ),
    "sweep-chunk-n": (
        "ir",
        "mine-negatives --config configs/ir_baseline.yaml --sweep --max-questions 1000",
        1,
        False,
        ["data"],
        None,
    ),
    "benchmark-reranker": (
        "ir",
        (
            "train-transformer --pairs artifacts/training_pairs.jsonl "
            "--output artifacts/benchmarks/reranker-2048-b8 "
            "--epochs 1 --max-length 2048 --batch-size 8 "
            "--gradient-accumulation 2 --max-train-samples 1024 "
            "--gradient-checkpointing --max-steps 30 --save-total-limit 1"
        ),
        1,
        True,
        ["out-pairs"],
        None,
    ),
    "benchmark-reranker-b16": (
        "ir",
        (
            "train-transformer --pairs artifacts/training_pairs.jsonl "
            "--output artifacts/benchmarks/reranker-2048-b16 "
            "--epochs 1 --max-length 2048 --batch-size 16 "
            "--gradient-accumulation 1 --max-train-samples 1024 "
            "--gradient-checkpointing --max-steps 30 --save-total-limit 1"
        ),
        1,
        True,
        ["out-pairs"],
        None,
    ),
    "index-dense": (
        "ir",
        "index-dense --config configs/ir_competitive.yaml",
        3,
        True,
        ["data"],
        "out-index",
    ),
    "train-reranker": (
        "ir",
        (
            "train-transformer --pairs artifacts/training_pairs_v3_full.jsonl "
            "--output artifacts/models/reranker-lora --max-length 2048 "
            "--gradient-checkpointing --max-steps 2530 --batch-size 16 "
            "--gradient-accumulation 1 --save-steps 400 "
            "--pos-per-question 1 --neg-hard-per-question 5 --neg-random-per-question 0"
        ),
        8,
        True,
        ["data", "out-pairs-v3"],
        "out-reranker",
    ),
    "train-reranker-micro": (
        "ir",
        (
            "train-transformer --pairs artifacts/training_pairs_v3.jsonl "
            "--output artifacts/models/reranker-lora-micro --max-length 2048 "
            "--gradient-checkpointing --max-steps 844 --batch-size 16 "
            "--gradient-accumulation 1 --save-steps 400 "
            "--pos-per-question 1 --neg-hard-per-question 5 --neg-random-per-question 0"
        ),
        8,
        True,
        ["data", "out-pairs-v3"],
        "out-reranker-micro",
    ),
    "train-reranker-micro-v4": (
        "ir",
        (
            "train-transformer --pairs artifacts/training_pairs_v4.jsonl "
            "--output artifacts/models/reranker-lora-micro-v4 --max-length 2048 "
            "--gradient-checkpointing --max-steps 1045 --batch-size 16 "
            "--gradient-accumulation 1 --save-steps 400 "
            "--pos-per-question 2 --neg-hard-per-question 5 --neg-random-per-question 1"
        ),
        8,
        True,
        ["data", "out-pairs-v4"],
        "out-reranker-micro-v4",
    ),
    "eval-ir-reranker-dev": (
        "ir",
        (
            "evaluate --config configs/ir_baseline.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=4 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25 "
            "--questions data/legalir/dev_500.json"
        ),
        3,
        True,
        ["data", "out-reranker-micro"],
        None,
    ),
    "eval-ir-reranker-dev-maxp": (
        "ir",
        (
            "evaluate --config configs/ir_baseline.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=4 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25 "
            "--override reranker.chunk_k=3 "
            "--questions data/legalir/dev_500.json"
        ),
        3,
        True,
        ["data", "out-reranker-micro"],
        None,
    ),
    "eval-ir-reranker-dev-maxp-v4": (
        "ir",
        (
            "evaluate --config configs/ir_baseline.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro-v4 "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=8 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25 "
            "--override reranker.chunk_k=3 "
            "--questions data/legalir/dev_500.json"
        ),
        3,
        True,
        ["data", "out-reranker-micro-v4"],
        None,
    ),
    "audit-ir-dev": (
        "ir",
        (
            "audit --config configs/ir_baseline.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=4 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25 "
            "--questions data/legalir/dev_500.json "
            "--output artifacts/audit "
            "--sample-non-gold 30 --sample-gold-chunks 50"
        ),
        3,
        True,
        ["data", "out-reranker-micro"],
        None,
    ),
    "predict-ir-sparse": (
        "ir",
        "predict --config configs/ir_baseline.yaml --override reranker.type=none",
        3,
        False,
        ["data"],
        None,
    ),
    "predict-ir-qwen": (
        "ir",
        (
            "predict --config configs/ir_baseline.yaml --override reranker.type=qwen "
            "--override reranker.model_path=Qwen/Qwen3-Reranker-0.6B "
            "--override reranker.candidate_k=80 "
            "--override reranker.batch_size=8 "
            "--override reranker.max_length=2048 "
            "--override reranker.passage_max_chars=4500 "
            "--override reranker.max_content_chars=1000000"
        ),
        8,
        True,
        ["data"],
        None,
    ),
    "predict-ir-bge": (
        "ir",
        (
            "predict --config configs/ir_baseline.yaml --override reranker.type=transformer "
            "--override reranker.model_path=BAAI/bge-reranker-v2-m3 "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=4 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25"
        ),
        8,
        True,
        ["data"],
        None,
    ),
    "predict-ir": (
        "ir",
        "predict --config configs/ir_competitive.yaml --override reranker.type=none",
        8,
        True,
        ["data", "out-index"],
        None,
    ),
    "predict-ir-rerank": (
        "ir",
        (
            "predict --config configs/ir_baseline.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=4 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25"
        ),
        8,
        True,
        ["data", "out-reranker"],
        None,
    ),
    "predict-ir-rerank-micro": (
        "ir",
        (
            "predict --config configs/ir_baseline.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=4 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25"
        ),
        8,
        True,
        ["data", "out-reranker-micro"],
        None,
    ),
    "predict-ir-rerank-micro-maxp": (
        "ir",
        (
            "predict --config configs/ir_baseline.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=8 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25 "
            "--override reranker.chunk_k=3"
        ),
        8,
        True,
        ["data", "out-reranker-micro"],
        None,
    ),
    "predict-qa": (
        "qa",
        (
            "predict --config configs/qa_competitive.yaml "
            "--override generation.model_path=artifacts/models/qa-lora"
        ),
        8,
        True,
        ["data"],
        None,
    ),
}

# name → (slug, [thư mục nguồn local]) — nguồn được copy vào staging khi push.
DATASETS: dict[str, tuple[str, list[Path]]] = {
    "data": ("legalir-data", [ROOT / "data" / "legalir", ROOT / "data" / "legalqa"]),
    "out-index": ("legalir-out-index", [ROOT / "data" / "out" / "index"]),
    "out-pairs": ("legalir-out-pairs", [ROOT / "data" / "out" / "pairs"]),
    "out-pairs-v3": (
        "legalir-out-pairs-v3",
        [
            ROOT / "data" / "out" / "pairs-v3" / "training_pairs_v3.jsonl",
            ROOT / "data" / "out" / "pairs-v3" / "training_pairs_v3_full.jsonl",
        ],
    ),
    "out-reranker": ("legalir-out-reranker", [ROOT / "data" / "out" / "reranker"]),
    "out-reranker-micro": (
        "legalir-out-reranker-micro",
        [ROOT / "data" / "out" / "reranker-micro"],
    ),
    "out-pairs-v4": (
        "legalir-out-pairs-v4",
        [ROOT / "data" / "out" / "pairs-v4" / "training_pairs_v4.jsonl"],
    ),
    "out-reranker-micro-v4": (
        "legalir-out-reranker-micro-v4",
        [ROOT / "data" / "out" / "reranker-micro-v4"],
    ),
}


def die(message: str) -> None:
    logger.error(message)
    sys.exit(1)


def load_env() -> dict[str, str]:
    env: dict[str, str] = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def username() -> str:
    env = load_env()
    user = env.get("KAGGLE_USERNAME") or os.environ.get("KAGGLE_USERNAME", "")
    if not user:
        die("Thiếu KAGGLE_USERNAME trong .env — tạo token ở kaggle.com/settings")
    return user


def kaggle_env() -> dict[str, str]:
    """Env cho mọi subprocess kaggle — PYTHONIOENCODING chặn UnicodeEncodeError
    (child process in ra pipe với encoding mặc định cp1252 trên Windows)."""
    env = os.environ.copy()
    env.update(load_env())
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def kaggle(
    *args: str, check: bool = True, capture: bool = True
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["kaggle", *args],
        env=kaggle_env(),
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=capture,
        check=False,
    )
    if check and result.returncode != 0:
        detail = ((result.stderr or "") + (result.stdout or "")).strip()
        if "not found" in detail.lower() or "Key" in detail:
            detail += (
                " — kiểm tra KAGGLE_USERNAME/KAGGLE_API_TOKEN trong .env "
                "(tạo token ở kaggle.com/settings → API → Create New Token)"
            )
        die(f"`kaggle {args[0]}` thất bại: {detail or f'exit {result.returncode}'}")
    return result


# ---------------------------------------------------------------------------
# Pack + generate
# ---------------------------------------------------------------------------


def pack_source() -> str:
    """Zip source (src/configs/scripts/data-sample + pyproject + README) → gzip → base64.

    KHÔNG nhúng .env (kernel không push dataset nên không cần secrets).
    """
    keep_tops = {"src", "configs", "scripts", "data", "pyproject.toml", "README.md"}
    exclude_dirs = {
        ".venv",
        ".uv-cache",
        ".cache",
        ".pytest_cache",
        ".ruff_cache",
        "__pycache__",
        "kaggle",
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in sorted(ROOT.rglob("*")):
            if not path.is_file():
                continue
            parts = path.relative_to(ROOT).parts
            if any(part in exclude_dirs for part in path.parts):
                continue
            if parts[0] == "data":
                if len(parts) < 2 or parts[1] != "sample":
                    continue
            elif parts[0] not in keep_tops:
                continue
            archive.write(path, path.relative_to(ROOT).as_posix())
    return base64.b64encode(gzip.compress(buffer.getvalue(), compresslevel=9)).decode("ascii")


def env_vars_block() -> str:
    """Toàn bộ env từ .env cho kernel (gồm KAGGLE_* để kernel push dataset)."""
    return json.dumps(
        [(key, value) for key, value in load_env().items() if value]
    )


def render_script(module: str, args: str, mounts: list[str], push_dataset: str | None) -> str:
    source = RUNTIME.read_text(encoding="utf-8")
    replacements = {
        "__B64_ZIP__": json.dumps(pack_source()),
        "__MODULE__": json.dumps(module),
        "__ARGS__": json.dumps(args.split()),
        "__MOUNTS__": json.dumps(mounts),
        "__ENV_VARS__": env_vars_block(),
        "__PUSH_DATASET__": json.dumps(push_dataset) if push_dataset else "None",
    }
    for placeholder, value in replacements.items():
        if placeholder not in source:
            die(f"Thiếu placeholder {placeholder} trong {RUNTIME.name}")
        source = source.replace(placeholder, value)
    return source


def write_metadata(use_gpu: bool, mounts: list[str]) -> None:
    dataset_sources = [f"{username()}/{DATASETS[name][0]}" for name in mounts]
    metadata = {
        "id": f"{username()}/{KERNEL_SLUG_NAME}",
        "title": "LegalIR Runner",
        "code_file": "kaggle_run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": use_gpu,
        "enable_internet": True,
        "machine_shape": GPU if use_gpu else "",
        "dataset_sources": dataset_sources,
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (KERNEL_DIR / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def push_kernel(module: str, args: str, use_gpu: bool, mounts: list[str], push_dataset: str | None) -> None:
    KERNEL_DIR.mkdir(parents=True, exist_ok=True)
    (KERNEL_DIR / "kaggle_run.py").write_text(
        render_script(module, args, mounts, push_dataset), encoding="utf-8"
    )
    write_metadata(use_gpu, mounts)
    logger.info(
        "→ Push kernel '%s/%s' (mounts: %s, gpu=%s)...",
        username(),
        KERNEL_SLUG_NAME,
        mounts,
        use_gpu,
    )
    kaggle("kernels", "push", "-p", str(KERNEL_DIR), capture=False)


# ---------------------------------------------------------------------------
# Dataset (input thuần — push thủ công từ local)
# ---------------------------------------------------------------------------


def dataset_status(slug: str) -> tuple[str | None, int | None]:
    """(status, current_version_number) — None khi dataset chưa tồn tại."""
    result = kaggle("datasets", "status", f"{username()}/{slug}", "--format", "json", check=False)
    if result.returncode != 0:
        return None, None
    try:
        data = json.loads(result.stdout)
        return data.get("status"), data.get("current_version_number")
    except (json.JSONDecodeError, AttributeError):
        return None, None


def wait_dataset_ready(slug: str, old_version: int | None, timeout_min: int = 15) -> None:
    """Poll tới khi version tăng và status ready (dataset mới push mới mount được)."""
    deadline = time.time() + timeout_min * 60
    while time.time() < deadline:
        status, version = dataset_status(slug)
        if version is not None and (old_version is None or version > old_version):
            if status == "ready":
                logger.info("Dataset %s sẵn sàng (v%d)", slug, version)
                return
            if status == "error":
                die(f"Kaggle xử lý dataset {slug} thất bại")
        time.sleep(15)
    die(f"Dataset {slug} chưa sẵn sàng sau {timeout_min} phút")


def cmd_push_dataset(name: str) -> None:
    if name not in DATASETS:
        die(f"Dataset không hợp lệ: {name} (có: {', '.join(DATASETS)})")
    slug, sources = DATASETS[name]
    staging = KAGGLE_DIR / "dataset-stage" / slug
    staging.mkdir(parents=True, exist_ok=True)
    for source in sources:
        if source.is_file():
            target = staging / source.name
            if target.exists():
                target.unlink()
            shutil.copy2(source, target)
            continue
        if not source.is_dir():
            logger.warning("Bỏ qua %s (chưa tồn tại)", source)
            continue
        target = staging / source.name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source, target)
    (staging / ".keep").write_text("keep", encoding="utf-8")
    (staging / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{username()}/{slug}",
                "title": f"LegalIR {name}",
                "licenses": [{"name": "unknown"}],
            }
        ),
        encoding="utf-8",
    )
    _, old_version = dataset_status(slug)
    if old_version is None:
        logger.info("Dataset %s chưa tồn tại — tạo mới", slug)
        result = kaggle("datasets", "create", "-p", str(staging), "--dir-mode", "zip", check=False)
        if result.returncode != 0:
            die("Tạo dataset thất bại:\n" + (result.stderr or result.stdout or ""))
    else:
        logger.info("Dataset %s (v%d) — push version mới", slug, old_version)
        kaggle("datasets", "version", "-p", str(staging), "-m", "update", "--dir-mode", "zip")
    wait_dataset_ready(slug, old_version)


# ---------------------------------------------------------------------------
# Kernel status / output
# ---------------------------------------------------------------------------


def kernel_url() -> str:
    return f"https://www.kaggle.com/code/{username()}/{KERNEL_SLUG_NAME}"


def kernel_status() -> str:
    result = kaggle("kernels", "status", f"{username()}/{KERNEL_SLUG_NAME}", check=False)
    text = (result.stdout or "") + (result.stderr or "")
    if result.returncode != 0:
        die(f"Không đọc được status kernel:\n{text}\nXem web: {kernel_url()}")
    match = re.search(r"Status:\s*(\w+)", text) or re.search(
        r'has status "(?:KernelWorkerStatus\.)?(\w+)"', text
    )
    if not match:
        die(f"Không đọc được status kernel:\n{text}")
    return match.group(1).lower()


def poll_kernel() -> str:
    """Poll tới khi complete/error. In 1 dòng mỗi khi status đổi (không spam)."""
    logger.info("→ Kernel: %s", kernel_url())
    last = ""
    while True:
        status = kernel_status()
        if status != last:
            logger.info("→ %s", status)
            last = status
        if status in ("complete", "error"):
            return status
        time.sleep(POLL_INTERVAL)


def pull_output(out_dir: Path) -> None:
    """Tải output về out_dir (đã được cleanup kernel-side → chỉ còn output/ + logs)."""
    started = time.time()
    logger.info("→ Đang tải output về")
    for attempt in range(5):
        result = kaggle(
            "kernels", "output", f"{username()}/{KERNEL_SLUG_NAME}", "-p", str(out_dir), check=False
        )
        if result.returncode == 0:
            logger.info("→ Output sẵn sau %.0fs", time.time() - started)
            return
        if attempt < 4:
            time.sleep(15)
    die("Pull output thất bại sau 5 lần — mở web xem kernel: " + kernel_url())


def unpack_output(out_dir: Path) -> int:
    """Copy kết quả về local + in log tail."""
    results = out_dir / "output"
    if not results.is_dir():
        logger.warning("Không thấy output/ trong pull (%s)", out_dir)
        return 0
    count = 0
    for name in ("artifacts", "models", "submissions"):
        source = results / name
        if not source.is_dir():
            continue
        target = ROOT / name
        target.mkdir(parents=True, exist_ok=True)
        for path in source.rglob("*"):
            if path.is_file():
                relative = path.relative_to(source)
                destination = target / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
                count += 1
    log_path = results / "artifacts" / "logs" / "runtime.log"
    if log_path.exists():
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
        print("→ Log cuối (artifacts/logs/runtime.log):")
        for line in tail:
            print(f"  {line}")
    return count


# ---------------------------------------------------------------------------
# State (Ctrl+C resilience)
# ---------------------------------------------------------------------------


def load_state() -> dict | None:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            STATE_FILE.unlink(missing_ok=True)
    return None


def save_state(step: str) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(
        json.dumps(
            {
                "step": step,
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "kernel": f"{username()}/{KERNEL_SLUG_NAME}",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def clear_state() -> None:
    STATE_FILE.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def print_log_tail(results: Path) -> None:
    """In 20 dòng cuối runtime.log từ output pull (kernel error)."""
    log_path = results / "artifacts" / "logs" / "runtime.log"
    if not log_path.exists():
        return
    tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
    print("→ Log cuối (artifacts/logs/runtime.log):")
    for line in tail:
        print(f"  {line}")


def finish_run(step: str, status: str) -> None:
    """Pull kết quả (complete) hoặc log (error), rồi xóa state."""
    out_dir = OUTPUT_DIR / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    pull_output(out_dir)
    results = out_dir / "output"
    if status == "complete":
        count = unpack_output(out_dir)
        clear_state()
        logger.info("→ Step '%s' xong — %s files đã đồng bộ về local", step, count)
    else:
        print_log_tail(results)
        clear_state()
        logger.info("→ Kernel error — xem log ở trên hoặc mở web: %s", kernel_url())
        sys.exit(1)


def cmd_run(step: str) -> None:
    if step not in STEPS:
        die(f"Step không hợp lệ: {step} (có: {', '.join(STEPS)})")
    module, args, _, use_gpu, mounts, push_dataset = STEPS[step]
    state = load_state()
    if state:
        logger.info(
            "→ Kernel đang chạy '%s' từ %s (không push kernel mới) — tiếp tục theo dõi...",
            state["step"],
            state["started_at"],
        )
        try:
            status = poll_kernel()
        except KeyboardInterrupt:
            logger.warning("Đã ngắt local. Kernel vẫn chạy — chạy lại `run <step>` để tiếp tục")
            sys.exit(130)
        finish_run(state["step"], status)
        return
    for name in mounts:
        slug = DATASETS[name][0]
        if dataset_status(slug)[0] is None:
            die(
                f"Dataset {slug} chưa tồn tại — chạy: python scripts/kaggle_cli.py push-dataset {name}"
            )
    push_kernel(module, args, use_gpu, mounts, push_dataset)
    save_state(step)
    logger.info("→ VM: python -m legal.cli --task %s %s", module, args)
    try:
        status = poll_kernel()
    except KeyboardInterrupt:
        logger.warning("Đã ngắt local. Kernel vẫn chạy — chạy lại `run <step>` để tiếp tục")
        sys.exit(130)
    finish_run(step, status)


def cmd_status() -> None:
    state = load_state()
    if state:
        logger.info("→ Job đang theo dõi: %s (từ %s)", state["step"], state["started_at"])
    else:
        logger.info("→ Không có job đang theo dõi")
    kaggle("kernels", "status", f"{username()}/{KERNEL_SLUG_NAME}", capture=False)


def cmd_pull_output() -> None:
    out_dir = OUTPUT_DIR / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    pull_output(out_dir)
    count = unpack_output(out_dir)
    logger.info("→ Pull xong — %s files về local (raw tại %s)", count, out_dir)


def cmd_clear_state() -> None:
    state = load_state()
    step = state.get("step", "?") if state else "?"
    clear_state()
    logger.info("Đã xóa state job '%s' — lần chạy `run <step>` tới sẽ push kernel mới", step)


def main(argv: list[str]) -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")
    setup_logging()
    commands = {
        "run": cmd_run,
        "push-dataset": cmd_push_dataset,
        "pull-output": cmd_pull_output,
        "status": cmd_status,
        "clear-state": cmd_clear_state,
    }
    if not argv or argv[0] not in commands:
        die(f"Lệnh không hợp lệ. Có: {', '.join(commands)}")
    commands[argv[0]](*argv[1:])


if __name__ == "__main__":
    main(sys.argv[1:])
