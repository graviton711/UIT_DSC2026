"""Kaggle kernel runner — chạy TRÊN VM Kaggle (kernel_type=script).

Template: scripts/kaggle_cli.py replace placeholder __B64_ZIP__, __ARGS__,
__MOUNTS__, __ENV_VARS__, __PUSH_DATASET__ rồi `kaggle kernels push`.

Sau job: gom kết quả vào /kaggle/working/output/, push dataset nếu step yêu cầu
(out-index/out-reranker), cleanup phần còn lại, local pull output sau complete.

Layout /kaggle:
- /kaggle/input/<slug>/             read-only: data + sản phẩm task trước (zip/folder)
- /kaggle/working/legalir/          writable: source + job
- /kaggle/working/output/           kết quả gom lại (local pull)
"""

from __future__ import annotations

import base64
import gzip
import io
import logging
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

# ==== GENERATED CONFIG — kaggle_cli.py replace các placeholder (json.dumps) ====
B64_ZIP = __B64_ZIP__  # noqa: F821
MODULE = __MODULE__  # noqa: F821  — "ir" hoặc "qa"
ARGS = __ARGS__  # noqa: F821  — list[str]
MOUNTS = __MOUNTS__  # noqa: F821  — list str: "data", "out-index", "out-reranker"
ENV_VARS = __ENV_VARS__  # noqa: F821  — list[(key, value)] từ .env (gồm KAGGLE_*)
PUSH_DATASET = __PUSH_DATASET__  # noqa: F821  — None hoặc "out-index"/"out-reranker"
for _env_key, _env_value in ENV_VARS:
    os.environ.setdefault(_env_key, _env_value)

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
# ====

WORKING_DIR = Path("/kaggle/working")
PROJECT_DIR = WORKING_DIR / "legalir"
OUTPUT_DIR = WORKING_DIR / "output"

LOG_FORMAT = "%(asctime)s %(levelname)-7s [%(name)s] %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, stream=sys.stderr, force=True)
LOGGER = logging.getLogger("legal.kaggle")


def run(command: list[str], timeout: int | None = None) -> int:
    """Chạy subprocess, stream stdout từng dòng (Kaggle log lại được)."""
    LOGGER.info("+ %s", subprocess.list2cmdline(command))
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
    if timeout is not None:
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            return 124
    return process.wait()


def extract_bundle() -> None:
    """Giải mã B64_ZIP (base64 của gzip của zip) → PROJECT_DIR."""
    LOGGER.info("Giải nén source → %s", PROJECT_DIR)
    raw = base64.b64decode(B64_ZIP)
    with zipfile.ZipFile(io.BytesIO(gzip.decompress(raw))) as archive:
        archive.extractall(PROJECT_DIR)


def find_input(slug: str) -> Path | None:
    """Tìm thư mục mount của dataset trong /kaggle/input.

    Kaggle mount theo nhiều pattern tùy loại dataset:
      /kaggle/input/<slug>/                  (dataset zip, không owner)
      /kaggle/input/datasets/<owner>/<slug>/ (dataset folder, có owner)
      /kaggle/input/<owner>/<slug>/          (cũ)
    """
    root = Path("/kaggle/input")
    if not root.is_dir():
        return None
    # Ưu tiên slug trực tiếp (phổ biến nhất hiện nay)
    if (root / slug).is_dir():
        return root / slug
    # owner/slug truyền thống
    for owner in root.iterdir():
        if owner.name in ("datasets", slug):
            continue
        if (owner / slug).is_dir():
            return owner / slug
    # datasets/owner/slug
    datasets_dir = root / "datasets"
    if datasets_dir.is_dir():
        for owner in datasets_dir.iterdir():
            if (owner / slug).is_dir():
                return owner / slug
    return None


def log_input_tree() -> None:
    """In cây /kaggle/input (2 level) để chẩn đoán mount khi không tìm thấy."""
    root = Path("/kaggle/input")
    if not root.is_dir():
        LOGGER.warning("Không có /kaggle/input")
        return
    for item in sorted(root.iterdir()):
        if item.is_dir():
            LOGGER.info("  /kaggle/input/%s", item.name)
            for sub in sorted(item.iterdir())[:10]:
                LOGGER.info("    /kaggle/input/%s/%s", item.name, sub.name)


def extract_dataset_dir(source: Path, target: Path) -> None:
    """Giải nén dataset dạng folder/zip vào target (writable)."""
    target.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, target, dirs_exist_ok=True)
    else:
        if source.suffix == ".zip":
            with zipfile.ZipFile(source) as archive:
                archive.extractall(target)
        else:
            run(["tar", "-xf", str(source), "-C", str(target)])


def setup_layout() -> None:
    """Mount data thật + sản phẩm task trước (theo MOUNTS) vào PROJECT_DIR."""
    os.chdir(PROJECT_DIR)
    data_root = PROJECT_DIR / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    if "data" in MOUNTS:
        data_input = find_input("legalir-data")
        if data_input is None:
            LOGGER.warning("Không mount được legalir-data — chỉ có data/sample")
            log_input_tree()
        else:
            for name in ("legalir", "legalqa"):
                source = data_input / name
                if not source.exists():
                    for suffix in (".zip", ".tar", ".tar.gz", ".tgz"):
                        candidate = data_input / f"{name}{suffix}"
                        if candidate.exists():
                            source = candidate
                            break
                if source.exists():
                    if source.is_dir():
                        os.symlink(source, data_root / name)
                        LOGGER.info("Symlink data/%s -> %s", name, source)
                    else:
                        target = data_root / name
                        target.mkdir(parents=True, exist_ok=True)
                        if source.suffix == ".zip":
                            with zipfile.ZipFile(source) as archive:
                                archive.extractall(target)
                        else:
                            run(["tar", "-xf", str(source), "-C", str(target)])
                        LOGGER.info("Giải nén data/%s từ %s", name, source.name)
                else:
                    LOGGER.warning("legalir-data không có %s", name)
    if "out-index" in MOUNTS:
        source = find_input("legalir-out-index")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-index → artifacts/ (dense_cache + index)")
        else:
            LOGGER.warning("Không mount được legalir-out-index — bắt đầu không có vector db")
    if "out-lexical" in MOUNTS:
        source = find_input("legalir-out-lexical")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts" / "dense_cache")
            LOGGER.info("Copy out-lexical → artifacts/dense_cache/ (lexical cache — bỏ fit TF-IDF)")
        else:
            LOGGER.warning("Không mount được legalir-out-lexical — lexical sẽ fit từ đầu (~10-12 phút/shard)")
    if "out-pairs" in MOUNTS:
        source = find_input("legalir-out-pairs")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-pairs → artifacts/training_pairs.jsonl")
        else:
            LOGGER.warning("Không mount được legalir-out-pairs — thiếu training pairs")
    if "out-pairs-v3" in MOUNTS:
        source = find_input("legalir-out-pairs-v3")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-pairs-v3 → artifacts/training_pairs_v3.jsonl")
        else:
            LOGGER.warning("Không mount được legalir-out-pairs-v3 — thiếu training pairs v3")
    if "out-pairs-v4" in MOUNTS:
        source = find_input("legalir-out-pairs-v4")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-pairs-v4 → artifacts/training_pairs_v4.jsonl")
        else:
            LOGGER.warning("Không mount được legalir-out-pairs-v4 — thiếu training pairs v4")
    if "out-pairs-v5" in MOUNTS:
        source = find_input("legalir-out-pairs-v5")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-pairs-v5 → artifacts/training_pairs_v5.jsonl")
        else:
            LOGGER.warning("Không mount được legalir-out-pairs-v5 — thiếu training pairs v5")
    if "out-rankings" in MOUNTS:
        source = find_input("legalir-out-rankings")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-rankings → artifacts/ (rankings_dev_full.json + ltr_rerank.txt)")
        else:
            LOGGER.warning("Không mount được legalir-out-rankings — thiếu rankings dump")
    if "out-reranker" in MOUNTS:
        source = find_input("legalir-out-reranker")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-reranker → artifacts/models/")
        else:
            LOGGER.warning("Không mount được legalir-out-reranker — bắt đầu không có model")
    if "out-reranker-micro" in MOUNTS:
        source = find_input("legalir-out-reranker-micro")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-reranker-micro → artifacts/models/")
        else:
            LOGGER.warning("Không mount được legalir-out-reranker-micro — bắt đầu không có model micro")
    if "out-reranker-micro-v4" in MOUNTS:
        source = find_input("legalir-out-reranker-micro-v4")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-reranker-micro-v4 → artifacts/models/")
        else:
            LOGGER.warning(
                "Không mount được legalir-out-reranker-micro-v4 — bắt đầu không có model micro v4"
            )
    if "out-reranker-micro-v5" in MOUNTS:
        source = find_input("legalir-out-reranker-micro-v5")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-reranker-micro-v5 → artifacts/models/")
        else:
            LOGGER.warning(
                "Không mount được legalir-out-reranker-micro-v5 — bắt đầu không có model micro v5"
            )


def install_deps() -> None:
    """Cài deps, giữ nguyên torch có sẵn trong image Kaggle."""
    # Kaggle image currently includes torchao 0.10. PEFT discovers any installed
    # torchao and rejects versions <= 0.16 before reaching its regular Linear
    # LoRA dispatcher. torchao is optional and this training path does not use
    # torchao quantized layers, so remove the stale image package only.
    if run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"]) != 0:
        raise RuntimeError("pip uninstall torchao thất bại")
    packages = [
        "peft",
        "accelerate",
        "transformers",
        "datasets",
        "faiss-cpu",
        "sentence-transformers",
        "lightgbm",
        "kaggle>=2.2",
    ]
    if run([sys.executable, "-m", "pip", "install", "-q", "-e", ".[core]", *packages]) != 0:
        raise RuntimeError("pip install thất bại")


def run_job() -> int:
    # Train steps chạy qua `accelerate launch` để dùng cả 2× T4 của kernel
    # (plain `python -m` chỉ thấy cuda:0). Accelerate tự detect số GPU và chỉ
    # launch 1 process nếu máy có 1 GPU. Các steps khác (evaluate/predict/
    # audit) vẫn single-process — chạy DDP sẽ nhân đôi công việc vô ích.
    is_migrate = bool(ARGS) and ARGS[0] == "migrate-datasets"
    is_diag = bool(ARGS) and ARGS[0] == "diagnose-download"
    is_ltr = bool(ARGS) and ARGS[0] == "train-ltr"
    is_eval_candidates = bool(ARGS) and ARGS[0] == "eval-candidates-dev"
    is_pyvi = bool(ARGS) and ARGS[0] == "pyvi-tokenize"
    is_training = bool(ARGS) and ARGS[0] == "train-transformer"
    if is_migrate:
        # Migration datasets giữa accounts — script độc lập đọc env
        # (KAGGLE_* = acc đích, MIGRATE_SOURCE_* = acc nguồn từ .env).
        command = [sys.executable, str(PROJECT_DIR / "scripts" / "kaggle_migrate.py")]
    elif is_diag:
        # Micro-kernel chẩn đoán download/unzip trên kernel (CPU, không mount).
        command = [sys.executable, str(PROJECT_DIR / "scripts" / "kaggle_diagnose_download.py")]
    elif is_ltr:
        # LTR combiner — train LightGBM OOF trên rankings dump (CPU).
        command = [sys.executable, str(PROJECT_DIR / "scripts" / "train_ltr.py")]
    elif is_eval_candidates:
        # Đo candidate recall dev 500 (sparse + hybrid cùng process) — script
        # độc lập; args sau tên step truyền thẳng cho script.
        command = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "eval_candidates_dev.py"),
            *ARGS[1:],
        ]
    elif is_pyvi:
        # Pyvi tokenize toàn corpus + eval paired dev 500 — script độc lập;
        # args sau tên step truyền thẳng cho script.
        command = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "pyvi_segment_corpus.py"),
            *ARGS[1:],
        ]
    elif is_training:
        launcher = shutil.which("accelerate") or str(Path(sys.executable).parent / "accelerate")
        command = [launcher, "launch", "-m", "legal.cli", "--task", MODULE, *ARGS]
        # Giảm fragmentation VRAM — train batch động trên T4 14.56 GiB sát trần
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    else:
        command = [sys.executable, "-m", "legal.cli", "--task", MODULE, *ARGS]
    LOGGER.info("+ %s", subprocess.list2cmdline(command))
    started = time.perf_counter()
    exit_code = run(command, timeout=11 * 3600)
    LOGGER.info("Job thoát mã %d sau %.1fs", exit_code, time.perf_counter() - started)
    return exit_code


# Sub-path trong artifacts/ mà setup_layout extract TỪ dataset mount — không
# phải sản phẩm của step, lần mount sau dataset cung cấp lại. collect_outputs
# bỏ qua để pull chỉ tải sản phẩm thật (vài MB thay vì ~3.5GB dense/index).
_MOUNT_SKIP: dict[str, tuple[str, ...]] = {
    "out-index": ("dense_cache", "index"),
    "out-lexical": ("dense_cache",),
    "out-pairs": ("training_pairs.jsonl",),
    "out-pairs-v3": ("training_pairs_v3.jsonl", "training_pairs_v3_full.jsonl"),
    "out-pairs-v4": ("training_pairs_v4.jsonl",),
    "out-pairs-v5": ("training_pairs_v5.jsonl",),
    "out-rankings": ("rankings_dev_full.json",),
    "out-pyvi": ("pyvi_segments.jsonl",),
    "out-reranker": ("models/reranker-lora",),
    "out-reranker-micro": ("models/reranker-lora-micro",),
    "out-reranker-micro-v4": ("models/reranker-lora-micro-v4",),
    "out-reranker-micro-v5": ("models/reranker-lora-micro-v5",),
}


def collect_outputs() -> None:
    """Gom kết quả (artifacts/models/submissions) → /kaggle/working/output/."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    skip_top_level: set[str] = set()
    for mount in MOUNTS:
        skip_top_level.update(_MOUNT_SKIP.get(mount, ()))
    for name in ("artifacts", "models", "submissions"):
        source = PROJECT_DIR / name
        if source.is_dir() and any(source.iterdir()):

            def _ignore(directory: str, entries: list[str]) -> list[str]:
                if Path(directory) != source:
                    return []
                return [entry for entry in entries if entry in skip_top_level]

            shutil.copytree(source, OUTPUT_DIR / name, dirs_exist_ok=True, ignore=_ignore)
            LOGGER.info("Gom %s/ → output/", name)


def _resolve_username() -> str:
    """KAGGLE_USERNAME có thể thiếu trong .env (local CLI tự suy qua token).

    Kernel-side suy từ `kaggle datasets list --mine` — env đã có
    KAGGLE_API_TOKEN; stdout chứa JSON với ref `user/slug`.
    """
    user = os.environ.get("KAGGLE_USERNAME", "")
    if user:
        return user
    try:
        import json as json_mod

        result = subprocess.run(
            ["kaggle", "datasets", "list", "--mine", "--format", "json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        text = result.stdout or ""
        start = text.find("[")
        if result.returncode == 0 and start >= 0:
            items = json_mod.loads(text[start:])
            for item in items:
                ref = item.get("ref") or ""
                if "/" in ref:
                    return ref.split("/", 1)[0]
    except Exception:  # noqa: BLE001 — fallback chịu lỗi mọi thứ, rỗng là skip
        pass
    return ""


def push_dataset(name: str) -> None:
    """Push sản phẩm task này lên Kaggle dataset (dùng credentials .env)."""
    import json as json_mod

    slug = {
        "out-index": "legalir-out-index",
        "out-lexical": "legalir-out-lexical",
        "out-pairs": "legalir-out-pairs",
        "out-pairs-v3": "legalir-out-pairs-v3",
        "out-pairs-v4": "legalir-out-pairs-v4",
        "out-pairs-v5": "legalir-out-pairs-v5",
        "out-rankings": "legalir-out-rankings",
        "out-pyvi": "legalir-out-pyvi",
        "out-reranker": "legalir-out-reranker",
        "out-reranker-micro": "legalir-out-reranker-micro",
        "out-reranker-micro-v4": "legalir-out-reranker-micro-v4",
        "out-reranker-micro-v5": "legalir-out-reranker-micro-v5",
    }[name]
    owner = _resolve_username()
    if not owner:
        LOGGER.warning(
            "Không suy ra được KAGGLE_USERNAME (env thiếu + list --mine rỗng) — "
            "bỏ qua push dataset"
        )
        return

    dataset_full = f"{owner}/{slug}"

    # Xác định nội dung cần push
    if name == "out-index":
        sources = [OUTPUT_DIR / "artifacts" / d for d in ("dense_cache", "index")]
        sources = [s for s in sources if s.is_dir()]
        title = "LegalIR out-index (vector db)"
    elif name == "out-pairs":
        sources = [OUTPUT_DIR / "artifacts" / "training_pairs.jsonl"]
        sources = [s for s in sources if s.is_file()]
        title = "LegalIR reranker training pairs"
    elif name == "out-rankings":
        # rankings_dev_full.json (dump) + ltr_rerank.txt (booster từ step
        # train-ltr) — push những file nào đang tồn tại.
        sources = [
            OUTPUT_DIR / "artifacts" / f
            for f in ("rankings_dev_full.json", "ltr_rerank.txt")
        ]
        sources = [s for s in sources if s.is_file()]
        title = "LegalIR out-rankings"
    elif name == "out-pairs-v3":
        sources = [OUTPUT_DIR / "artifacts" / "training_pairs_v3.jsonl"]
        sources = [s for s in sources if s.is_file()]
        title = "LegalIR reranker training pairs v3"
    elif name == "out-pairs-v4":
        sources = [OUTPUT_DIR / "artifacts" / "training_pairs_v4.jsonl"]
        sources = [s for s in sources if s.is_file()]
        title = "LegalIR reranker training pairs v4"
    elif name == "out-pairs-v5":
        sources = [OUTPUT_DIR / "artifacts" / "training_pairs_v5.jsonl"]
        sources = [s for s in sources if s.is_file()]
        title = "LegalIR reranker training pairs v5"
    elif name == "out-reranker" or name in (
        "out-reranker-micro",
        "out-reranker-micro-v4",
        "out-reranker-micro-v5",
    ):
        # Keep the dataset layout `models/reranker-lora/...`; mounting it into
        # PROJECT_DIR/artifacts restores the CLI path
        # `artifacts/models/reranker-lora` used by predict-ir-rerank.
        sources = [OUTPUT_DIR / "artifacts" / "models"]
        sources = [s for s in sources if s.is_dir()]
        title = "LegalIR out-reranker (model lora)"
    else:
        return

    if not sources:
        LOGGER.warning("Không có nội dung %s để push", name)
        return

    # Tạo staging
    staging = WORKING_DIR / "dataset-staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    for source in sources:
        destination = staging / source.name
        if source.is_dir():
            shutil.copytree(source, destination, dirs_exist_ok=True)
        else:
            shutil.copy2(source, destination)
    (staging / ".keep").write_text("keep", encoding="utf-8")
    (staging / "dataset-metadata.json").write_text(
        json_mod.dumps({"id": dataset_full, "title": title, "licenses": [{"name": "unknown"}]}),
        encoding="utf-8",
    )

    # Kiểm tra dataset tồn tại?
    check = run(
        ["kaggle", "datasets", "status", dataset_full, "--format", "json"],
        timeout=30,
    )
    dataset_exists = check == 0

    if dataset_exists:
        LOGGER.info("Push version mới cho %s", dataset_full)
        rc = run(["kaggle", "datasets", "version", "-p", str(staging), "-m", "update", "--dir-mode", "zip"])
    else:
        LOGGER.info("Tạo dataset mới %s", dataset_full)
        rc = run(["kaggle", "datasets", "create", "-p", str(staging), "--dir-mode", "zip"])

    if rc != 0:
        LOGGER.error("Push dataset %s thất bại (rc=%d)", dataset_full, rc)
        return

    # Poll ready
    LOGGER.info("Đợi %s ready...", dataset_full)
    deadline = time.time() + 10 * 60
    while time.time() < deadline:
        check = run(
            ["kaggle", "datasets", "status", dataset_full, "--format", "json"],
            timeout=30,
        )
        # Đọc stdout — nhưng run() chỉ trả exit code. Dùng subprocess trực tiếp.
        result = subprocess.run(
            ["kaggle", "datasets", "status", dataset_full, "--format", "json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
        if result.returncode == 0:
            try:
                info = json_mod.loads(result.stdout)
                status = info.get("status", "")
                version = info.get("current_version_number", 0)
                if status == "ready":
                    LOGGER.info("Dataset %s sẵn sàng (v%d)", dataset_full, version)
                    return
                if status == "error":
                    LOGGER.error("Dataset %s xử lý thất bại", dataset_full)
                    return
            except (json_mod.JSONDecodeError, AttributeError):
                pass
        time.sleep(15)
    LOGGER.warning("Dataset %s chưa ready sau 10 phút", dataset_full)


def cleanup() -> None:
    """Xóa working trừ output/ và *.log — output pull không còn rác source."""
    LOGGER.info("Cleanup working dir...")
    for item in WORKING_DIR.iterdir():
        if item.name in ("output", "__notebook__.ipynb", "__results__.html") or item.name.endswith(
            ".log"
        ):
            continue
        try:
            if item.is_dir():
                shutil.rmtree(item, ignore_errors=True)
            else:
                item.unlink(missing_ok=True)
        except OSError:
            pass


def main() -> None:
    success = False
    try:
        extract_bundle()
        os.chdir(PROJECT_DIR)
        setup_layout()
        install_deps()
        exit_code = run_job()
        success = exit_code == 0
    except Exception:  # noqa: BLE001 — đảm bảo collect_outputs/cleanup luôn chạy
        import traceback

        traceback.print_exc()
        success = False
    try:
        collect_outputs()
        if success and PUSH_DATASET:
            push_dataset(PUSH_DATASET)
    finally:
        cleanup()
    print(
        "--- Kaggle Script Execution Finished ---"
        if success
        else "--- Kaggle Script Execution Failed ---",
        flush=True,
    )
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
