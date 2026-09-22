"""Kaggle kernel runner — chạy TRÊN VM Kaggle (kernel_type=script).

Template: scripts/kaggle_cli.py replace placeholder __B64_ZIP__, __ARGS__,
__MOUNTS__, __ENV_VARS__, __PUSH_DATASETS__ rồi `kaggle kernels push`.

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

# Tắt "Loading weights: X%..." khi Transformers materialize model (spam log
# kernel 100+ dòng mỗi lần load). ENV var chỉ tắt tqdm thường; còn thanh
# materialize do tqdm trong `modeling_utils` — chặn bằng disable_progress_bar.
os.environ.setdefault("TRANSFORMERS_TQDM_DISABLE", "1")
try:
    from transformers.utils import logging as _hf_logging

    _hf_logging.disable_progress_bar()
except ImportError:
    pass  # Trên kernel chưa cài transformers ở bootstrap: env var lo phần còn lại
# Job chạy qua SUBPROCESS (`/usr/bin/python3 scripts/...`) nên lệnh in-process
# trên không tới được — chỉ ENV VAR mới lan sang tiến trình con (vụ e1 20/09:
# embed_ft_probe.py load model trực tiếp, không import legal.rerank nên spam).
# TQDM_DISABLE=1 (tqdm>=4.66) tắt MỌI thanh tqdm kể cả modeling_utils;
# HF_HUB_DISABLE_PROGRESS_BARS tắt thanh download model.
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

# ==== GENERATED CONFIG — kaggle_cli.py replace các placeholder (json.dumps) ====
B64_ZIP = __B64_ZIP__  # type: ignore  # noqa: F821
MODULE = __MODULE__  # type: ignore  # noqa: F821  — "ir" hoặc "qa"
ARGS = __ARGS__  # type: ignore  # noqa: F821  — list[str]
MOUNTS = __MOUNTS__  # type: ignore  # noqa: F821  — list str: "data", "out-index", "out-reranker"
ENV_VARS = __ENV_VARS__  # type: ignore  # noqa: F821  — list[(key, value)] từ .env (gồm KAGGLE_*)
PUSH_DATASETS = __PUSH_DATASETS__  # type: ignore  # noqa: F821 — list, ví dụ ["out-pairs-v3", "out-lexical"]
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


def _extract_archive_into(archive: Path, target: Path) -> None:
    """Bung 1 file .zip do push `--dir-mode zip` tạo ra vào đúng vị trí.

    Zip có thể giữ prefix thư mục (`dense_cache/...`) hoặc chứa file phẳng.
    Đích: chính `target` nếu `target.name == archive.stem`
    (ví dụ out-lexical → artifacts/dense_cache + dense_cache.zip),
    ngược lại `target/<stem>` (ví dụ out-index → artifacts/ +
    dense_cache.zip/index.zip).
    """
    stem = archive.stem
    with zipfile.ZipFile(archive) as zf:
        members = [info for info in zf.infolist() if not info.is_dir()]
        names = [info.filename for info in members]
        prefix = stem + "/"
        if names and all(name.startswith(prefix) for name in names):
            stripped = {name: name[len(prefix):] for name in names}
        else:
            stripped = {name: name for name in names}
        dest_root = target if target.name == stem else target / stem
        for info in members:
            rel = stripped[info.filename]
            if not rel or rel.startswith(("/", "\\")) or ".." in Path(rel).parts:
                continue
            out = dest_root / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, out.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    archive.unlink()


def extract_dataset_dir(source: Path, target: Path) -> None:
    """Giải nén dataset dạng folder/zip vào target (writable)."""
    target.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, target, dirs_exist_ok=True)
        # Dataset push bằng --dir-mode zip để lại <dir>.zip trong dataset —
        # copytree không bung → cache miss hàng loạt (vụ out-lexical 15/09:
        # dense_cache.zip nằm nguyên trong target, fit lại TF-IDF 11 phút).
        for archive in sorted(target.glob("*.zip")):
            _extract_archive_into(archive, target)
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
            LOGGER.warning("Không mount được legalir-data — không có data — kernel sẽ thiếu corpus")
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
            LOGGER.info("Copy out-index → artifacts/ (dense_cache)")
        else:
            LOGGER.warning("Không mount được legalir-out-index — bắt đầu không có dense index")
    if "out-lexical" in MOUNTS:
        source = find_input("legalir-out-lexical")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts" / "dense_cache")
            LOGGER.info("Copy out-lexical → artifacts/dense_cache/ (lexical cache — bỏ fit TF-IDF)")
        else:
            LOGGER.warning("Không mount được legalir-out-lexical — lexical sẽ fit từ đầu (~10-12 phút/shard)")
    if "out-pairs-v3" in MOUNTS:
        source = find_input("legalir-out-pairs-v3")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-pairs-v3 → artifacts/training_pairs_v3.jsonl")
        else:
            LOGGER.warning("Không mount được legalir-out-pairs-v3 — thiếu training pairs v3")
    if "out-pairs-v5" in MOUNTS:
        source = find_input("legalir-out-pairs-v5")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-pairs-v5 → artifacts/training_pairs_v5.jsonl")
        else:
            LOGGER.warning("Không mount được legalir-out-pairs-v5 — thiếu training pairs v5 (inference-window)")
    if "out-pairs-v6" in MOUNTS:
        source = find_input("legalir-out-pairs-v6")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-pairs-v6 → artifacts/training_pairs_v6.jsonl")
        else:
            LOGGER.warning("Không mount được legalir-out-pairs-v6 — thiếu training pairs v6 (full-neg)")
    if "out-pairs-v10c" in MOUNTS:
        source = find_input("legalir-out-pairs-v10c")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-pairs-v10c → artifacts/training_pairs_v10c.jsonl")
        else:
            LOGGER.warning("Không mount được legalir-out-pairs-v10c — thiếu training pairs v10c (blockers)")
    if "out-candidates" in MOUNTS:
        source = find_input("legalir-out-candidates")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-candidates → artifacts/candidates_top40.jsonl")
        else:
            LOGGER.warning("Không mount được legalir-out-candidates — thiếu candidates top-40")
    if "out-scores" in MOUNTS:
        source = find_input("legalir-out-scores")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-scores → artifacts/reranker_scores.jsonl")
        else:
            LOGGER.warning("Không mount được legalir-out-scores — thiếu zero-shot scores")
    if "out-qembs" in MOUNTS:
        source = find_input("legalir-out-qembs")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-qembs → artifacts/qembs_train.npz (mine tái dùng)")
        else:
            LOGGER.warning("Không mount được legalir-out-qembs — mine encode lại từ đầu")
    if "out-reranker" in MOUNTS:
        source = find_input("legalir-out-reranker")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-reranker → artifacts/models/")
        else:
            LOGGER.warning("Không mount được legalir-out-reranker — bắt đầu không có model")
    if "out-reranker-v5" in MOUNTS:
        source = find_input("legalir-out-reranker-v5")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-reranker-v5 → artifacts/models/")
        else:
            LOGGER.warning("Không mount được legalir-out-reranker-v5 — thiếu adapter v5")
    if "out-reranker-v6" in MOUNTS:
        source = find_input("legalir-out-reranker-v6")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-reranker-v6 → artifacts/models/")
        else:
            LOGGER.warning("Không mount được legalir-out-reranker-v6 — thiếu adapter v6")
    if "out-reranker-v7" in MOUNTS:
        source = find_input("legalir-out-reranker-v7")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-reranker-v7 → artifacts/models/")
        else:
            LOGGER.warning("Không mount được legalir-out-reranker-v7 — thiếu adapter v7")
    if "out-reranker-v8" in MOUNTS:
        source = find_input("legalir-out-reranker-v8")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-reranker-v8 → artifacts/models/")
        else:
            LOGGER.warning("Không mount được legalir-out-reranker-v8 — thiếu adapter v8")
    if "out-reranker-v9" in MOUNTS:
        source = find_input("legalir-out-reranker-v9")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-reranker-v9 → artifacts/models/")
        else:
            LOGGER.warning("Không mount được legalir-out-reranker-v9 — thiếu adapter v9")
    if "out-reranker-v10" in MOUNTS:
        source = find_input("legalir-out-reranker-v10")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-reranker-v10 → artifacts/models/")
        else:
            LOGGER.warning("Không mount được legalir-out-reranker-v10 — thiếu adapter v10")
    if "out-reranker-v10c" in MOUNTS:
        source = find_input("legalir-out-reranker-v10c")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-reranker-v10c → artifacts/models/")
        else:
            LOGGER.warning("Không mount được legalir-out-reranker-v10c — thiếu adapter v10c")
    if "out-reranker-v10ln" in MOUNTS:
        source = find_input("legalir-out-reranker-v10ln")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-reranker-v10ln → artifacts/models/")
        else:
            LOGGER.warning("Không mount được legalir-out-reranker-v10ln — thiếu adapter v10ln")
    if "out-reranker-vn" in MOUNTS:
        source = find_input("legalir-out-reranker-vn")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-reranker-vn → artifacts/models/")
        else:
            LOGGER.warning("Không mount được legalir-out-reranker-vn — thiếu adapter vn")
    if "out-embed-e1" in MOUNTS:
        source = find_input("legalir-out-embed-e1")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-embed-e1 → artifacts/models/ (model merged, load như thường)")
        else:
            LOGGER.warning("Không mount được legalir-out-embed-e1 — thiếu embedder e1")
    if "out-index-e1" in MOUNTS:
        source = find_input("legalir-out-index-e1")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-index-e1 → artifacts/ (dense_cache window mới)")
        else:
            LOGGER.warning("Không mount được legalir-out-index-e1 — bắt đầu không có dense index e1")
    if "out-pairs-e1" in MOUNTS:
        source = find_input("legalir-out-pairs-e1")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-pairs-e1 → artifacts/training_pairs_e1.jsonl")
        else:
            LOGGER.warning("Không mount được legalir-out-pairs-e1 — thiếu training pairs e1")
    if "out-reranker-e1" in MOUNTS:
        source = find_input("legalir-out-reranker-e1")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-reranker-e1 → artifacts/models/")
        else:
            LOGGER.warning("Không mount được legalir-out-reranker-e1 — thiếu adapter e1")
    if "out-candidates-e1" in MOUNTS:
        source = find_input("legalir-out-candidates-e1")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-candidates-e1 → artifacts/candidates_top40_e1.jsonl")
        else:
            LOGGER.warning("Không mount được legalir-out-candidates-e1 — thiếu candidates e1")
    if "out-qa-generator" in MOUNTS:
        source = find_input("legalir-out-qa-generator")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-qa-generator → artifacts/models/")
        else:
            LOGGER.warning("Không mount được legalir-out-qa-generator — bắt đầu không có QA model")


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
        # Nguyên bản champion 01/09: không pin → pip giữ version transformers sẵn
        # trong image Kaggle (bare install không nâng cấp). Pin >=4.51,<5 cũ
        # lôi 4.x mới nhất từ PyPI → khác version image champion → gradient
        # checkpointing đổi hành vi, loss 0.59→0.79, gate 0.9177→0.866.
        "transformers",
        "datasets",
        "faiss-cpu",
        # Train reranker chạy qua ST CrossEncoderTrainer (17/09) — API loss/
        # trainer phải khớp local 5.6.1 (pin trong pyproject KHÔNG tới được
        # kernel vì kernel dùng .[core], không phải .[ml]) → pin thẳng ở đây.
        "sentence-transformers==5.6.1",
        "lightgbm",
        "kaggle>=2.2",
    ]
    if run([sys.executable, "-m", "pip", "install", "-q", "-e", ".[core]", *packages]) != 0:
        raise RuntimeError("pip install thất bại")
    # Fingerprint env — pip -q không lộ version, cần để truy khi kết quả lệch.
    run([sys.executable, "-c",
         ("import torch,transformers,accelerate,peft,sentence_transformers;"
          "print('ENV', torch.__version__, transformers.__version__, "
          "accelerate.__version__, peft.__version__, "
          "'st', sentence_transformers.__version__)")])
    # Sức khỏe GPU host (lottery T4 throttle/noisy-neighbor từng làm pace
    # lệch vài lần mà code không đổi) — read-only, fail mềm.
    try:
        import subprocess as subprocess_mod

        smi = shutil.which("nvidia-smi")
        if smi:
            probe = subprocess_mod.run(
                [smi, "--query-gpu=index,name,clocks.sm,temperature.gpu,utilization.gpu",
                 "--format=csv,nounits"],
                capture_output=True, text=True, timeout=30, check=False,
            )
            for line in (probe.stdout or "").strip().splitlines():
                LOGGER.info("GPUHOST: %s", line)
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Không đọc được nvidia-smi: %s", exc)


def run_job() -> int:
    # Train steps chạy qua `accelerate launch` để dùng cả 2× T4 của kernel
    # (plain `python -m` chỉ thấy cuda:0). Accelerate tự detect số GPU và chỉ
    # launch 1 process nếu máy có 1 GPU. Các steps khác (evaluate/predict/
    # audit) vẫn single-process — chạy DDP sẽ nhân đôi công việc vô ích.
    is_migrate = bool(ARGS) and ARGS[0] == "migrate-datasets"
    is_retrieve_candidates = bool(ARGS) and ARGS[0] == "retrieve-candidates"
    is_score_zeroshot = bool(ARGS) and ARGS[0] == "score-zeroshot"
    is_mine_pairs = bool(ARGS) and ARGS[0] == "mine-pairs"
    is_eval_rerank = bool(ARGS) and ARGS[0] == "eval-rerank"
    is_embed_ft = bool(ARGS) and ARGS[0] == "embed-ft-probe"
    is_training = bool(ARGS) and ARGS[0] == "train-transformer"
    if is_migrate:
        # Migration datasets giữa accounts — script độc lập đọc env
        # (KAGGLE_* = acc đích, MIGRATE_SOURCE_* = acc nguồn từ .env).
        command = [sys.executable, str(PROJECT_DIR / "scripts" / "kaggle_migrate.py")]
    elif is_retrieve_candidates:
        # Retrieve lexical top-40 chunks — CPU script độc lập.
        command = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "retrieve_candidates.py"),
            *ARGS[1:],
        ]
    elif is_score_zeroshot:
        # Zero-shot bge-reranker scoring — GPU script độc lập.
        command = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "score_zeroshot.py"),
            *ARGS[1:],
        ]
    elif is_eval_rerank:
        # Chấm lại reranker production trên candidate window có sẵn — GPU script
        # độc lập, KHÔNG retrieve lại (đọc candidates_top40.jsonl).
        command = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "eval_candidates.py"),
            *ARGS[1:],
        ]
    elif is_mine_pairs:
        # Mine pairs từ candidates + scores — CPU script độc lập.
        command = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "mine_pairs.py"),
            *ARGS[1:],
        ]
    elif is_embed_ft:
        # e1 (20/09): probe fine-tune bi-encoder in-domain (trần truy hồi) —
        # GPU script độc lập, đọc chunks cache + pairs v5, ghi e1_report.json.
        command = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "embed_ft_probe.py"),
            *ARGS[1:],
        ]
    elif ARGS[0] == "build-v10c-pairs":
        # v10c (21/09): rewrite pairs v6 (pos nguyên + blocker-negs) — CPU
        # script độc lập, đọc pairs v6 + candidates, ghi training_pairs_v10c.
        command = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "build_v10c_pairs.py"),
            *ARGS[1:],
        ]
    elif is_training:
        launcher = shutil.which("accelerate") or str(Path(sys.executable).parent / "accelerate")
        command = [launcher, "launch", "-m", "legal.cli", "--task", MODULE, *ARGS]
    else:
        command = [sys.executable, "-m", "legal.cli", "--task", MODULE, *ARGS]
    started = time.perf_counter()
    exit_code = run(command, timeout=11 * 3600)
    LOGGER.info("Job thoát mã %d sau %.1fs", exit_code, time.perf_counter() - started)
    return exit_code


# Sub-path trong artifacts/ mà setup_layout extract TỪ dataset mount — không
# phải sản phẩm của step, lần mount sau dataset cung cấp lại. collect_outputs
# bỏ qua để pull chỉ tải sản phẩm thật (vài MB thay vì ~3.5GB dense/index).
_MOUNT_SKIP: dict[str, tuple[str, ...]] = {
    # "index" (legal.duckdb, doc-store legacy trong dataset out-index): không
    # code nào đọc (grep sạch) — collect nó là copy GBs vô ích, góp phần ENOSPC
    # retrieve 18/09. Step index-dense (producer) có override clear-skip riêng.
    "out-index": ("dense_cache", "index"),
    "out-lexical": ("dense_cache",),
    "out-pairs-v3": ("training_pairs_v3.jsonl",),
    "out-candidates": ("candidates_top40.jsonl",),
    # out-scores không có consumer trong chain (diagnostic chạy tay) nên không
    # skip — step nào mount nó trong tương lai thì thêm lại.
    # Không skip file dump (rankings_dev_full.json): step dump diagnostic ghi
    # tươi mỗi lần chạy, file về local qua pull-output. Chỉ mount mà không đọc
    # (dead mount) mới là rác.
    # out-reranker (champion cũ): gỡ 19/09 cùng adopt v5 — không step nào mount
    # (rollback thì mount tay).
    "out-qembs": ("qembs_train.npz",),
    "out-qa-generator": ("models/qa-lora",),
}


def collect_outputs() -> None:
    """Gom kết quả (artifacts/models/submissions) → /kaggle/working/output/."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    skip_top_level: set[str] = set()
    for mount in MOUNTS:
        skip_top_level.update(_MOUNT_SKIP.get(mount, ()))
    if "out-index" in PUSH_DATASETS:
        # index-dense là PRODUCER của dense_cache/index — dù mount out-lexical
        # (cung cấp cùng tên dense_cache), embeddings vừa encode phải được đẩy
        # lên out-index. Clear skip để không triệt sản phẩm của step.
        skip_top_level = set()
    for name in ("artifacts", "models", "submissions"):
        source = PROJECT_DIR / name
        if source.is_dir() and any(source.iterdir()):

            def _ignore(directory: str, entries: list[str], _source: Path = source) -> list[str]:
                if Path(directory) != _source:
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
            check=False,
        )
        text = result.stdout or ""
        start = text.find("[")
        if result.returncode == 0 and start >= 0:
            items = json_mod.loads(text[start:])
            for item in items:
                ref = item.get("ref") or ""
                if "/" in ref:
                    return ref.split("/", 1)[0]
    except Exception:  # fallback chịu lỗi mọi thứ, log DEBUG rồi trả rỗng
        LOGGER.debug("Suy username từ kaggle CLI thất bại — trả rỗng", exc_info=True)
    return ""


def _lexical_cache_sources() -> list[Path]:
    """Joblib TF-IDF production cho dataset out-lexical.

    Mirror `kaggle_cli._lexical_caches` (15/09: thống nhất 2 đường push —
    trước đây kernel push cả dir dense_cache còn local chỉ push 1 joblib).
    Chọn file LỚN NHẤT để phân biệt cache production (~1.5GB) với cache
    smoke/subset (~33MB). KHÔNG push chunks jsonl: re-chunk rẻ (~15s) và
    fingerprint content-derived nên lexical vẫn hit.
    """
    cache_dir = OUTPUT_DIR / "artifacts" / "dense_cache"
    if not cache_dir.is_dir():
        return []
    ordered = sorted(
        cache_dir.glob("lexical_*.joblib"),
        key=lambda path: path.stat().st_size,
        reverse=True,
    )
    return ordered[:1]


# Dataset adapter 1-track-1: stage theo CHUẨN models/<adapter>/... (khớp
# out-reranker: dataset root chứa models/reranker-lora/...). Mount vào
# PROJECT_DIR/artifacts khôi phục đúng CLI path artifacts/models/<adapter>.
# KHÔNG push cả models/ (bundle adapter track khác + rác local đi theo dataset).
ADAPTER_DATASETS: dict[str, str] = {
    "out-reranker": "reranker-lora",
    "out-reranker-v5": "reranker-v5",
    "out-reranker-v6": "reranker-v6",
    "out-reranker-v7": "reranker-v7",
    "out-reranker-v8": "reranker-v8",
    "out-reranker-v9": "reranker-v9",
    "out-reranker-v10": "reranker-v10",
    "out-reranker-v10c": "reranker-v10c",
    "out-reranker-v10ln": "reranker-v10ln",
    "out-reranker-vn": "reranker-vn",
    "out-embed-e1": "embed-e1",
    "out-reranker-e1": "reranker-e1",
}


def _stage_into(
    staging: Path,
    sources: list[Path],
    stage_map: list[tuple[Path, str]],
) -> None:
    """Copy nguồn vào staging — stage_map giữ layout chuẩn (models/<adapter>/...)."""
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    for source in sources:
        destination = staging / source.name
        if source.is_dir():
            shutil.copytree(source, destination, dirs_exist_ok=True)
        else:
            shutil.copy2(source, destination)
    for src, rel in stage_map:
        destination = staging / rel
        if destination.exists():
            shutil.rmtree(destination) if destination.is_dir() else destination.unlink()
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, destination, dirs_exist_ok=True)


def _adapter_stage(name: str) -> tuple[Path, str] | None:
    """(nguồn adapter local, đường dẫn staging) theo chuẩn models/<adapter>/..."""
    adapter = ADAPTER_DATASETS.get(name)
    if adapter is None:
        return None
    src = OUTPUT_DIR / "artifacts" / "models" / adapter
    if not src.is_dir():
        return None
    return src, f"models/{adapter}"


def push_dataset(name: str) -> None:
    """Push sản phẩm task này lên Kaggle dataset (dùng credentials .env)."""
    import json as json_mod

    slug = {
        "out-index": "legalir-out-index",
        "out-lexical": "legalir-out-lexical",
        "out-pairs-v3": "legalir-out-pairs-v3",
        "out-reranker": "legalir-out-reranker",
        "out-pairs-v5": "legalir-out-pairs-v5",
        "out-reranker-v5": "legalir-out-reranker-v5",
        "out-pairs-v6": "legalir-out-pairs-v6",
        "out-reranker-v6": "legalir-out-reranker-v6",
        "out-reranker-v7": "legalir-out-reranker-v7",
        "out-reranker-v8": "legalir-out-reranker-v8",
        "out-reranker-v9": "legalir-out-reranker-v9",
        "out-reranker-v10": "legalir-out-reranker-v10",
        "out-reranker-v10c": "legalir-out-reranker-v10c",
        "out-reranker-v10ln": "legalir-out-reranker-v10ln",
        "out-reranker-vn": "legalir-out-reranker-vn",
        "out-pairs-v10c": "legalir-out-pairs-v10c",
        "out-embed-e1": "legalir-out-embed-e1",
        "out-index-e1": "legalir-out-index-e1",
        "out-pairs-e1": "legalir-out-pairs-e1",
        "out-reranker-e1": "legalir-out-reranker-e1",
        "out-candidates-e1": "legalir-out-candidates-e1",
        "out-qa-generator": "legalir-out-qa-generator",
        "out-candidates": "legalir-out-candidates",
        "out-qembs": "legalir-out-qembs",
        "out-scores": "legalir-out-scores",
    }[name]
    owner = _resolve_username()
    if not owner:
        LOGGER.warning(
            "Không suy ra được KAGGLE_USERNAME (env thiếu + list --mine rỗng) — "
            "bỏ qua push dataset"
        )
        return

    dataset_full = f"{owner}/{slug}"

    # (nguồn, đường dẫn tương đối trong staging) — cho dataset cần layout khác
    # tên nguồn local (adapter 1-track-1 stage thành models/<adapter>/...).
    sources: list[Path] = []
    stage_map: list[tuple[Path, str]] = []
    staged = _adapter_stage(name)
    if staged is not None:
        stage_map.append(staged)

    # Xác định nội dung cần push
    if name == "out-index":
        sources = [OUTPUT_DIR / "artifacts" / d for d in ("dense_cache",)]
        sources = [s for s in sources if s.is_dir()]
        title = "LegalIR out-index (dense)"
    elif name == "out-pairs-v3":
        sources = [OUTPUT_DIR / "artifacts" / "training_pairs_v3.jsonl"]
        sources = [s for s in sources if s.is_file()]
        title = "LegalIR reranker training pairs v3"
    elif name == "out-reranker":
        # 1-track-1 theo chuẩn models/<adapter>/... (xem ADAPTER_DATASETS) —
        # chỉ stage reranker-lora, không bundle cả models/ local.
        title = "LegalIR reranker full-v3 (LoRA)"
    elif name == "out-pairs-v5":
        sources = [OUTPUT_DIR / "artifacts" / "training_pairs_v5.jsonl"]
        sources = [s for s in sources if s.is_file()]
        title = "LegalIR pairs v5 (inference-window)"
    elif name == "out-pairs-v6":
        sources = [OUTPUT_DIR / "artifacts" / "training_pairs_v6.jsonl"]
        sources = [s for s in sources if s.is_file()]
        title = "LegalIR pairs v6 (full-neg)"
    elif name == "out-reranker-v5":
        # 1-track-1 theo chuẩn models/<adapter>/... (xem ADAPTER_DATASETS).
        title = "LegalIR reranker v5 (LoRA)"
    elif name == "out-reranker-v6":
        # 1-track-1 theo chuẩn models/<adapter>/... (xem ADAPTER_DATASETS).
        title = "LegalIR reranker v6 (LoRA)"
    elif name == "out-reranker-v7":
        # 1-track-1 theo chuẩn models/<adapter>/... (xem ADAPTER_DATASETS).
        title = "LegalIR reranker v7 (LoRA)"
    elif name == "out-reranker-v8":
        # 1-track-1 theo chuẩn models/<adapter>/... (xem ADAPTER_DATASETS).
        title = "LegalIR reranker v8 (LoRA)"
    elif name == "out-reranker-v9":
        # 1-track-1 theo chuẩn models/<adapter>/... (xem ADAPTER_DATASETS).
        title = "LegalIR reranker v9 (LoRA)"
    elif name == "out-reranker-v10":
        # 1-track-1 theo chuẩn models/<adapter>/... (xem ADAPTER_DATASETS).
        title = "LegalIR reranker v10 (LoRA)"
    elif name == "out-reranker-vn":
        # 1-track-1 theo chuẩn models/<adapter>/... (xem ADAPTER_DATASETS).
        title = "LegalIR reranker vn (LoRA)"
    elif name == "out-reranker-v10ln":
        # 1-track-1 theo chuẩn models/<adapter>/... (xem ADAPTER_DATASETS).
        title = "LegalIR reranker v10ln (LoRA)"
    elif name == "out-pairs-v10c":
        sources = [OUTPUT_DIR / "artifacts" / "training_pairs_v10c.jsonl"]
        sources = [s for s in sources if s.is_file()]
        title = "LegalIR pairs v10c (blockers)"
    elif name == "out-reranker-v10c":
        # 1-track-1 theo chuẩn models/<adapter>/... (xem ADAPTER_DATASETS).
        title = "LegalIR reranker v10c (LoRA)"
    elif name == "out-embed-e1":
        # Model merged plain stage thành models/embed-e1 (xem ADAPTER_DATASETS).
        title = "LegalIR embedder e1 (merged)"
    elif name == "out-index-e1":
        sources = [OUTPUT_DIR / "artifacts" / d for d in ("dense_cache",)]
        sources = [s for s in sources if s.is_dir()]
        title = "LegalIR out-index e1 (dense)"
    elif name == "out-pairs-e1":
        sources = [OUTPUT_DIR / "artifacts" / "training_pairs_e1.jsonl"]
        sources = [s for s in sources if s.is_file()]
        title = "LegalIR pairs e1 (new window)"
    elif name == "out-reranker-e1":
        # 1-track-1 theo chuẩn models/<adapter>/... (xem ADAPTER_DATASETS).
        title = "LegalIR reranker e1 (LoRA)"
    elif name == "out-candidates-e1":
        sources = [OUTPUT_DIR / "artifacts" / "candidates_top40_e1.jsonl"]
        meta = OUTPUT_DIR / "artifacts" / "candidates_top40_e1.meta.json"
        if meta.is_file():
            sources = [*sources, meta]
        sources = [s for s in sources if s.is_file()]
        title = "LegalIR candidates e1 top-40"
    elif name == "out-qa-generator":
        # Keep the dataset layout `models/qa-lora/...`; mounting it into
        # PROJECT_DIR/artifacts restores `artifacts/models/qa-lora`.
        sources = [OUTPUT_DIR / "artifacts" / "models"]
        sources = [s for s in sources if s.is_dir()]
        title = "LegalIR QA generator (LoRA Qwen3-1.7B)"
    elif name == "out-lexical":
        # Chỉ joblib TF-IDF production (mirror kaggle_cli._lexical_caches);
        # mount out-lexical extract ngược về artifacts/dense_cache (setup_layout).
        sources = _lexical_cache_sources()
        title = "LegalIR lexical cache"
    elif name == "out-candidates":
        sources = [OUTPUT_DIR / "artifacts" / "candidates_top40.jsonl"]
        meta = OUTPUT_DIR / "artifacts" / "candidates_top40.meta.json"
        if meta.is_file():
            sources = [*sources, meta]
        sources = [s for s in sources if s.is_file()]
        title = "LegalIR candidates top-40"
    elif name == "out-scores":
        sources = [OUTPUT_DIR / "artifacts" / "reranker_scores.jsonl"]
        sources = [s for s in sources if s.is_file()]
        title = "LegalIR reranker zero-shot scores"
    elif name == "out-qembs":
        sources = [OUTPUT_DIR / "artifacts" / "qembs_train.npz"]
        sources = [s for s in sources if s.is_file()]
        title = "LegalIR query embeddings (train)"
    else:
        return

    if not sources and not stage_map:
        LOGGER.warning("Không có nội dung %s để push", name)
        return

    # Tạo staging
    staging = WORKING_DIR / "dataset-staging"
    _stage_into(staging, sources, stage_map)
    # Guard vụ 13/09: Kaggle bắt title 6-50 ký tự — fail sớm ở local
    # thay vì cháy kernel 45' rồi mới rớt lúc push.
    if not 6 <= len(title) <= 50:
        raise ValueError(f"Dataset title dài {len(title)} ký tự (giới hạn 6-50): {title!r}")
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

    # Lấy version hiện tại TRƯỚC khi push — poll phải chờ version MỚI ready,
    # tránh return sớm khi thấy version cũ "ready" trong lúc upload.
    version_before = 0
    try:
        _prev = subprocess.run(
            ["kaggle", "datasets", "status", dataset_full, "--format", "json"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=30, check=False,
        )
        if _prev.returncode == 0:
            version_before = int(json_mod.loads(_prev.stdout).get("current_version_number", 0))
    except Exception:  # noqa: BLE001, S110 — query trước push, fail thì dùng 0
        pass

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
                    if version > version_before:
                        LOGGER.info("Dataset %s sẵn sàng (v%d)", dataset_full, version)
                        return
                    LOGGER.debug("Dataset %s ready nhưng v%d <= v%d — chờ tiếp", dataset_full, version, version_before)
                if status == "error":
                    if version > version_before:
                        LOGGER.error("Dataset %s xử lý thất bại (v%d)", dataset_full, version)
                        return
                    LOGGER.debug("Dataset %s error v%d cũ — chờ version mới", dataset_full, version)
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
        if success and PUSH_DATASETS:
            for ds in PUSH_DATASETS:
                push_dataset(ds)
        # Chain mode (fire-and-forget): push kernel tiếp theo rồi finish ngay,
        # không poll — kernel con tự chạy độc lập.
        if success:
            import json as _json

            try:
                raw_steps = os.environ.get("LEGALIR_CHAIN_STEPS", "")
                raw_index = os.environ.get("LEGALIR_CHAIN_INDEX", "")
                steps = _json.loads(raw_steps) if raw_steps else []
                index = int(raw_index) if raw_index else -1
            except (ValueError, TypeError):
                steps, index = [], -1
            if isinstance(steps, list) and 0 <= index + 1 < len(steps):
                next_step = steps[index + 1]
                LOGGER.info("Chain: push kernel step '%s' (%d/%d)", next_step, index + 2, len(steps))
                try:
                    subprocess.run(
                        [sys.executable, str(PROJECT_DIR / "scripts" / "kaggle_cli.py"),
                         "run", next_step, "--push-only"],
                        check=True,
                    )
                except (subprocess.CalledProcessError, OSError) as exc:
                    LOGGER.error(
                        "Chain: push kernel '%s' thất bại (%s) — step hiện tại vẫn xong, "
                        "chạy tay: python scripts/kaggle_cli.py run %s",
                        next_step, exc, next_step,
                    )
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
