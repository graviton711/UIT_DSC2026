"""Kaggle kernel runner — chạy TRÊN VM Kaggle (kernel_type=script).

Template: scripts/kaggle_cli.py thay các placeholder (B64_ZIP, MODULE, ARGS,
MOUNTS, ENV_VARS, PUSH_DATASETS) rồi `kaggle kernels push`.
LƯU Ý: không viết tên placeholder dạng __...__ ở đây — render thay thế
mọi occurrence, nhắc lại token trong docstring sẽ nhúng payload 2 lần
và đẩy file vượt giới hạn source Kaggle (~1 MiB → SaveKernel HTTP 400).

Sau job: gom kết quả vào /kaggle/working/output/, push dataset nếu step yêu
cầu, chờ version mới `ready`, rồi fire-and-forget step kế tiếp. Lỗi
publish/handoff dừng chain; local vẫn có thể pull output sau complete.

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


# Mount nào được symlink thay vì copy — CHỈ khi step hiện tại là consumer
# (không ghi vào target) và mount là folder đã bung (không chứa archive).
# Producer (ghi vào target) của từng mount → bắt buộc copy để có bản writable.
# out-index/out-lexical cùng target artifacts/dense_cache: index-dense mount
# out-lexical ở vai consumer (chỉ đọc joblib) nhưng ghi dense_cache mới, còn
# index-lexical là producer của cả hai → gate theo ARGS từng mount.
_READONLY_LINK_PRODUCERS: dict[str, tuple[tuple[str, ...], ...]] = {
    "out-index": (("index-dense",), ("index-lexical",)),
    "out-lexical": (("index-lexical",),),
    "exp-v5f-retrieval": (("v5-freeze", "retrieval"),),
}

_SKIP_LINK_NAMES = (".keep", "dataset-metadata.json")


def _linkable_mount(source: Path) -> bool:
    """Mount folder đã bung (không archive) → symlink được, 0 byte disk."""
    if not source.is_dir():
        return False
    return not any(
        entry.is_file() and entry.name.endswith((".zip", ".tar", ".tar.gz", ".tgz"))
        for entry in source.iterdir()
    )


def _allow_readonly_link(mount: str) -> bool:
    """Step hiện tại có được phép đọc mount này qua symlink không."""
    producers = _READONLY_LINK_PRODUCERS.get(mount, ())
    if not producers:
        return False
    args = list(ARGS) if isinstance(ARGS, list) else []
    return not any(tuple(args[: len(prefix)]) == prefix for prefix in producers)


def _symlink_tree(source: Path, target: Path, *, label: str) -> tuple[int, int]:
    """Symlink từng file từ mount read-only vào target. Trả về (files, bytes).

    Bỏ qua .keep/dataset-metadata.json. Symlink cùng file đã tồn tại → giữ
    nguyên; file thật khác nội dung → thay bằng symlink (ngang với copy đè).
    KHÔNG sửa mount nguồn. OSError (VD Windows thiếu quyền) → raise để
    caller fallback copy.
    """
    linked = 0
    total = 0
    for path in sorted(p for p in source.rglob("*") if p.is_file()):
        if path.name in _SKIP_LINK_NAMES:
            continue
        dest = target / path.relative_to(source)
        if os.path.lexists(dest):
            try:
                if dest.is_symlink() and os.path.realpath(dest) == os.path.realpath(path):
                    continue
            except OSError:
                pass
            if dest.is_dir() and not dest.is_symlink():
                raise FileExistsError(f"{label}: {dest} là thư mục thật — không đè bằng symlink")
            dest.unlink()
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(path, dest)
        linked += 1
        total += path.stat().st_size
    return linked, total


def mount_readonly_dir(source: Path, target: Path, *, mount: str, label: str) -> str:
    """Mount cache read-only: symlink khi an toàn, ngược lại copy như cũ.

    Trả về 'symlink' hoặc 'copy'. Archive trong mount hoặc step là producer
    → giữ nguyên đường copy+unzip cũ.
    """
    if _allow_readonly_link(mount) and _linkable_mount(source):
        try:
            target.mkdir(parents=True, exist_ok=True)
            linked, total = _symlink_tree(source, target, label=label)
            LOGGER.info("Link %s → %s (%d files, %.1f GB, 0 byte working)",
                        label, target, linked, total / 1073741824.0)
            return "symlink"
        except OSError as exc:
            LOGGER.warning("Symlink %s thất bại (%s) — fallback copy", label, exc)
    extract_dataset_dir(source, target)
    return "copy"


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
            mode = mount_readonly_dir(source, PROJECT_DIR / "artifacts",
                                      mount="out-index", label="out-index")
            LOGGER.info("%s out-index → artifacts/ (dense_cache)",
                        "Link" if mode == "symlink" else "Copy")
        else:
            LOGGER.warning("Không mount được legalir-out-index — bắt đầu không có dense index")
    if "out-lexical" in MOUNTS:
        source = find_input("legalir-out-lexical")
        if source is not None:
            mode = mount_readonly_dir(source, PROJECT_DIR / "artifacts" / "dense_cache",
                                      mount="out-lexical", label="out-lexical")
            LOGGER.info("%s out-lexical → artifacts/dense_cache/ (lexical cache — bỏ fit TF-IDF)",
                        "Link" if mode == "symlink" else "Copy")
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
    for mount_name, slug, adapter_name in (
        (
            "out-reranker-lce-base",
            "legalir-out-reranker-lce-base",
            "reranker-lce-base",
        ),
        (
            "out-reranker-lce-d1c",
            "legalir-out-reranker-lce-d1c",
            "reranker-lce-d1c",
        ),
    ):
        if mount_name not in MOUNTS:
            continue
        source = find_input(slug)
        if source is None:
            raise FileNotFoundError(f"Không mount được {slug}")
        extract_dataset_dir(source, PROJECT_DIR / "artifacts")
        adapter_config = (
            PROJECT_DIR / "artifacts" / "models" / adapter_name / "adapter_config.json"
        )
        if not adapter_config.is_file():
            raise FileNotFoundError(
                f"Dataset {slug} sai layout; thiếu {adapter_config}"
            )
        LOGGER.info("Copy %s → artifacts/models/%s", mount_name, adapter_name)
    if "out-pairs-d1c" in MOUNTS:
        source = find_input("legalir-out-pairs-d1c")
        if source is None:
            raise FileNotFoundError("Không mount được legalir-out-pairs-d1c")
        extract_dataset_dir(source, PROJECT_DIR / "artifacts")
        LOGGER.info("Copy out-pairs-d1c → artifacts/training_pairs_d1c.jsonl")
    if "out-rankings-lce-d1c" in MOUNTS:
        source = find_input("legalir-out-rankings-lce-d1c")
        if source is None:
            raise FileNotFoundError(
                "Không mount được legalir-out-rankings-lce-d1c"
            )
        extract_dataset_dir(source, PROJECT_DIR / "artifacts")
        LOGGER.info("Copy out-rankings-lce-d1c → artifacts/")
    if "d1-v36" in MOUNTS:
        source = find_input("legalir-d1-v36-calibration")
        if source is None:
            raise FileNotFoundError("Không mount được legalir-d1-v36-calibration")
        extract_dataset_dir(source, PROJECT_DIR / "artifacts" / "d1_pool80_inputs")
    if "d1-c-v40" in MOUNTS:
        source = find_input("legalir-d1-c-v40-frozen")
        if source is None:
            raise FileNotFoundError("Không mount được legalir-d1-c-v40-frozen")
        extract_dataset_dir(source, PROJECT_DIR / "artifacts" / "d2_inputs")
    if "out-qa-generator" in MOUNTS:
        source = find_input("legalir-out-qa-generator")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-qa-generator → artifacts/models/")
        else:
            LOGGER.warning("Không mount được legalir-out-qa-generator — bắt đầu không có QA model")
    for mount_name, slug, subdir in (
        ("exp-v5f-retrieval", "legalir-exp-v5f-retrieval", "retrieval"),
        ("exp-v5f-pairs", "legalir-exp-v5f-pairs", "v5_pairs"),
        ("exp-full-bce", "legalir-exp-full-bce", "grouped_bce_v5"),
        ("exp-full-lce", "legalir-exp-full-lce", "grouped_lce_v5"),
        ("exp-d1c-lce", "legalir-exp-d1c-lce", "d1c_lce_incumbent"),
        ("exp-full-d1c", "legalir-exp-full-d1c", "grouped_lce_d1c"),
        ("exp-d1c-mini", "legalir-exp-d1c-mini", "smoke_d1c_497"),
    ):
        if mount_name not in MOUNTS:
            continue
        source = find_input(slug)
        if source is None:
            raise FileNotFoundError(f"Không mount được {slug}")
        target = PROJECT_DIR / "artifacts" / "experiments" / "d2_full_d1c_lce" / "run_kaggle"
        target.mkdir(parents=True, exist_ok=True)
        if mount_name == "exp-v5f-retrieval":
            mode = mount_readonly_dir(source, target, mount=mount_name, label=mount_name)
            LOGGER.info("%s %s → %s/%s", "Link" if mode == "symlink" else "Copy",
                        mount_name, target, subdir)
        else:
            extract_dataset_dir(source, target)
            LOGGER.info("Copy %s → %s/%s", mount_name, target, subdir)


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
    is_grouped_lce = bool(ARGS) and ARGS[0] == "train-grouped-lce"
    is_mine_d1c = bool(ARGS) and ARGS[0] == "mine-d1c"
    is_ltr = bool(ARGS) and ARGS[0] == "train-ltr"
    is_d1_mini_train = bool(ARGS) and ARGS[0] == "d1-mini-train"
    is_d1_semihard_mini = bool(ARGS) and ARGS[0] == "d1-semihard-mini"
    is_d2_grouped_mini = bool(ARGS) and ARGS[0] == "d2-grouped-mini"
    is_d1_pool80_score = bool(ARGS) and ARGS[0] == "d1-pool80-score"
    is_v5_freeze = bool(ARGS) and ARGS[0] == "v5-freeze"
    is_train_full_grouped = bool(ARGS) and ARGS[0] == "train-full-grouped"
    is_eval_frozen = bool(ARGS) and ARGS[0] == "eval-frozen"
    is_eval_full_compare = bool(ARGS) and ARGS[0] == "eval-full-compare"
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
    elif is_grouped_lce:
        command = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "train_grouped_lce.py"),
            *ARGS[1:],
        ]
    elif is_mine_d1c:
        command = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "mine_d1c.py"),
            *ARGS[1:],
        ]
    elif ARGS and ARGS[0] == "mine-d1c-stream":
        command = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "mine_d1c_stream.py"),
            *ARGS[1:],
        ]
    elif is_ltr:
        command = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "train_ltr.py"),
            *ARGS[1:],
        ]
    elif is_d1_mini_train:
        command = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "d1_local_self_mine.py"),
            "kaggle-mini",
            *ARGS[1:],
        ]
    elif is_d1_semihard_mini:
        command = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "d1_local_self_mine.py"),
            "kaggle-semi-hard-mini",
            *ARGS[1:],
        ]
    elif is_d2_grouped_mini:
        command = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "d2_grouped_objective.py"),
            *ARGS[1:],
        ]
    elif is_d1_pool80_score:
        command = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "d1_pool80_score.py"),
            *ARGS[1:],
        ]
    elif is_v5_freeze:
        command = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "v5_freeze.py"),
            *ARGS[1:],
        ]
    elif is_train_full_grouped:
        command = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "train_full_grouped.py"),
            *ARGS[1:],
        ]
    elif is_eval_frozen:
        command = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "eval_frozen.py"),
            *ARGS[1:],
        ]
    elif is_eval_full_compare:
        command = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "eval_full_compare.py"),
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
    "out-pairs-v5": ("training_pairs_v5.jsonl",),
    "out-pairs-v6": ("training_pairs_v6.jsonl",),
    "out-pairs-d1c": ("training_pairs_d1c.jsonl", "d1c_self_mining"),
    "out-candidates": ("candidates_top40.jsonl",),
    "out-reranker-v5": ("models",),
    "out-reranker-v6": ("models",),
    "out-reranker-lce-base": ("models",),
    "out-reranker-lce-d1c": ("models",),
    "d1-v36": ("d1_pool80_inputs",),
    "d1-c-v40": ("d2_inputs",),
    # out-scores không có consumer trong chain (diagnostic chạy tay) nên không
    # skip — step nào mount nó trong tương lai thì thêm lại.
    # Không skip file dump (rankings_dev_full.json): step dump diagnostic ghi
    # tươi mỗi lần chạy, file về local qua pull-output. Chỉ mount mà không đọc
    # (dead mount) mới là rác.
    # out-reranker (champion cũ): gỡ 19/09 cùng adopt v5 — không step nào mount
    # (rollback thì mount tay).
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
    "out-reranker-lce-base": "reranker-lce-base",
    "out-reranker-lce-d1c": "reranker-lce-d1c",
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


def push_dataset(name: str) -> bool:
    """Publish a fresh dataset version and return only after it is ready."""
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
        "out-reranker-lce-base": "legalir-out-reranker-lce-base",
        "out-pairs-d1c": "legalir-out-pairs-d1c",
        "out-reranker-lce-d1c": "legalir-out-reranker-lce-d1c",
        "out-rankings-lce-d1c": "legalir-out-rankings-lce-d1c",
        "out-qa-generator": "legalir-out-qa-generator",
        "out-candidates": "legalir-out-candidates",
        "out-scores": "legalir-out-scores",
        "exp-v5f-retrieval": "legalir-exp-v5f-retrieval",
        "exp-v5f-pairs": "legalir-exp-v5f-pairs",
        "exp-full-bce": "legalir-exp-full-bce",
        "exp-full-lce": "legalir-exp-full-lce",
        "exp-d1c-lce": "legalir-exp-d1c-lce",
        "exp-full-d1c": "legalir-exp-full-d1c",
    }[name]
    owner = _resolve_username()
    if not owner:
        LOGGER.warning(
            "Không suy ra được KAGGLE_USERNAME (env thiếu + list --mine rỗng) — "
            "bỏ qua push dataset"
        )
        return False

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
    elif name == "out-reranker-lce-base":
        title = "LegalIR grouped LCE base reranker"
    elif name == "out-pairs-d1c":
        sources = [
            OUTPUT_DIR / "artifacts" / "training_pairs_d1c.jsonl",
            OUTPUT_DIR / "artifacts" / "d1c_self_mining",
        ]
        sources = [source for source in sources if source.exists()]
        title = "LegalIR D1-C self-mined pairs"
    elif name == "out-reranker-lce-d1c":
        title = "LegalIR grouped LCE D1-C reranker"
    elif name == "out-rankings-lce-d1c":
        sources = [
            OUTPUT_DIR / "artifacts" / filename
            for filename in (
                "rankings_dev_full.json",
                "ltr_rerank_cross_fullv3.txt",
                "ltr_oof_orders.json",
            )
        ]
        sources = [source for source in sources if source.exists()]
        title = "LegalIR LCE D1-C rankings and LTR"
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
        sources = [s for s in sources if s.is_file()]
        title = "LegalIR candidates top-40"
    elif name == "out-scores":
        sources = [OUTPUT_DIR / "artifacts" / "reranker_scores.jsonl"]
        sources = [s for s in sources if s.is_file()]
        title = "LegalIR reranker zero-shot scores"
    elif name == "exp-v5f-retrieval":
        sources = [OUTPUT_DIR / "artifacts" / "experiments" / "d2_full_d1c_lce" / "run_kaggle" / "retrieval"]
        sources = [s for s in sources if s.exists()]
        title = "LegalIR exp V5F retrieval freeze"
    elif name == "exp-v5f-pairs":
        sources = [OUTPUT_DIR / "artifacts" / "experiments" / "d2_full_d1c_lce" / "run_kaggle" / "v5_pairs"]
        sources = [s for s in sources if s.exists()]
        title = "LegalIR exp V5F frozen pairs"
    elif name == "exp-full-bce":
        sources = [OUTPUT_DIR / "artifacts" / "experiments" / "d2_full_d1c_lce" / "run_kaggle" / "grouped_bce_v5"]
        sources = [s for s in sources if s.exists()]
        title = "LegalIR exp full grouped BCE"
    elif name == "exp-full-lce":
        sources = [OUTPUT_DIR / "artifacts" / "experiments" / "d2_full_d1c_lce" / "run_kaggle" / "grouped_lce_v5"]
        sources = [s for s in sources if s.exists()]
        title = "LegalIR exp full grouped LCE"
    elif name == "exp-d1c-lce":
        sources = [OUTPUT_DIR / "artifacts" / "experiments" / "d2_full_d1c_lce" / "run_kaggle" / "d1c_lce_incumbent"]
        sources = [s for s in sources if s.exists()]
        title = "LegalIR exp D1-C LCE pairs"
    elif name == "exp-full-d1c":
        sources = [OUTPUT_DIR / "artifacts" / "experiments" / "d2_full_d1c_lce" / "run_kaggle" / "grouped_lce_d1c"]
        sources = [s for s in sources if s.exists()]
        title = "LegalIR exp full LCE D1-C"
    else:
        return False

    if not sources and not stage_map:
        LOGGER.warning("Không có nội dung %s để push", name)
        return False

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
    if dataset_exists:
        _prev = subprocess.run(
            ["kaggle", "datasets", "status", dataset_full, "--format", "json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
        if _prev.returncode != 0:
            LOGGER.error(
                "Không đọc được version hiện tại của %s; dừng để tránh artifact stale",
                dataset_full,
            )
            return False
        try:
            previous = json_mod.loads(_prev.stdout)
            raw_version = previous.get("current_version_number")
            if raw_version is None:
                raw_version = previous.get("currentVersionNumber")
            version_before = int(raw_version)
        except (json_mod.JSONDecodeError, AttributeError, TypeError, ValueError):
            LOGGER.error("Không parse được version hiện tại của %s", dataset_full)
            return False
        if version_before < 1:
            LOGGER.error("Version hiện tại không hợp lệ cho %s", dataset_full)
            return False

    if dataset_exists:
        LOGGER.info("Push version mới cho %s", dataset_full)
        rc = run(["kaggle", "datasets", "version", "-p", str(staging), "-m", "update", "--dir-mode", "zip"])
    else:
        LOGGER.info("Tạo dataset mới %s", dataset_full)
        rc = run(["kaggle", "datasets", "create", "-p", str(staging), "--dir-mode", "zip"])

    if rc != 0:
        LOGGER.error("Push dataset %s thất bại (rc=%d)", dataset_full, rc)
        return False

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
                version = info.get("current_version_number")
                if version is None:
                    version = info.get("currentVersionNumber", 0)
                version = int(version or 0)
                if status == "ready":
                    if version > version_before:
                        LOGGER.info("Dataset %s sẵn sàng (v%d)", dataset_full, version)
                        return True
                    LOGGER.debug("Dataset %s ready nhưng v%d <= v%d — chờ tiếp", dataset_full, version, version_before)
                if status == "error":
                    if version > version_before:
                        LOGGER.error("Dataset %s xử lý thất bại (v%d)", dataset_full, version)
                        return False
                    LOGGER.debug("Dataset %s error v%d cũ — chờ version mới", dataset_full, version)
            except (json_mod.JSONDecodeError, AttributeError):
                pass
        time.sleep(15)
    LOGGER.error("Dataset %s chưa ready sau 10 phút", dataset_full)
    return False


def push_next_chain_step() -> bool:
    """Push the next distributed step; malformed metadata fails closed."""

    import json as json_mod

    raw_steps = os.environ.get("LEGALIR_CHAIN_STEPS", "")
    raw_index = os.environ.get("LEGALIR_CHAIN_INDEX", "")
    if not raw_steps and not raw_index:
        return True
    try:
        steps = json_mod.loads(raw_steps)
        index = int(raw_index)
    except (ValueError, TypeError, json_mod.JSONDecodeError):
        LOGGER.error("Chain metadata không hợp lệ; dừng handoff")
        return False
    if not isinstance(steps, list) or not all(isinstance(step, str) for step in steps):
        LOGGER.error("LEGALIR_CHAIN_STEPS phải là JSON list các tên step")
        return False
    if not 0 <= index < len(steps):
        LOGGER.error("LEGALIR_CHAIN_INDEX=%s ngoài phạm vi", index)
        return False
    if index + 1 >= len(steps):
        return True
    next_step = steps[index + 1]
    LOGGER.info("Chain: push kernel step '%s' (%d/%d)", next_step, index + 2, len(steps))
    try:
        subprocess.run(
            [
                sys.executable,
                str(PROJECT_DIR / "scripts" / "kaggle_cli.py"),
                "run",
                next_step,
                "--push-only",
            ],
            check=True,
        )
    except (subprocess.CalledProcessError, OSError) as exc:
        LOGGER.error("Chain: push kernel '%s' thất bại: %s", next_step, exc)
        return False
    return True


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


def log_working_disk(stage: str) -> None:
    """Log dung lượng filesystem của WORKING_DIR (GB) — baseline/peak disk."""
    try:
        total, used, free = shutil.disk_usage(WORKING_DIR)
        LOGGER.info("Disk %s: total=%.1fGB used=%.1fGB free=%.1fGB (dev=%s)",
                    stage, total / 1073741824.0, used / 1073741824.0,
                    free / 1073741824.0, WORKING_DIR.stat().st_dev)
    except OSError as exc:
        LOGGER.warning("Không đọc được disk usage (%s): %s", stage, exc)


def main() -> None:
    success = False
    try:
        extract_bundle()
        os.chdir(PROJECT_DIR)
        setup_layout()
        log_working_disk("sau setup layout")
        install_deps()
        log_working_disk("sau cai dependencies")
        exit_code = run_job()
        success = exit_code == 0
        log_working_disk("sau job (gan peak truoc collect)")
    except Exception:  # noqa: BLE001 — đảm bảo collect_outputs/cleanup luôn chạy
        import traceback

        traceback.print_exc()
        success = False
    try:
        collect_outputs()
        if success and PUSH_DATASETS:
            for ds in PUSH_DATASETS:
                if not push_dataset(ds):
                    LOGGER.error(
                        "Chain dừng: dataset '%s' không có version mới ready", ds
                    )
                    success = False
                    break
        if success and not push_next_chain_step():
            success = False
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
