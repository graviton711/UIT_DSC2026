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
    if "out-pairs-v3" in MOUNTS:
        source = find_input("legalir-out-pairs-v3")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-pairs-v3 → artifacts/training_pairs_v3.jsonl")
        else:
            LOGGER.warning("Không mount được legalir-out-pairs-v3 — thiếu training pairs v3")
    if "out-pairs-hybrid" in MOUNTS:
        source = find_input("legalir-out-pairs-hybrid")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-pairs-hybrid → artifacts/training_pairs_v3.jsonl")
        else:
            LOGGER.warning("Không mount được legalir-out-pairs-hybrid — thiếu stage-aware pairs")
    if "out-pairs-v2" in MOUNTS:
        source = find_input("legalir-out-pairs-v2")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-pairs-v2 → artifacts/training_pairs_v3.jsonl")
        else:
            LOGGER.warning("Không mount được legalir-out-pairs-v2 — thiếu reranker-mined pairs")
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
    if "out-reranker-micro-hybrid" in MOUNTS:
        source = find_input("legalir-out-reranker-micro-hybrid")
        if source is not None:
            extract_dataset_dir(source, PROJECT_DIR / "artifacts")
            LOGGER.info("Copy out-reranker-micro-hybrid → artifacts/models/")
        else:
            LOGGER.warning("Không mount được legalir-out-reranker-micro-hybrid — bắt đầu không có model micro-hybrid")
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
        # Nếu image bump 5.x (mất group_by_length) → crash sớm, pin lại là xong.
        "transformers",
        "datasets",
        "faiss-cpu",
        "sentence-transformers",
        "lightgbm",
        "kaggle>=2.2",
    ]
    if run([sys.executable, "-m", "pip", "install", "-q", "-e", ".[core]", *packages]) != 0:
        raise RuntimeError("pip install thất bại")
    # Fingerprint env — pip -q không lộ version, cần để truy khi kết quả lệch.
    run([sys.executable, "-c",
         ("import torch,transformers,accelerate,peft;"
          "print('ENV', torch.__version__, transformers.__version__, "
          "accelerate.__version__, peft.__version__)")])


def run_job() -> int:
    # Train steps chạy qua `accelerate launch` để dùng cả 2× T4 của kernel
    # (plain `python -m` chỉ thấy cuda:0). Accelerate tự detect số GPU và chỉ
    # launch 1 process nếu máy có 1 GPU. Các steps khác (evaluate/predict/
    # audit) vẫn single-process — chạy DDP sẽ nhân đôi công việc vô ích.
    is_migrate = bool(ARGS) and ARGS[0] == "migrate-datasets"
    is_ltr = bool(ARGS) and ARGS[0] == "train-ltr"
    is_ltr_tune = bool(ARGS) and ARGS[0] == "tune-ltr"
    is_ens_check = bool(ARGS) and ARGS[0] == "check-ensemble-oof"
    is_eval_candidates = bool(ARGS) and ARGS[0] == "eval-candidates-dev"
    is_retrieve_candidates = bool(ARGS) and ARGS[0] == "retrieve-candidates"
    is_score_zeroshot = bool(ARGS) and ARGS[0] == "score-zeroshot"
    is_mine_pairs = bool(ARGS) and ARGS[0] == "mine-pairs"
    is_training = bool(ARGS) and ARGS[0] == "train-transformer"
    if is_migrate:
        # Migration datasets giữa accounts — script độc lập đọc env
        # (KAGGLE_* = acc đích, MIGRATE_SOURCE_* = acc nguồn từ .env).
        command = [sys.executable, str(PROJECT_DIR / "scripts" / "kaggle_migrate.py")]
    elif is_ltr:
        # LTR combiner — train LightGBM OOF trên rankings dump (CPU).
        command = [sys.executable, str(PROJECT_DIR / "scripts" / "train_ltr.py")]
    elif is_ltr_tune:
        # Tune LTR one-shot — args sau tên step truyền thẳng cho script
        # (khác train-ltr nuốt args; giữ nguyên train-ltr, không đụng).
        command = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "tune_ltr.py"),
            *ARGS[1:],
        ]
    elif is_ens_check:
        # Check ensemble — script độc lập, args truyền thẳng như tune.
        command = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "check_ensemble_oof.py"),
            *ARGS[1:],
        ]
    elif is_eval_candidates:
        # Đo candidate recall dev 500 (sparse + hybrid cùng process) — script
        # độc lập; args sau tên step truyền thẳng cho script.
        command = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "eval_candidates_dev.py"),
            *ARGS[1:],
        ]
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
    elif is_mine_pairs:
        # Mine pairs từ candidates + scores — CPU script độc lập.
        command = [
            sys.executable,
            str(PROJECT_DIR / "scripts" / "mine_pairs.py"),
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
    "out-index": ("dense_cache", "index"),
    "out-lexical": ("dense_cache",),
    "out-pairs-v3": ("training_pairs_v3.jsonl",),
    "out-pairs-hybrid": ("training_pairs_v3.jsonl",),
    "out-pairs-v2": ("training_pairs_v3.jsonl",),
    "out-candidates": ("candidates_top40.jsonl",),
    "out-scores": ("reranker_scores.jsonl",),
    # out-rankings KHÔNG skip (fix 14/09): dump + oof + booster chỉ ~6MB mà là
    # content thiết yếu — skip khiến step nào mount nó (train-ltr/tune) push
    # version mới LÀM RƠI dump/oof (version replace, không merge). Mọi step
    # mount out-rankings đều pass-through full content + products của mình.
    "out-reranker": ("models/reranker-lora",),
    "out-reranker-micro": ("models/reranker-lora-micro",),
    "out-reranker-micro-hybrid": ("models/reranker-lora-micro-hybrid",),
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


def push_dataset(name: str) -> None:
    """Push sản phẩm task này lên Kaggle dataset (dùng credentials .env)."""
    import json as json_mod

    slug = {
        "out-index": "legalir-out-index",
        "out-lexical": "legalir-out-lexical",
        "out-pairs-v3": "legalir-out-pairs-v3",
        "out-pairs-hybrid": "legalir-out-pairs-hybrid",
        "out-pairs-v2": "legalir-out-pairs-v2",
        "out-rankings": "legalir-out-rankings",
        "out-reranker": "legalir-out-reranker",
        "out-reranker-micro": "legalir-out-reranker-micro",
        "out-reranker-micro-hybrid": "legalir-out-reranker-micro-hybrid",
        "out-qa-generator": "legalir-out-qa-generator",
        "out-candidates": "legalir-out-candidates",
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

    # Xác định nội dung cần push
    if name == "out-index":
        sources = [OUTPUT_DIR / "artifacts" / d for d in ("dense_cache", "index")]
        sources = [s for s in sources if s.is_dir()]
        title = "LegalIR out-index (vector db)"
    elif name == "out-rankings":
        # rankings_dev_full.json (dump champion) + booster LTR — push những
        # file nào đang tồn tại. Gate-1 eval push dump (booster chưa có);
        # train-ltr push booster fullv3 (production.yaml ltr.save_model).
        # train-ltr-tune push thêm tune report/params + fold models ensemble.
        # Backup booster/dump cũ chỉ sống trong version history Kaggle.
        sources = [
            OUTPUT_DIR / "artifacts" / f
            for f in (
                "rankings_dev_full.json",
                "ltr_rerank_cross_fullv3.txt",
                "ltr_oof_orders.json",
                "ltr_tune_report.json",
                "ltr_tune_best.json",
                "ltr_ensemble_fullv3",
            )
        ]
        sources = [s for s in sources if s.is_file() or s.is_dir()]
        title = "LegalIR out-rankings"
    elif name == "out-pairs-v3":
        sources = [OUTPUT_DIR / "artifacts" / "training_pairs_v3.jsonl"]
        sources = [s for s in sources if s.is_file()]
        title = "LegalIR reranker training pairs v3"
    elif name == "out-pairs-hybrid":
        sources = [OUTPUT_DIR / "artifacts" / "training_pairs_v3.jsonl"]
        sources = [s for s in sources if s.is_file()]
        # Kaggle giới hạn title 6-50 ký tự (vụ fail 13/09: 63 ký tự).
        title = "LegalIR pairs (hybrid candidates)"
    elif name == "out-pairs-v2":
        sources = [OUTPUT_DIR / "artifacts" / "training_pairs_v3.jsonl"]
        sources = [s for s in sources if s.is_file()]
        title = "LegalIR reranker-mined pairs v2"
    elif name == "out-reranker" or name == "out-reranker-micro" or name == "out-reranker-micro-hybrid":
        # Keep the dataset layout `models/reranker-lora/...`; mounting it into
        # PROJECT_DIR/artifacts restores the CLI path
        # `artifacts/models/reranker-lora` used by predict-ir-rerank.
        sources = [OUTPUT_DIR / "artifacts" / "models"]
        sources = [s for s in sources if s.is_dir()]
        # Title RIÊNG mỗi loại (fix 14/09 — trước đây 5 slugs chung 1 title,
        # nhìn UI không phân biệt được). Giữ ≤50 ký tự (guard Kaggle).
        title = {
            "out-reranker": "LegalIR reranker full-v3 (LoRA)",
            "out-reranker-micro": "LegalIR reranker micro sparse (LoRA)",
            "out-reranker-micro-hybrid": "LegalIR reranker micro hybrid (LoRA)",
        }[name]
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
