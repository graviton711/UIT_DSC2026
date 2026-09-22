"""Đồng bộ LegalIR datasets từ Kaggle account NGUỒN sang account ĐÍCH — server-side.

Chạy 1 LẦN trong Kaggle Notebook (acc ĐÍCH, CPU, Internet ON, không tốn quota GPU):

    %%writefile kaggle_migrate.py
    <nội dung file này>
    !python kaggle_migrate.py

Env cần thiết (set trong notebook cell trước khi chạy):
    KAGGLE_API_TOKEN        = token acc ĐÍCH (username tự suy qua datasets list --mine)
    KAGGLE_USERNAME         = username acc ĐÍCH (BẮT BUỘC nếu acc đích mới tinh
                              chưa có dataset nào — `list --mine` rỗng thì không
                              suy ra được username)
    MIGRATE_SOURCE_TOKEN    = token acc NGUỒN (alias: KAGGLE_API_TOKEN_OLD)

Mỗi slug: download từ nguồn (--unzip) -> `datasets create`/`version` dưới đích
-> poll status. LUÔN thay thế toàn bộ (kể cả đích đã có marker) — migrate là
clone một lần để làm tiếp ở acc còn GPU, src là source of truth duy nhất;
check "đã có thì bỏ qua" chỉ tạo nghi ngờ mà không tiết kiệm được gì đáng kể.
Hệ quả: file chỉ có ở đích (không có ở nguồn) sẽ MẤT sau version push —
cần giữ gì thì merge vào src trước khi migrate.

Phạm vi (20/09): toàn bộ dataset IR còn sống. BỎ QUA có chủ ý:
  - retired (v2/hybrid/v4/micro/listnet/lambda/st-bce — xem RETIRED_DATASETS
    trong tests/test_no_orphans.py),
  - out-pairs-v3 + out-reranker (baseline cũ, diagnostic — rollback bằng git+train lại),
  - out-qa-generator (Task 2, track khác).
Test khóa coverage: tests/test_migrate.py::test_slugs_cover_live_datasets.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

# stderr unbuffered — log realtime trên kernel (stdout pipe bị block-buffer).
logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                    format="%(asctime)s [migrate] %(message)s")
LOG = logging.getLogger("migrate")

SLUGS: list[tuple[str, str]] = [
    ("legalir-data", "LegalIR data"),
    ("legalir-out-index", "LegalIR out-index (dense)"),
    ("legalir-out-lexical", "LegalIR lexical cache"),
    ("legalir-out-candidates", "LegalIR candidates top-40"),
    ("legalir-out-pairs-v5", "LegalIR pairs v5 (inference-window)"),
    ("legalir-out-pairs-v6", "LegalIR pairs v6 (full-neg)"),
    ("legalir-out-reranker-v5", "LegalIR reranker v5 (LoRA)"),
    ("legalir-out-reranker-v6", "LegalIR reranker v6 (LoRA)"),
    ("legalir-out-reranker-v7", "LegalIR reranker v7 (LoRA)"),
    ("legalir-out-reranker-v8", "LegalIR reranker v8 (LoRA)"),
    ("legalir-out-reranker-v9", "LegalIR reranker v9 (LoRA)"),
    ("legalir-out-reranker-v10", "LegalIR reranker v10 (LoRA)"),
    ("legalir-out-reranker-vn", "LegalIR reranker vn (LoRA)"),
    ("legalir-out-reranker-v10ln", "LegalIR reranker v10ln (LoRA)"),
    ("legalir-out-pairs-v10c", "LegalIR pairs v10c (blockers)"),
    ("legalir-out-reranker-v10c", "LegalIR reranker v10c (LoRA)"),
    ("legalir-out-embed-e1", "LegalIR embedder e1 (merged)"),
    ("legalir-out-index-e1", "LegalIR out-index e1 (dense)"),
    ("legalir-out-pairs-e1", "LegalIR pairs e1 (new window)"),
    ("legalir-out-reranker-e1", "LegalIR reranker e1 (LoRA)"),
    ("legalir-out-candidates-e1", "LegalIR candidates e1 top-40"),
    ("legalir-out-qembs", "LegalIR query embeddings (train)"),
    ("legalir-out-scores", "LegalIR reranker zero-shot scores"),
]
# Titles khớp DATASET_TITLES trong scripts/kaggle_cli.py (đổi 1 nơi thì đổi cả 2).

WAIT_TIMEOUT_MIN = 15
# Dataset GBs (index/lexical/candidates) download + xử lý lâu — timeout riêng,
# nếu không poll vội vàng die oan giữa chừng.
BIG_TIMEOUT_MIN = {
    "legalir-out-index": 30,
    "legalir-out-lexical": 30,
    "legalir-out-candidates": 30,
}

# File đặc trưng của từng dataset — verify nội dung thật (không chỉ đếm files,
# vì dataset rác luôn mang theo .keep). Skip chỉ khi marker tồn tại ở acc đích.
# Marker phải khớp layout staging của push_dataset() (non-adapter: root theo
# basename; adapter: models/<adapter>/...) — sai là die rõ ở bước unzip.
MARKER: dict[str, str] = {
    "legalir-data": "legalir/dev_500.json",
    "legalir-out-index": "dense_cache/dense_",
    "legalir-out-lexical": "lexical_",
    "legalir-out-candidates": "candidates_top40.jsonl",
    "legalir-out-pairs-v5": "training_pairs_v5.jsonl",
    "legalir-out-pairs-v6": "training_pairs_v6.jsonl",
    "legalir-out-reranker-v5": "reranker-v5/adapter",
    "legalir-out-reranker-v6": "reranker-v6/adapter",
    "legalir-out-reranker-v7": "reranker-v7/adapter",
    "legalir-out-reranker-v8": "reranker-v8/adapter",
    "legalir-out-reranker-v9": "reranker-v9/adapter",
    "legalir-out-reranker-v10": "reranker-v10/adapter",
    "legalir-out-reranker-vn": "reranker-vn/adapter",
    "legalir-out-reranker-v10ln": "reranker-v10ln/adapter",
    "legalir-out-pairs-v10c": "training_pairs_v10c.jsonl",
    "legalir-out-reranker-v10c": "reranker-v10c/adapter",
    "legalir-out-embed-e1": "model.safetensors",
    "legalir-out-index-e1": "dense_cache/dense_",
    "legalir-out-pairs-e1": "training_pairs_e1.jsonl",
    "legalir-out-reranker-e1": "reranker-e1/adapter",
    "legalir-out-candidates-e1": "candidates_top40_e1.jsonl",
    "legalir-out-qembs": "qembs_train.npz",
    "legalir-out-scores": "reranker_scores.jsonl",
}

# Env TRẮNG cho subprocess kaggle CLI — CHỈ giữ biến hệ thống, tuyệt đối không
# kế thừa KAGGLE_* của process (trên kernel acc đích, KAGGLE_API_TOKEN = token
# đích; nếu CLI bản mới đọc biến nào chưa ghi đè thì auth nhầm account — lỗi
# "Nguồn và đích trùng nhau" lần chạy đầu).
_ENV_KEEP_PREFIX = ("LD_",)
_ENV_KEEP = frozenset({
    "PATH", "HOME", "LANG", "LC_ALL", "SYSTEMROOT", "COMSPEC",
    "TMPDIR", "TEMP", "TMP", "WINDIR",
})


def _die(message: str) -> None:
    LOG.error("LỖI: %s", message)
    sys.exit(1)


def run(cmd: list[str], env: dict[str, str], cwd: str | None = None) -> subprocess.CompletedProcess[str]:
    env = {**env, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    return subprocess.run(cmd, env=env, cwd=cwd, text=True, encoding="utf-8",
                          errors="replace", capture_output=True, check=False)


def creds_env(user: str | None, token: str) -> dict[str, str]:
    base = {key: value for key, value in os.environ.items()
            if key in _ENV_KEEP or any(key.startswith(p) for p in _ENV_KEEP_PREFIX)}
    if user:
        base["KAGGLE_USERNAME"] = user
    # Set cả KAGGLE_KEY lẫn KAGGLE_API_TOKEN — CLI cũ nhận KEY, CLI mới nhận TOKEN.
    base["KAGGLE_KEY"] = token
    base["KAGGLE_API_TOKEN"] = token
    return base


def resolve_user(label: str, env: dict[str, str]) -> str:
    """Username từ env, fallback `kaggle datasets list --mine` (ref = user/slug).

    Log ref đầu tiên mỗi lần probe — nếu auth nhầm account sẽ thấy ngay."""
    user = env.get("KAGGLE_USERNAME", "")
    if user:
        LOG.info(f"[migrate]{label}: username từ env = {user}")
        return user
    result = run(["kaggle", "datasets", "list", "--mine", "--format", "json"], env)
    probe = ""
    if result.returncode == 0 and result.stdout.strip():
        try:
            items = json.loads(result.stdout)
        except ValueError:
            items = []
        if isinstance(items, dict):
            items = items.get("results") or []
        for item in items or []:
            ref = item.get("ref") if isinstance(item, dict) else None
            if isinstance(ref, str) and "/" in ref:
                probe = ref
                break
    LOG.info(f"[migrate]{label} probe -> rc={result.returncode} first={probe!r}")
    return probe.split("/", 1)[0] if "/" in probe else ""


def dataset_status(env: dict[str, str], full: str) -> str | None:
    result = run(["kaggle", "datasets", "status", full, "--format", "json"], env)
    if result.returncode != 0:
        return None
    try:
        payload = json.loads(result.stdout or "{}")
    except ValueError:
        return None
    status = payload.get("status")
    return status if isinstance(status, str) else None


def listing(env: dict[str, str], full: str) -> list[dict]:
    """Page 1 của `datasets files` (sorted theo tên — marker của mọi slug nằm
    trong page đầu vì bắt đầu bằng legalir/dense_cache/lexical/models)."""
    result = run(["kaggle", "datasets", "files", full, "--format", "json"], env)
    if result.returncode != 0 or not result.stdout.strip():
        return []
    text = result.stdout
    start = text.find("[")
    if start < 0:
        return []
    try:
        items = json.loads(text[start:])
    except ValueError:
        return []
    if isinstance(items, dict):
        return items.get("results") or []
    return items


def has_marker(items: list[dict], marker: str) -> bool:
    """Chỉ coi là đủ khi tên khớp VÀ file không rỗng (dataset rác có file 0 byte)."""
    for item in items:
        if marker in (item.get("name") or "") and int(item.get("size") or 0) > 0:
            return True
    return False


def walk_marker(root: str, marker: str) -> bool:
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            if marker in os.path.join(dirpath, name).replace("\\", "/"):
                return True
    return False


def wait_marker(env: dict[str, str], full: str, marker: str,
                retries: int = 5, interval: int = 30) -> bool:
    """Poll listing tới khi marker xuất hiện.

    File index của Kaggle cập nhật CHẬM hơn status `ready` (bằng chứng:
    dataset đầy đủ chỉ xuất hiện sau ~1 lần chờ) — không kết luận THIẾU
    ngay sau ready.
    """
    for attempt in range(1, retries + 1):
        if has_marker(listing(env, full), marker):
            LOG.info(f"[migrate]{full}: thấy marker ở lần chờ {attempt}/{retries}")
            return True
        if attempt < retries:
            LOG.info(f"[migrate]{full}: chưa thấy marker (lần {attempt}/{retries}) — "
                  f"chờ {interval}s")
            time.sleep(interval)
    return False


def migrate_one(slug: str, title: str, src: dict[str, str], dst: dict[str, str],
                dst_user: str, workdir: str) -> None:
    full_dst = f"{dst_user}/{slug}"
    marker = MARKER[slug]
    # KHÔNG skip khi đích đã có marker — luôn thay thế toàn bộ bằng nội dung
    # nguồn (xem docstring). Chỉ log để operator biết đây là create hay version.
    exists = dataset_status(dst, full_dst) is not None
    LOG.info(f"[migrate]{slug}: thay thế toàn bộ từ nguồn "
             f"({'version' if exists else 'create mới'})")

    target_dir = os.path.join(workdir, slug)
    shutil.rmtree(target_dir, ignore_errors=True)
    os.makedirs(target_dir, exist_ok=True)

    LOG.info(f"[migrate]{slug}: download zip thô + tự unzip...")
    zip_dir = os.path.join(workdir, slug + "_zip")
    shutil.rmtree(zip_dir, ignore_errors=True)
    os.makedirs(zip_dir, exist_ok=True)
    result = run(["kaggle", "datasets", "download", f"{src['KAGGLE_USERNAME']}/{slug}",
                  "-p", zip_dir], src)
    if result.returncode != 0:
        _die(f"download {slug} thất bại: {(result.stderr or result.stdout or '').strip()[:500]}")
    zip_path = None
    for name in os.listdir(zip_dir):
        if name.endswith(".zip"):
            zip_path = os.path.join(zip_dir, name)
            break
    if zip_path is None:
        _die(f"{slug}: kaggle CLI không tải được file zip về {zip_dir} "
             f"(nội dung: {os.listdir(zip_dir)})")
    zip_size = os.path.getsize(zip_path) / 1024 / 1024
    try:
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(target_dir)
    except zipfile.BadZipFile as exc:
        _die(f"{slug}: zip hỏng ({zip_size:.1f} MB): {exc}")
    os.remove(zip_path)

    local_count = sum(len(files) for _, _, files in os.walk(target_dir))
    local_ok = walk_marker(target_dir, marker)
    LOG.info(f"[migrate]{slug}: zip={zip_size:.1f} MB, unzip -> {local_count} files, "
          f"marker={'CÓ' if local_ok else 'THIẾU'}")
    if not local_ok:
        _die(f"{slug}: unzip thiếu nội dung (marker '{marker}' không có trong {target_dir})")

    # Staging giống push_dataset()/cmd_push_dataset(): .keep + metadata.
    with open(os.path.join(target_dir, ".keep"), "w", encoding="utf-8") as handle:
        handle.write("keep")
    with open(os.path.join(target_dir, "dataset-metadata.json"), "w", encoding="utf-8") as handle:
        json.dump({
            "title": title,
            "id": full_dst,
            "licenses": [{"name": "unknown"}],
        }, handle)

    LOG.info(f"[migrate]{slug}: đẩy lên acc đích...")
    if not exists:
        result = run(["kaggle", "datasets", "create", "-p", target_dir,
                      "--dir-mode", "zip"], dst, cwd=target_dir)
    else:
        result = run(["kaggle", "datasets", "version", "-p", target_dir,
                      "-m", "update", "--dir-mode", "zip"], dst, cwd=target_dir)
    if result.returncode != 0:
        _die(f"push {slug} thất bại: {(result.stderr or result.stdout or '').strip()[:500]}")

    started = time.monotonic()
    timeout_min = BIG_TIMEOUT_MIN.get(slug, WAIT_TIMEOUT_MIN)
    while True:
        time.sleep(20)
        status = dataset_status(dst, full_dst)
        elapsed = int(time.monotonic() - started)
        LOG.info(f"[migrate]{slug}: status={status} ({elapsed}s)")
        if status == "ready":
            server_ok = wait_marker(dst, full_dst, marker)
            LOG.info(f"[migrate]{slug}: server marker={'CÓ' if server_ok else 'THIẾU'}")
            if not server_ok:
                _die(f"{slug}: ready nhưng marker '{marker}' không thấy sau 5 lần chờ")
            LOG.info(f"[migrate]{slug}: XONG")
            # Dọn staging từng slug ngay (index/lexical/candidates hàng GB —
            # để dồn tới cuối dễ tràn disk notebook).
            shutil.rmtree(target_dir, ignore_errors=True)
            shutil.rmtree(zip_dir, ignore_errors=True)
            return
        if status == "error":
            _die(f"{slug}: Kaggle xử lý dataset thất bại")
        if elapsed > timeout_min * 60:
            _die(f"{slug}: chưa ready sau {timeout_min} phút")


def main() -> None:
    src_token = (os.environ.get("MIGRATE_SOURCE_TOKEN")
                 or os.environ.get("KAGGLE_API_TOKEN_OLD", ""))
    dst_token = (os.environ.get("KAGGLE_API_TOKEN")
                 or os.environ.get("KAGGLE_KEY", ""))
    if not src_token:
        _die("Thiếu MIGRATE_SOURCE_TOKEN (token acc nguồn) trong env")
    if not dst_token:
        _die("Thiếu KAGGLE_API_TOKEN (token acc đích) trong env")

    src_user = resolve_user("src", creds_env(None, src_token))
    dst_user = resolve_user("dst", creds_env(None, dst_token))
    if not src_user or not dst_user:
        _die(
            "Không suy ra username từ token — account cần ít nhất 1 dataset "
            f"(src_user={src_user!r}, dst_user={dst_user!r}). Acc mới tinh chưa "
            "có dataset nào thì set thêm KAGGLE_USERNAME=<username acc đích> "
            "trong notebook cell."
        )
    if src_user == dst_user:
        _die(f"Nguồn và đích trùng nhau ({dst_user}) — không có gì để migrate")
    LOG.info(f"[migrate]Nguồn: {src_user} -> Đích: {dst_user}")

    src = creds_env(src_user, src_token)
    dst = creds_env(dst_user, dst_token)
    workdir = tempfile.mkdtemp(prefix="kaggle_migrate_")
    try:
        for slug, title in SLUGS:
            migrate_one(slug, title, src, dst, dst_user, workdir)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    print("[migrate] HOÀN TẤT — acc đích đã self-contained")


if __name__ == "__main__":
    main()
