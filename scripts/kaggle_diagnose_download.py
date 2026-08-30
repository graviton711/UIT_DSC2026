"""Chẩn đoán: vì sao `kaggle datasets download --unzip` trống trên kernel.

Chạy micro-kernel CPU (acc đích):  python scripts/kaggle_diagnose_download.py
Env: MIGRATE_SOURCE_TOKEN (hoặc alias KAGGLE_API_TOKEN_OLD) = token acc NGUỒN,
     KAGGLE_API_TOKEN (nếu có trong kernel env) không dùng tới.

In ra: CLI version, kết quả download zip thô (size + entries), thử --unzip
(count files), df /tmp — phân định gốc rễ từ 4 dữ liệu này.
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import time
import zipfile

# stderr unbuffered — log realtime trên kernel (stdout pipe bị block-buffer).
# Phải chạy TRƯỚC import kaggle_migrate (basicConfig chỉ có hiệu lực 1 lần).
logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                    format="%(asctime)s [diag] %(message)s")
LOG = logging.getLogger("diag")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kaggle_migrate as m  # noqa: E402  — tái dùng run/creds_env/resolve_user


def main() -> None:
    src_token = (os.environ.get("MIGRATE_SOURCE_TOKEN")
                 or os.environ.get("KAGGLE_API_TOKEN_OLD", ""))
    if not src_token:
        m._die("Thiếu MIGRATE_SOURCE_TOKEN/KAGGLE_API_TOKEN_OLD trong env")

    src_env = m.creds_env(None, src_token)
    src_user = m.resolve_user("src", src_env)
    if not src_user:
        m._die("Không suy ra username nguồn")
    LOG.info(f"[diag]nguồn = {src_user}")
    src_env = m.creds_env(src_user, src_token)

    result = m.run(["kaggle", "--version"], src_env)
    LOG.info(f"[diag]kaggle --version: {(result.stdout or result.stderr or '').strip()}")

    diag_dir = tempfile.mkdtemp(prefix="kaggle_diag_")
    full = f"{src_user}/legalir-data"

    zip_dir = os.path.join(diag_dir, "downloads")
    os.makedirs(zip_dir, exist_ok=True)
    started = time.time()
    result = m.run(["kaggle", "datasets", "download", full, "-p", zip_dir], src_env)
    LOG.info(f"[diag]download(thô) rc={result.returncode} sau {time.time() - started:.0f}s")
    if result.stderr:
        LOG.info(f"[diag]download stderr: {(result.stderr or '').strip()[:400]}")
    for name in sorted(os.listdir(zip_dir)):
        path = os.path.join(zip_dir, name)
        LOG.info(f"[diag]  {name}: {os.path.getsize(path) / 1024 / 1024:.1f} MB")

    zip_path = next((os.path.join(zip_dir, name) for name in os.listdir(zip_dir)
                     if name.endswith(".zip")), None)
    if zip_path:
        try:
            with zipfile.ZipFile(zip_path) as archive:
                infos = archive.infolist()
                n_files = sum(1 for info in infos if not info.is_dir())
                LOG.info(f"[diag]zip entries: total={len(infos)} (files={n_files})")
                LOG.info(f"[diag]10 entry đầu: {[info.filename for info in infos[:10]]}")
        except zipfile.BadZipFile as exc:
            LOG.info(f"[diag]KHÔNG ĐỌC ĐƯỢC ZIP: {exc}")

    unzip_dir = os.path.join(diag_dir, "unzip")
    os.makedirs(unzip_dir, exist_ok=True)
    started = time.time()
    result = m.run(["kaggle", "datasets", "download", full, "--unzip", "-p", unzip_dir],
                   src_env)
    count = sum(len(files) for _, _, files in os.walk(unzip_dir))
    LOG.info(f"[diag]--unzip rc={result.returncode} sau {time.time() - started:.0f}s "
          f"HÚT {count} files")
    if result.stderr:
        LOG.info(f"[diag]--unzip stderr: {(result.stderr or '').strip()[:400]}")

    result = m.run(["df", "-h", "/tmp"], {**os.environ, "PYTHONIOENCODING": "utf-8"})
    LOG.info(f"[diag]df /tmp:\n{(result.stdout or '')[:500]}")

    LOG.info("[diag] XONG — paste 4 dữ liệu này vào chat")


if __name__ == "__main__":
    main()
