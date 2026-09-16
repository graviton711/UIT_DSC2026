# Account Migration (2026-08-26)

Chuyển dataset từ acc cũ (dungroi) → acc mới (snphanfghfgh) qua kernel CPU
trên Kaggle — không upload lại qua mạng nhà.

## Result

4/4 slugs đầy đủ: `legalir-data`, `legalir-out-index`, `legalir-out-lexical`,
`legalir-out-reranker-micro`.

> **Trạng thái 16/09:** `legalir-out-reranker-micro` đã retired (không step nào
> mount/push); 3 slug còn lại vẫn dùng trong chain hiện tại.

## Setup

1. `.env` local (acc đích) thêm token acc nguồn:
   ```
   KAGGLE_API_TOKEN=<token-acc-dich>
   MIGRATE_SOURCE_TOKEN=<token-acc-cu>
   ```
   Username 2 bên tự suy qua `datasets list --mine`.

2. Chạy:
   ```
   python scripts/kaggle_cli.py run migrate-datasets
   ```
   ~30-45 phút. Kernel CPU — không tốn quota GPU.

## Lessons learned

- **Phải dùng `--dir-mode zip`** — thiếu cờ này, CLI tạo dataset rỗng chỉ có `.keep`
- **Verify marker file cụ thể** (vd `legalir/dev_500.json`) ngay sau unzip và
  sau khi `create + ready` — thiếu là `die` ngay
- **Slug đích chưa đầy đủ** (cả bản rác từ lần chạy hỏng) sẽ bị đè version mới
- **Idempotent** — slug đã đầy đủ thì bỏ qua
- **Credentials plaintext** trong kernel private (.env nhúng qua ENV_VARS) —
  đừng public kernel. Multi-account là vùng xám ToS Kaggle
