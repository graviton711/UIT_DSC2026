# Account Migration (2026-08-26, Round 2: 20/09)

Chuyển dataset từ acc cũ (dungroi) → acc mới (snphanfghfgh) qua kernel CPU
trên Kaggle — không upload lại qua mạng nhà.

## Result (Round 1, 08-26)

4/4 slugs đầy đủ: `legalir-data`, `legalir-out-index`, `legalir-out-lexical`,
`legalir-out-reranker-micro`.

> **Trạng thái 16/09:** `legalir-out-reranker-micro` đã retired (không step nào
> mount/push); 3 slug còn lại vẫn dùng trong chain hiện tại.

## Round 2 (20/09 — acc hết GPU time, migrate để dev tiếp)

Scope mở rộng 4 → **13 slugs IR còn sống** (script `kaggle_migrate.py` đã fix:
thêm candidates, pairs-v5/v6, reranker-v5..v9, qembs, scores; titles khớp
`DATASET_TITLES`; bỏ retired/Task-2/baseline-cũ có ghi rõ): `test_migrate.py`
khóa coverage/marker/title. Round 3 (21/09, chain-e1): +6 slugs
(reranker-v10 + embed/index/pairs/reranker/candidates-e1) → **19 slugs**,
+ pairs/reranker-v10c + reranker-v10ln + reranker-vn → **23 slugs**.

Khác Round 1:
- **`KAGGLE_USERNAME` bắt buộc** nếu acc đích mới tinh (chưa có dataset nào —
  `list --mine` rỗng thì không suy username được).
- Dọn workdir **từng slug** sau push (index/lexical/candidates hàng GB, dồn tới
  cuối dễ tràn disk notebook) + timeout riêng 30' cho dataset GBs.
- Ước tính 1-3h (transfer-bound, mấy file GBs quyết định).

## Setup

1. `.env` local (acc đích) thêm token acc nguồn:
   ```
   KAGGLE_API_TOKEN=<token-acc-dich>
   KAGGLE_USERNAME=<username-acc-dich>   # bắt buộc nếu acc đích mới tinh
   MIGRATE_SOURCE_TOKEN=<token-acc-cu>
   ```
   Username 2 bên tự suy qua `datasets list --mine` (trừ acc mới tinh — xem trên).

2. Chạy:
   ```
   python scripts/kaggle_cli.py run migrate-datasets
   ```
   ~30-45 phút (Round 1). Kernel CPU — không tốn quota GPU.

3. Sau migrate: đổi `.env` sang creds acc mới → validate bằng step CPU rẻ
   (`run measure-window`) → rồi mới đốt GPU. Đừng xóa datasets acc cũ cho tới
   khi validate xanh.

## Lessons learned

- **Phải dùng `--dir-mode zip`** — thiếu cờ này, CLI tạo dataset rỗng chỉ có `.keep`
- **Verify marker file cụ thể** (vd `legalir/dev_500.json`) ngay sau unzip và
  sau khi `create + ready` — thiếu là `die` ngay
- **Slug đích chưa đầy đủ** (cả bản rác từ lần chạy hỏng) sẽ bị đè version mới
- **Thay thế toàn bộ, không skip** (quyết 21/09): migrate là clone một lần để
  làm tiếp ở acc còn GPU, src là source of truth — đích có marker cũng đè lại
  hết. Skip-if-marker chỉ tạo nghi ngờ ("data bên trong có giống nhau không?")
  mà không tiết kiệm gì đáng kể. Hệ quả: file chỉ có ở đích sẽ MẤT — cần giữ
  gì thì merge vào src trước.
- **Credentials plaintext** trong kernel private (.env nhúng qua ENV_VARS) —
  đừng public kernel. Multi-account là vùng xám ToS Kaggle
