# LegalIR clean retrain audit — 2026-09-16

## Mục tiêu

Chạy lại toàn bộ production chain từ input organizer đã khóa, thu đủ artifact
để audit. Đây là một phép **reproduction** của code/config hiện tại, không phải
cam kết tái tạo leaderboard 0.9343: pairs/corpus của champion 02/09 đã drift và
không còn artifact gốc để tái lập bit-for-bit.

## Code và config

- Branch/commit trước run: `main` / `aaf5834ee8572b4c9ab641a8115d2421ec6ad842`.
- Working tree đang có hardening auto-chain chưa commit; phải lưu `git diff`
  cùng manifest khi bắt đầu run.
- Config duy nhất: `configs/production.yaml`.
- Seed: `2026`.
- Reranker production: `max_steps=2351`, khoảng 1 epoch.
- Không dùng controller/config 3 epoch từ branch `minhphu`.

## Data fingerprint local

Tree hash được tính trên danh sách ổn định
`relative_path<TAB>size<TAB>sha256(file)`, rồi SHA-256 toàn danh sách.

| Scope | Files | Bytes | Tree SHA-256 |
|---|---:|---:|---|
| `data/` | 17,071 | 996,565,024 | `96d6dccb8cf1a046117dc3de5edeff2641a5264590ea4b5f7d67ef222f04cc4f` |
| `data/legalir/` | 8,536 | 491,606,246 | `e76af1408efb38388716a55d67a56df49c1874143e9aa1b9ab401d0255703f5e` |
| `data/legalir/selected_contexts/` | 8,532 | 488,693,666 | `cb5f3ee5da970227a3e683c4549cee6c8466bc8d215b9a6c1ffffd8561dbd283` |
| `data/legalqa/` | 8,534 | 504,958,180 | `fa1d1b48ad7f62d86f62f48713e835e89db2d4664e92f160dabc07a4c154183b` |

Khi push `legalir-data`, ghi lại Kaggle dataset version mới và xác nhận nội
dung tương ứng tree hash `data/` ở trên. Không suy ra hash từ tên cache.

## Ba submission lịch sử được giữ nguyên

Điểm dưới đây là số người dùng báo từ leaderboard; checksum là bằng chứng local.

| Raw output | Public Recall | Train | Submission SHA-256 | Adapter SHA-256 |
|---|---:|---:|---|---|
| `kaggle/output/20260909-082233` | 0.9228 | 2351 steps / 0.9996 epoch | `66520a1c21df5b851b1767352b6dfc270763b04098ef292f8495bdfbd3358f11` | `9bc7aa7fe7a953bf86a6d7f6694ddcc43afa2e76c81d04674aec9303d935b5bc` |
| `kaggle/output/20260910-080441` | 0.9248 | 2351 steps / 0.9996 epoch | `af0fd6e9cee7730068f142b1fcc4245c1cabad974e1c7336cae239c9691df943` | `35cda3c5eb9f38737aaceeb9820645234f8b41c55b9bddcef445ba7e909fa8bf` |
| `kaggle/output/20260911-214919` | 0.9223 | 7056 steps / 3 epochs | `5334644433d337ef2ad52d63c211788025921a22cbd5c3bc1ace882b4101416` | `12afa4ee09f66dc3a3fa8326b92e9aabdfc25c47e1fc5e77e226bf79dd775075` |

Hai adapter 2351-step có checksum khác nhau, nên không được coi là hai lần chạy
bit-identical chỉ vì cùng số step. Cần đối chiếu data/pairs version và environment
trước khi quy nguyên nhân cho stochasticity.

## Trạng thái nhiễm trước cleanup

- Latest `legalir-out-reranker` quan sát từ Kaggle input chứa
  `checkpoint-6800` và `checkpoint-7056`: artifact 3 epoch, không phải production.
- `legalir-out-rankings` đi cùng run đó phải xem là nhiễm downstream.
- `artifacts/` local là vùng latest-wins do `pull-output`; không phải kho audit.
- `kaggle/dataset-stage/` chỉ là staging có thể tái tạo, không phải nguồn sự thật.

## Cleanup local

- Giữ nguyên `data/`, `submissions/`, mọi raw directory trong `kaggle/output/`
  và đặc biệt ba run ở bảng trên.
- Chuyển `artifacts/` hiện tại vào
  `kaggle/quarantine/20260916-pre-retrain/artifacts/` để tránh push tay nhầm
  model/index/rankings cũ. Có thể phục hồi bằng cách chuyển ngược lại.
- Xóa `kaggle/dataset-stage/`; lệnh `push-dataset` luôn dựng staging mới.
- Xóa `kaggle/kernel/`; controller luôn sinh lại script/metadata trước khi push.
- Không xóa hoặc sửa version dataset remote trong cleanup này.

## Contract cho clean run

- Baseline trung thực: pipeline hiện tại trên đúng data hash đã khóa; kỳ vọng
  lịch sử gần 0.9307, không lấy 0.9343 làm điều kiện pass bắt buộc.
- Một biến thay đổi: không có; đây là reproduction run.
- Gate: full-dev pre-LTR, LTR OOF 5-fold full-dev, paired rescued/lost và
  submission hợp lệ 3–5 unique IDs/câu.
- Stop: bất kỳ handoff nào không sinh version dataset **mới** ở trạng thái
  `ready`, hoặc trainer vượt `global_step=2351`.
- Sau mỗi step ghi dataset slug/version, file manifest SHA-256, runtime, GPU,
  package/model versions và kernel version.
- Verdict sau leaderboard: `ADOPT` chỉ khi provenance đầy đủ và gate nội bộ
  không regression; kết quả thấp hơn 0.9343 không tự động chứng minh code sai.
