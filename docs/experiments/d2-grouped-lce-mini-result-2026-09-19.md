# D2 grouped LCE mini — result and independent audit

## Kết luận

Kaggle kernel `minhphune/legalir-runner` version 42 hoàn tất D2 và output đã
được pull về
`artifacts/challengers/d2-grouped-lce-20260918-grouped-objective-mini/`.
Audit local tái tính metric từ hai scored manifest, kiểm tra pair/checkpoint và
xác minh toàn bộ hash gốc. Kết quả **PASS** và verdict đã đăng ký là
**`PROMOTE`**.

Phạm vi của verdict là **promote LCE tau=1.0 sang full experiment**. Đây không
phải `ADOPT` production: population 256 query đã được định nghĩa là shadow
smoke-only, và confidence interval hậu kiểm vẫn chứa 0.

## Provenance và integrity

- Kernel thành công: version 42; version 41 trước đó dừng trước trainer do
  validator gán nhầm `retrieval_blend` cho candidate manifest. Bản sửa chỉ kiểm
  field này ở scored manifest và production config.
- Code base: `main` bắt đầu tại
  `aaf5834ee8572b4c9ab641a8115d2421ec6ad842`; Kaggle bundle không chứa `.git`
  nên `code_commit=unavailable-in-kaggle-bundle`.
- Working-tree source fingerprint:
  `c53eaac5523f96f10bf61d89f366893ae2891289e64638de41e72f1ad20cd47b`;
  audit local tính lại và khớp.
- Frozen pair SHA256:
  `d8b8bd6db6fef9575a31dc6e9d7c03d500e85fd16361b2fff2acf8e41be883ab`.
- Frozen shadow candidate SHA256:
  `80d8326cbb1b2920e68aefcfd22d03c32a563ef0f2cb60370f690729e461e551`.
- Original bundle có 42 file được khai báo trong `hashes.json`; 42/42 khớp cả
  byte count và SHA256. `hashes.json` và `audit_report.json` là metadata ngoài
  tập 42 file đó.
- Raw pull và bản unpack cùng có 43 file gốc / 504.111.817 bytes; SHA256 của
  `hashes.json` ở hai nơi cùng là
  `44354b939fbd72b979a2efc437003d437bbf89b3f672ef7785c193353611a430`.
- 497 group / 2.982 pair; mỗi group đúng 1 positive + 5 negative, document
  unique và không có group lỗi.
- Hai adapter safetensors đều load được, mỗi file có 148 tensors; root adapter
  byte-identical với checkpoint-249 tương ứng.
- Cả hai arm cùng initialization, group/slot order, padding group và batch
  regime; mỗi arm thấy đủ 497 real groups và chạy đúng 249 optimizer steps.
- Snapshot `configs/production.yaml` khớp config local; production model,
  pointer, submission và production chain không bị thay đổi.

Môi trường Kaggle: Python 3.12.13, PyTorch 2.10.0+cu128, Transformers 5.0.0,
PEFT 0.19.1, Accelerate 1.13.0 và 2 Tesla T4. Tổng runtime là 6.834,75 giây
(khoảng 1 giờ 53 phút 55 giây); train time mỗi arm khoảng 976 giây.

## Metric tái tính độc lập

| Arm | Recall@1 | Recall@3 | Recall@5 | Precision@5 | Median margin |
|---|---:|---:|---:|---:|---:|
| old row-BCE safety anchor | 0,622396 | 0,821615 | 0,881185 | 0,188281 | 0,605469 |
| fresh grouped-BCE | **0,630859** | 0,831380 | 0,882161 | 0,187500 | 0,906006 |
| grouped-LCE tau=1.0 | 0,615234 | **0,844076** | **0,888997** | **0,189063** | **1,042969** |

Primary comparison, grouped-LCE trừ fresh grouped-BCE:

- Recall@5: `+0,0068359375` — vượt gate `+0,005`.
- Precision@5: `+0,0015625` — không chạm tolerance `-0,002`.
- Median gold-minus-top-blocker raw-logit margin: `+0,136962890625`.
- Rescued 4 query: `10546`, `162082`, `31410`, `74984`.
- Lost 2 query: `108584`, `117824`; 250 query không đổi trạng thái correct@5.
- Grouped-LCE so với old row-BCE: Recall@5 `+0,0078125` và Precision@5
  `+0,00078125`, nên safety anchor đạt.

Tất cả gate đã đăng ký đều tái tính thành `true`: Recall, margin,
rescued/lost, Precision, numerical stability, group coverage và old-BCE safety
anchor. Nội dung recompute khớp `local_metrics.json`, không chỉ khớp verdict.

## Diễn giải và giới hạn

LCE cải thiện cutoff 3/5 và margin nhưng Recall@1 giảm `0,015625` so với
grouped-BCE. Đây là redistribution trong top ranks, không phải gain đồng đều ở
mọi cutoff. Gate D2 đã khóa Recall@5 nên không được đổi verdict sau khi xem số.

Paired query bootstrap 10.000 lần, seed 2026, cho delta Recall@5
`+0,006836` với 95% CI `[-0,0078125; +0,0234375]`. Exact rescued/lost sign
test hậu kiểm có `p=0,6875`. Hai kiểm tra này không phải gate đăng ký, nhưng cho
thấy mini chưa đủ power để kết luận production gain.

Vì shadow đã được quan sát, không tune tau, batch, negative policy hoặc gate
trên cùng 256 query. Bước hợp lệ tiếp theo là đăng ký một full experiment mới
với `tau=1.0`, giữ grouped-BCE làm paired baseline, dùng evaluation population
honest chưa dùng để chọn biến thể, và vẫn giữ production incumbent cho đến khi
full gate đạt.

## Artifact audit

- Machine-readable report: `audit_report.json` trong artifact root.
- Reproducer: `scripts/audit_d2_grouped_result.py`.
- Frozen experiment contract:
  `docs/research/d2-grouped-lce-mini-contract-2026-09-18.md`.
