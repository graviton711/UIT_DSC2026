# Configs — 6 file, vai trò từng file

| File | Vai trò | Ai dùng |
|---|---|---|
| `production.yaml` | **Chain reproduce Task 1** (0.9343) — 8 bước `split_dev → mine → index → train → evaluate → train_ltr → predict → validate`, mỗi bước đọc đúng section của mình | README mục 3, kaggle steps production |
| `smoke.yaml` | **Smoke end-to-end** trên fixture nhỏ (104 docs/60 train/20 test) — cùng chain, ~5-15' | `scripts/smoke_reproduce.py` |
| `qa.yaml` | Task 2 competitive (generator LoRA) — **STALE**, QA on hold | QA steps |
| `qa_extractive.yaml` | Task 2 baseline extractive — tham chiếu | `inspect`, mining QA |
| `legacy_sparse.yaml` | **[Biên bản phép thử]** sparse-only 0.8153 — không thuộc chain hiện tại | kaggle legacy steps |
| `legacy_hybrid.yaml` | **[Biên bản phép thử]** hybrid+rerank micro 0.9277 — còn 2 step sống nhưng chỉ phục vụ biên bản/booster cũ: `audit-ir-dev-ltr`, `dump-rankings-dev` (dump phân phối micro). Chain production 0.9343 KHÔNG dùng file này | kaggle legacy steps |

Không có kế thừa giữa file (`base:` đã bỏ 05/09) — mỗi file tự chứa, một lệnh
= một file. Giá trị trùng giữa các file là **cố ý**: giống nhau vì cùng protocol
(seed 2026, chunking 3500/250, weights sparse...), khác nhau đúng ở những tham số
phân biệt vai trò (dense on/off, adapter path, output paths).

Lý thuyết "một giá trị một nơi" chỉ áp dụng trong file: production.yaml là nguồn
duy nhất cho chain Task 1 — sửa hyperparam production chỉ đụng 1 file.

Bảo đảm nhất quán: `tests/test_reproduce_chain.py` + `tests/test_config_base.py`
khóa giá trị mọi section quan trọng; đổi số trong file mà quên đổi test → test đỏ.
