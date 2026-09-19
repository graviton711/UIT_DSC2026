# Development Timeline

Trình tự experiments từ 08/08 đến 02/09. Mỗi entry: date → thử gì → số liệu
→ kết luận. Số liệu chi tiết từng phép thử xem [benchmark.md](../benchmark.md).

> **Lưu ý đọc:** tên step trong entry lịch sử (`mine-pairs-v3-hybrid`,
> `train-reranker-micro*`, `dump-rankings-dev`, `out-reranker-micro`...) là
> tên tại thời điểm chạy. Phần lớn đã bị gỡ khỏi `scripts/kaggle_cli.py` ngày
> 16/09 khi dọn chain (chỉ còn 17 step: 8 chain + 3 qa + 6 diagnostic). Muốn
> chạy lại phép thử cũ, lấy code từ git history trước commit dọn chain.

## 08/08 — 17/08: Foundation

| Date | Experiment | Dev | Public | Lesson |
|---|---|---|---|---|
| 08/08 | sparse-only | 0.815 | 0.8153 | Candidate recall@40 = 0.9597 → rerank trong top-40, không nới candidate |
| 09/08 | zero-shot Qwen/BGE | — | 0.77/0.79 | Thua sparse → bỏ zero-shot, sang fine-tune. Sau này biết: đo trên input chunks rác (bug `best_chunk_texts`) |
| 16/08 | LoRA v1 | 0.1209 | — | ≈ random. 2 fatal bug: load adapter không truyền `num_labels=1` + cap pairs cắt hết hard negatives (loss 7.9e-6) |
| 17/08 | fix bugs + micro post-fix | 0.8727 | 0.8782 | Fix `best_chunk_texts` map nhầm chunks. Fine-tune hard-negatives đúng → +6.29 |

## 22/08 — 26/08: MaxP + Dense

| Date | Experiment | Dev | Public | Lesson |
|---|---|---|---|---|
| 22-23/08 | audit: 71 miss, 51 rank_6_20 | — | — | Single-chunk bottleneck → MaxP chunk_k=3 (không retrain) |
| 22-23/08 | MaxP chunk_k=3 | 0.9017 | 0.9157 | +3.75. Gain nằm ở tầng inference, không phải training |
| 24/08 | v4 training (2 pos + 5 hard + 1 random) | 0.8957 | — | FAIL. MaxP đã chiếm phần gain đa đoạn |
| 24/08 | bench dense-pool (67,587 chunks) | — | — | Dense 0.9682 vs sparse 0.9236 → dense xứng đáng encode full corpus |
| 25/08 | fusion end-to-end (weighted/RRF) | 0.9017/0.9027 | — | 0 gain. Reranker chấm thấp docs dense-retrieved (distribution shift) |
| 25/08 | v5 training (sparse-hard + dense-hard) | 0.8967 | — | FAIL. Negatives đa nguồn không cứu capacity 570M → "capacity là trần" kết luận sai (chưa train đủ) |
| 26/08 | re-audit config tốt nhất: 55 miss = 45 rank_6_20 | — | — | 82% miss ở rank_6_20, 9 outside → chunk_k=5 chỉ đổi config |
| 26/08 | MaxP chunk_k=5 (chỉ đổi config) | 0.9067 | 0.9222 | +0.4 dev / +0.65 public. Blockers phân loại A-D |
| 26/08 | migrate datasets acc cũ → acc mới | — | — | 4/4 marker OK. Multi-account = vùng xám ToS |

## 30/08 — 01/09: LTR + First full-v3

| Date | Experiment | Dev | Public | Lesson |
|---|---|---|---|---|
| 30/08 | LTR combiner (OOF 5-fold, 17 features) | (OOF 0.9406) | 0.9277 | Gate +1.73 ĐẠT. Rescued 18/lost 9. Public +0.55 |
| 30/08 | LLM judge Qwen3-1.7B zero-shot | val -29.4 | — | Judge recall 0.64 < dump baseline 0.915. Lever đóng sổ |
| 31/08 | eval-candidates-dev (full corpus) | — | — | Hybrid @40 0.9723. Trần first-stage. 6.86 điểm @5→@40 thuộc tầng chấm |
| 31/08 | bench swap-reranker zero-shot | — | — | 5/6 model fail load. BGE zero-shot 0.8453 < fine-tuned 0.9067 |
| 01/09 | audit-ir-dev-ltr (in-sample leaky) | 0.9723 | — | Booster train dev → eval dev vô nghĩa. Bản đồ miss honest = OOF: 39/500 = 9/26/4 |
| 01/09 | rank-features LTR (12 features) | OOF 0.9365 | — | -0.41 ròng. Overfit model bé → revert |
| 01/09 | Pyvi word-seg | — | — | Delta @10-@80 đảo dấu giữa 2 kernel. Gain không tái lập → park |

## 01/09 — 02/09: Root-cause + LTR-v3 + Full-v3

| Date | Experiment | Dev | Public | Lesson |
|---|---|---|---|---|
| 01/09-02/09 | Forensics 34 miss → cross-candidate features | — | — | "Văn bản hướng dẫn/con vs văn bản mẹ" = 10/21. Rank-features fail; hierarchy features từ title = solution |
| 02/09 | LTR-v3 (cross-candidate hierarchy) | OOF 0.9477 | 0.9295 | +0.71 vs v1. Gate ĐẠT. Root-cause 21 miss tuyệt đối |
| 02/09 | chunk_selection=dense eval | 0.9127 | — | +0.6 pre-LTR. Bucket C thật. Nhưng LTR-v2 trên dump dense: 0.9396 < 0.9406 → đóng sổ |
| 02/09 | full-v3-sạch 1 epoch (underfitting fix) | 0.9177 | — | +1.1 vs 0.9067. "Capacity 570M là trần" = SAI. Runtime 2.13h đo được. group-by-length gain 2.05x |
| 02/09 | LTR trên dump mới (OOF 0.9518) | (OOF 0.9518) | — | +0.41 vs 0.9477. Gate 2 ĐẠT. Miss 34/500 = 9/22/3 |
| 02/09 | predict-ir-chunk-sparse-ltr-cross-full | — | 0.9343 | +0.48. Transfer >100%. Precision 0.2010 cao nhất |
| 02/09 | LTR-v3.2 vintage features | OOF 0.9437 | — | FAIL. Model không dùng 3 cột mới. Đóng sổ |

## 13/09: Dense-Consensus + 2-Epoch (cả 2 FAIL)

| Date | Experiment | Dev | Public | Lesson |
|---|---|---|---|---|
| 13/09 | mine-pairs-v3-dense (ViDRILL consensus) | — | — | 11.1% câu positive < top-negative → động cơ thực. Mine xong 37.619 pairs / 6.272 câu |
| 13/09 | micro-dense eval (gate +0.5 vs 0.8727) | **0.8693** | — | **FAIL (-0.34). Kill lever** — positive-selection không phải bottleneck; chain ở lại out-pairs-v3 sparse |
| 13/09 | full-v3 2 epochs (4704 steps) | baseline 0.9453 | **0.9310** | **FAIL overfit** — train loss vẫn giảm đẹp, dev rớt 0.9518→0.9453. Revert `epochs: 1.0`. Checkpoint biên epoch-1 mất (save_total_limit=2) |
| 13/09 | eval-vn-reranker-zero-shot (AITeamVN/Vietnamese_Reranker, base bge finetune 1.1M triplets VN) | **0.8153** | — | **FAIL gate 0.8453 → kill**. Base VN thua bge zero-shot outright (-3.0) — khỏi micro-LoRA. Steps `-vn` giữ làm tham khảo |
| 13/09 | llm-score-probe (pointwise, 880 calls: 24 MISS + 20 CONTROL) | — | — | **FAIL → dòng LLM đóng sổ toàn tập**. MISS gold-top3 4/24 vs CONTROL 16/20; scorer bão hòa 1.00 — chỉ đồng ý chỗ model đã thắng |
| 13/09 | mine-pairs-v3-hybrid (stage-aware, top-40 docs RRF) | đang chạy | — | Fix mismatch sparse-train vs hybrid-inference. Gate micro: +0.5 vs sparse-k3 0.9017 (cần ≥0.9062) |
| 14/09 | eval-micro-hybrid (k3, gate +0.5 vs sparse-k3 0.9017 → cần ≥0.9062) | **0.9033 (+0.16)** | — | **FAIL gate nhưng direction dương** — gate cũ so nhầm baseline k5 (0.9067). Chưa kill hybrid: thiếu ô full+hybrid-train (quyết định). Backing: Gao-2021 LCE + HYRR + FPT top-30 self-mine |
| 14/09 | tune-ltr-tune implement (scripts/tune_ltr.py + ensemble ltr.py + step) | — | — | One-shot 60 trials, adopt gate +0.3 & lost≤6, pytest 143 xanh. Chờ chạy kernel CPU |
| 14/09 | check-ensemble-oof implement (scripts/check_ensemble_oof.py + step) | — | — | Repeated-CV seeds mới với best params (gate flip +0.2) + fold-agreement sanity trên folds shipped, push None. Chạy song song predict sau clear-state |
| 14/09 | check-ensemble redo đúng method (Burges 2011 + Cormack 2009) | — | — | Bản 1 dùng vote RRF hạng (sai method — RRF cho hệ heterogeneous, folds corr 0.96). Bản 2: mean vectors + minmax-mean arms. Số cũ −0.4 vứt |
| 14/09 | ĐÓNG line champion: pairs fresh ≠ champion do corpus drift, không phải code | — | public 0.9307 (tune) | So files: counts/questions/pos-docs/queries identical; negs Jaccard 0.26; 1,064 shared triples lệch điểm tới 0.095 + code/config/tokenizer/chunking verify giống hệt ⇒ TF-IDF refit trên corpus đổi 17–26/08 (data/ gitignored). Tune public 0.9307 < 0.9343: selection bias best-of-60 ≈ +0.8 (median 0.9257 đã báo). Baseline reproduce được từ giờ: 0.9307. Champion + pairs 17/08 thành reference. Quy trình mới: pin data version mỗi run |
| 14/09 | BUG out-rankings push làm rơi dump/oof (train-ltr v17 mất rankings_dev_full.json) | — | — | Root cause: _MOUNT_SKIP loại dump/oof khỏi collect → push zip OUTPUT (version replace). Fix: bỏ out-rankings khỏi skip + eval-chunkk5-full mount out-rankings (pass-through booster) + tune luôn ghi oof best-trial |
| 14/09 | Dọn workflow: micro-dense slug riêng + comment dump-legacy + titles reranker riêng | — | — | train-reranker-micro-dense không còn đè slug micro chung; dump-rankings-dev comment đúng push=None; 5 slugs reranker title riêng (≤50 chars). *(Các step/branch này đã gỡ 16/09 — xem ghi chú đầu file.)* |
| 14/09 | Clean sweep: seed bắt buộc + RRF chung + archive LLM + xóa dense/VN/legacy + guard test | — | — | require_seed (rút default câm, --seed explicit ở micro), rrf_fuse chung + parity test, archive/ 2 scripts LLM + gỡ wiring + xóa test probe, xóa nhánh dense-positive/VN steps/bench-mine legacy + plumbing, titles local mirror, test_no_orphans vĩnh viễn. Net -196 dòng, pytest 123 xanh |
| 13/09 | NHIỄM ARTIFACTS: `out-reranker` + `out-rankings` latest = bản 2-epoch | — | — | Code đã revert 1.0 nhưng weights còn 2-epoch. Chưa xử lý (việc trước mắt không đụng 2 datasets này). Restore khi tới v7: retrain 1 epoch 1 lần (~2.1h GPU). *(Ghi chú 16/09: `out-reranker`/`out-rankings` vẫn sống; các dataset micro đã retired.)* |

## 18/09: D1-C semi-hard ranks 6--40 paired mini

| Date | Experiment | Shadow | Lesson |
|---|---|---|---|
| 18/09 | Fresh D0 BCE vs `D1-C-SH6-40-v1`, 497 paired non-dev train queries, 187 steps/arm | Recall@5 0.8851 -> 0.8812 (-0.0039); Precision@5 -0.0016; rescue/lost 3/3; CI [-0.0234, +0.0156] | Valid smoke and no preregistered kill trigger, but direction is negative and inconclusive. `PARK`; full experiment optional, no production adoption. |

## 19/09: D2 grouped objective mini

| Date | Experiment | Shadow | Lesson |
|---|---|---|---|
| 19/09 | Fresh grouped-BCE vs grouped-LCE tau=1.0 trên cùng 497 group D1-C, cùng init/order/batch, 249 steps/arm | Recall@5 0.8822 -> 0.8890 (+0.0068); Precision@5 +0.0016; margin +0.1370; rescue/lost 4/2; CI [-0.0078, +0.0234] | 42/42 hashes và mọi gate pass: `PROMOTE` sang full experiment. Shadow smoke-only và CI chứa 0, nên chưa adopt production; không tune tiếp trên cùng 256 query. |

## Lessons xuyên suốt

1. **Gain đa đoạn nằm ở tầng inference (MaxP)**, không phải data (v4/v5 fail). Caveat: dense consensus positives targeted(data quality) ≠ v4/v5 (more pairs), cần test riêng.
2. **Fusion first-stage không phải đòn bẩy** — reranker distribution shift
3. **Underfitting > overfitting** — micro production chỉ train 36% data, kết luận "capacity 570M là trần" thiếu căn cứ
4. **Gate LTR variant phải so với OOF hiện tại**, không phải dump baseline
5. **Gate-eval luôn `--rankings-out` trong cùng kernel** —防止 dump bị đè
6. **Đo runtime bằng benchmark trước mọi train dài** — hết ước lượng
