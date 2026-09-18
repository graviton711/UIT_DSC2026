# Development Timeline

Trình tự experiments từ 08/08 đến 02/09. Mỗi entry: date → thử gì → số liệu
→ kết luận. Số liệu chi tiết từng phép thử xem [benchmark.md](../benchmark.md).

> **Lưu ý đọc:** tên step trong entry lịch sử (`mine-pairs-v3-hybrid`,
> `train-reranker-micro*`, `dump-rankings-dev`, `out-reranker-micro`...) là
> tên tại thời điểm chạy. Phần lớn đã bị gỡ khỏi `scripts/kaggle_cli.py` ngày
> 16/09 khi dọn chain. Step `eval-...-chunkk5-full` → `dump`,
> `predict-...-cross-full` → `predict` (16/09, rút gọn tên). Chain hiện tại:
> 8 chain + 3 qa + 6 diagnostic (`eval` mới). Muốn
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
| 16/09 | Tách out-rankings → out-rankings (dump độc quyền) + out-ltr (booster/oof/tune) | — | — | Gỡ self-mount dump + ngoại lệ _BOOTSTRAP_STEPS; train-ltr đọc dump (dep thật), tune pass-through booster cũ trong out-ltr; predict mount cả hai |
| 16/09 | Xóa LTR toàn stack (train-ltr/tune/check + ltr.py + wiring + out-ltr) | — | — | Gain +0.55 không xứng complexity + cảm giác leakage + chặn ListNet; git history giữ lại. Chain rerank-only; dev pre-LTR 0.9127 đo trên dump tươi |
| 16/09 | Dump rời chain → diagnostic, bỏ push out-rankings | — | — | Không step chain nào đọc dump (LTR đã gỡ); gate đã có eval đo trùng số 2 lần; file phân tích về qua pull-output. Dataset out-rankings mồ côi → xóa tay |
| 16/09 | Chain ListNet riêng (`run-chain --chain chain-listnet`) + step `predict-listnet` | — | — | train → eval gate → predict-listnet, submission riêng không đè champion; 2 track cấm mount chéo adapter (test khóa) |
| 17/09 | Chuyển thẳng LambdaNDCG, nghỉ ListNet trước khi chạy xong + fix epoch/steps | — | — | Gate so với BCE nên nấc ListNet không mua thông tin (đậu/rớt đều dẫn tới Lambda). Fix 2 lỗi: max_steps 2351 bê từ BCE (số đúng ra 3052 steps hiệu dụng vì Trainer không shard custom sampler — log kernel in `0/3052` xác nhận) → `--epochs 1.0 --max-steps=-1`; batch random ragged pad tới max ≈ 3.6× tokens (~12s/it) → sampler batch theo độ dài giữ group (megabatch-shuffle, ~5s/it). Chain-listnet retired, chain-lambda thay thế; knobs train (warmup/wd/scheduler/logging) ra config |
| 18/09 | Multi-pos training (BTC đòi full gold-set): mine giữ tất cả golds/window | — | — | Audit: 553 câu train / 30 dev multi-gold bị drop gold thứ 2+ (neg pool sạch, không poison). Pairs v4 + dataset/step `mine-pairs-v4` mới (v3 champion không đụng); train-lambda đọc v4; ListNet assert nới ≥1 pos. Public BCE-v3 0.9197 (dev 0.9127 → dev khó hơn test ~0.7). Pace lambda ~13s/it chưa fix (padding-sort + eager đều flat; ép SDPA-efficient + ddp_find_unused=False + diagnostic tokens/params/GPUHOST, chờ run) |
| 18/09 | ROOT CAUSE pace: bf16-autocast trên T4 (sm75) → fused SDPA reject hết → MATH | — | — | Ép efficient crash loud `No available kernel` + warnings Q/K/V bf16 bị efficient/flash/cuDNN từ chối. `is_bf16_supported()` True trên T4 (chỉ check driver) — champion sống vì eager-4.x nuốt mọi dtype. Fix: `cuda_supports_bf16()` gate sm>=80, còn lại fp16 (giữ O4, lúc đó mới dispatch được) |
| 18/09 | Fix E1: hook input-require-grads cho PEFT+checkpointing | — | — | Backward đầu crash `does not require grad`: embeddings frozen → checkpoint không gieo graph (lỗi kinh điển, PEFT không có `enable_input_require_grads` nên tự gắn hook + log xác nhận). Thang dự phòng: E2 revert O4 → E3 revert F1. Verify local bằng unit test fake-module (probe model thật quá chậm, bỏ) — kernel là verdict thật |
| 18/09 | Probe tiny chứng minh reorder + explicit hook version-proof | — | — | Model random tí hon (không tải weights, 30s): enable-trước-wrap → PEFT tự gắn hook (embeddings hooks=1) → backward xanh, LoRA grads đủ. Crash kernel = version-skew (peft 0.19.1 thiếu auto-prepare của 0.20). Fix: reorder + gắn explicit trên plain model (idempotent cả 2 versions) |
| 19/09 | Mine v5 (inference-window) + `chunk_selection: dense` — fix 2 mismatch train/inference | — | — | train negatives cũ: ~6 doc/câu, rank 2–5 chiếm 78.7%, **0% rank 21–40** vs inference 40 doc/200 chunk; doc dense-only bị đưa header chunk (sparse all-zero → 5 chunk đầu) mà train chưa từng thấy — khớp 74% miss "dense đúng/rerank phá". Fix: `mine_training_pairs(..., inference_window=True)`: top-K doc RRF giữ thứ tự → mỗi doc top-`chunk_k` chunk theo chunk scorer ĐÚNG serve (`_inference_chunk_scores`, guard `--use-hybrid-candidates`); `production.yaml`: `reranker.chunk_selection: dense` (đã đo +0.6 dev 02/09). Mine v5: `--negatives 15 --random 0 --cap-pos null --cap-hard null --neg-min-rank 1`, multi-pos, push `out-pairs-v5`. Steps `mine-pairs-v5 → train-reranker-v5 → eval-v5` (track `chain-v5`, output/dataset riêng, v3/v4/champion không đụng). Gate v5: dev recall ≥ 0.9247 (+0.5 vs 0.9203 near-tie). |
| 19/09 | Offline sweep (0 GPU): diversity chọn top-5 CHẾT, near-tie dense +0.77 | 0.9203 | — | 2 probe offline trên dump: (1) chọn top-5 theo family/type diversity tụt hết (−0.2…−15.3) — loại, không tốn GPU; (2) **reorder cluster near-tie (chênh final < ε) theo dense_score: dev 0.9127→0.9203 (+0.77) @ε=0.05, +0.57 @ε=0.005** — reranker đang phá giá trị dense ở vùng "2 văn bản đều trả lời được query" (19/27 ca, overlap 0.90 vs 0.89) mà dense phân biệt được (khớp margin analysis: dense đồng ý gold 74% miss). Lever 0-GPU đầu tiên nhích tầng chấm từ khi gỡ LTR. Caveat: ε=0.05 rộng — overfit dev có thể; ε=0.005 an toàn hơn (+0.57). Implement: `HybridRanker._resolve_near_ties` (config `reranker.near_tie.rule=none|dense`, eps; default off — chỉ đổi thứ tự trong cluster, điểm/score giữ nguyên) + 6 unit test. |
| 18/09 | Near-tie resolve PASS kernel: dev 0.9203 (+0.76) | 0.9203 | — | Kernel eval 18/09 (`reranker.near_tie.rule=dense`, eps=0.05): blend=0.00 0.9077→0.9183, blend 0.15–0.50 → 0.9203. Khớp offline sweep 0.9203 — lever 0-GPU đầu tiên nhích tầng chấm từ khi gỡ LTR. RRF gộp near-tie luôn nên near_tie bị bỏ qua khi fusion=rrf (warn). |
| 18/09 | RRF fusion rerank × dense PASS kernel: dev 0.9337 (+2.10) | **0.9337** | **0.9258** | Kernel eval 18/09 (`fusion=rrf, k=60`, candidate window có sẵn — retrieve lại bằng dense chunks). Khớp offline sweep 0.9353 (Δ−0.16 biên corpus). Lever lớn nhất từ khi gỡ LTR, **0 GPU thêm** — chỉ đổi cách trộn 2 tín hiệu từ cộng điểm sang cộng hạng. **Public 0.9258 (+0.61 vs champion 0.9197)** — dev→public thu nhỏ (+2.1→+0.6): public ít near-tie hơn dev. Precision 0.1994 (ngang LTR-v3). |
| 19/09 | BUG retrieve-candidates hard-code chunk_selection=sparse | — | — | Script bỏ qua `reranker.chunk_selection: dense` trong config → candidates mine sparse; eval chấm chunk sparse nhưng serve predict dùng dense → eval↔serve lệch âm thầm. Fix: đọc từ `hybrid.reranker_config`, dense path qua `hybrid.dense.chunk_scores` (guard dense enabled + embeddings == lexical chunks). Giờ retrieve/eval/mine/predict cùng 1 đường. |
| 18/09 | Retrieval-only (reranker type=none) — public 0.9030, drift dev↔public đo được | dev 0.9147 | **0.9030** | Layer-1 thuần RRF dev 0.9147 (đo 19/09) → public 0.9030 (−1.17). LoRA champion kéo dev xuống −0.2 (0.9147→0.9127) nhưng public vẫn cần (+2.28). Drift dev↔public ≈ 1 điểm: không phải bug, đọc cùng tập. Kết luận: champion giữ, train v5 trên pairs đúng serve. |
| 19/09 | ROOT CAUSE crash "does not require grad" + loss 0.0002: cap hiểu `None` = bỏ hết | — | — | Kernel `train-bce-v4` log `pos_weight=30359.00` → train set **0 pos / 30.359 neg**: `--override training.pos_per_question=null` (ý là "giữ hết gold") gặp `_cap_pairs_per_question` bản cũ (`if pos is not None` → None = KHÔNG thêm positive nào) → BCE học "đoán 0" (loss 0.5→0.0002, grad_norm 0.003). Truy ngược: cùng tổ hợp này làm LambdaNDCG tay trả hằng số 0 cho mọi group (group không positive → `torch.zeros(())`) → loss không grad_fn → **chính là crash "element 0 of tensors does not require grad" trên kernel 18/09**, không phải lỗi custom Trainer/collator/sampler (diag cũ sai). Local không tái hiện vì mọi smoke dùng all-None (early-return) hoặc cap tường minh. Fix: `None = giữ hết, 0 = bỏ hết` (khớp ngữ nghĩa `cap_pos=None` phía mine) + guard `0 positive → ValueError` trước khi load model + log `pos/neg` trong dòng "Nạp". Regression test `test_cap_none_means_keep_all_not_drop` + `test_train_rejects_zero_positive_data`. |
| 19/09 | Matrix tiny 2x2: hook/reentrant đều vô tội → tắt checkpointing | — | — | 4 ô hook×reentrant backward xanh hết local (kể cả no-hook+non-reentrant) → local không reproduce được nữa, ngừng đoán local. Thí nghiệm 1 biến duy nhất còn lại: TẮT checkpointing ở step lambda (`--override ...=false`, production.yaml giữ true cho champion). Chạy được → train tiếp luôn (champion fit vừa 16GB + nhanh hơn ~20-30%). Vẫn crash → checkpoint vô tội, revert F1. Test parse bắt được `--override` là append (1 flag 1 giá trị) trước khi lên kernel |
| 18/09 | Rewrite sạch train listwise + research T4 (dọn chắp vá) | — | — | Tự correction: không có pace anomaly (BCE 1.2s/k-tok vs lambda 1.25s/k-tok — cùng rate; sort bị chặn ~20% vì batch pad tới group-MAX không phải mean). Fix thật duy nhất: shard DDP nội tại trong sampler (DDP/user không shard — docs PyTorch xác nhận) → 1526 steps = 1 joint-epoch, wall ~5.5h worst-case. Setup viết lại: checkpointing bật TRƯỚC wrap (PEFT tự gắn hook — xóa hook tay), precision gate sm>=80 (literature: T4 không có bf16 cores), drop O4 (crash 2 lần)/attn-flag/E1-hook. Giữ: lambda, sorted-batch, epochs, multi-pos, O1, D1/D2/GPUHOST. Bỏ: pin-4.57, workers, fused-optim, compile, max_length-cut (đo/không đáng) |
| 17/09 | Margin analysis trên dump tươi + quyết định migrate ST | — | — | Dump dev 500 (final 0.9127): 36 câu mất gold toàn phần (22 rank_6_20 / 2 rank_21_40 / 9 outside) + multi-gold mất 10.67 điểm-partial (14/30 câu mất gold phụ ở rank 6–22). Miss trong window = near-tie (median gap blocker−gold 0.0036, 115/153 <0.02) — calibration problem, không phải representation; dense đồng ý gold trong ~74% miss nhưng rerank lật ngược. Audit pairs v4: 0 negative vượt positive tốt nhất trong khi inference 153/153 blocker > gold → **mine không sinh near-tie, train chưa từng thấy failure mode thật**; multi-gold loss 2.13/8.73 điểm do training 1-pos dập gold phụ. Quyết định: (1) migrate train sang sentence-transformers `CrossEncoderTrainer` — xóa custom collator/sampler/DDP-shard (nguyên nhân crash thật là cap `None`=bỏ-hết → group toàn negative → loss hằng số, xem entry 19/09; migrate vẫn giữ vì code sạch + bỏ stack tự viết); (2) mine v5 self-mining: negatives = blocker thật trên hybrid window; (3) BCE parity gate 0.9127 rồi lambda ablation. Pin sentence-transformers==5.6.1 (tránh version-skew peft 0.19/0.20 tái diễn) |
| 18/09 | Fix recall retrieval: `window_hit_rate` vs `window_recall` + lát cắt dev | — | — | Tên cũ `Recall@40/@5` là hit-rate trên train, đem trừ mean-recall@5 dev là sai số học (lệch trên 30/500 câu multi-gold dev). Tách hàm thuần `window_metrics` (test được) + log cả 2 công thức ở cả 2 mốc + slice dev free (dev ⊂ train). Eval giữ nguyên (đã đúng chuẩn BTC). Bẫy RAM: chỉ giữ top-40 ids/câu, không giữ full ranking corpus |
| 18/09 | Retrieve song song: shard ×2 + batch dense-encode | — | — | Loop 7000 câu encode dense lẻ batch=1 (`dense.py:194`) là điểm nóng. Shard `questions[i::2]` 1 GPU/shard (mirror eval --parallel) + parent gộp interleave đúng thứ tự, không đổi schema. Batch encode 64 queries/lần (`score_all_batch`, test equivalence bit-identical): shard ~2× nhân batch ~1.2-1.5×. Hoist `by_id` khỏi loop. Step `--parallel 2` |
| 18/09 | Fix OOM -9 retrieve-shard: stream JSONL + mmap embeddings | — | — | Shard 3500/3500 xong vẫn SIGKILL: `json.dumps` cả part ~GBs thành 1 string đúng lúc RAM cạn (shard kia thoát kịp nên lệch). Shard/parent/single đều ghi stream từng dòng; gộp stream + validate đủ câu; metrics đọc pass nhẹ ids. Embeddings npz mmap read-only (OS share pages giữa shards; nhánh cache không ghi in-place nên an toàn) |
| 18/09 | Fix ENOSPC collect: xóa parts + skip artifacts/index | — | — | Retrieve chạy xong (exit 0, 0.44s/câu, dev recall@40 0.9723 khớp trần cũ — metric mới tự verify) nhưng collect chết copy: part files (~2× candidates, rác của shard) + `artifacts/index/legal.duckdb` từ dataset mount (grep sạch: không code nào đọc). Fix: parent xóa parts sau merge; `_MOUNT_SKIP[out-index]` thêm `index` (producer có override clear-skip riêng). Relaunch retrieve để push out-candidates (artifacts kernel chết mất theo) |
| 18/09 | KHÔNG tune stream weights (0.55/0.35/..): vô nghĩa hiện tại | — | — | Viết tuner xong tự test fail → phát hiện: window SET fix cứng trong file (recall@40 invariant) + rerank nhúc nhích final gấp 21× combined ở blend 0.25 (đo). Tune từ candidates file ~0 gain cả 2 objective → xóa tool, không ship đồ chết. Cách đúng KHI window recall rớt: dump per-stream full-corpus 1 lần → grid offline trên recall@40. Magic numbers hiện tại vô hại (window đã 97%+) |
| 18/09 | Track VN zero-shot (`eval-vn`/`predict-vn`) | — | — | Chấm `AITeamVN/Vietnamese_Reranker` (XLMRoberta-seqcls chuẩn, tương thích loader; card ghi embedding-style nhưng artifact là cross-encoder) qua --override, không train. Protocol: eval-vn full + sweep-blend → predict-vn → submit nếu ≥0.91 |

## Lessons xuyên suốt

1. **Gain đa đoạn nằm ở tầng inference (MaxP)**, không phải data (v4/v5 fail). Caveat: dense consensus positives targeted(data quality) ≠ v4/v5 (more pairs), cần test riêng.
2. **Fusion first-stage không phải đòn bẩy** — reranker distribution shift
3. **Underfitting > overfitting** — micro production chỉ train 36% data, kết luận "capacity 570M là trần" thiếu căn cứ
4. **Gate LTR variant phải so với OOF hiện tại**, không phải dump baseline
5. **Gate-eval luôn `--rankings-out` trong cùng kernel** —防止 dump bị đè
6. **Đo runtime bằng benchmark trước mọi train dài** — hết ước lượng
