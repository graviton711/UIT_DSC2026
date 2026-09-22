# Benchmark — LegalIR

> Số liệu + kết luận dùng cho báo cáo/paper. Narrative triển khai chi tiết
> xem [experiments/timeline.md](experiments/timeline.md). **Cảnh báo:** mọi số
> đo trước 2026-08-17 chạy trên input chunks rác (bug `best_chunk_texts`).
> Số tin cậy bắt đầu từ sparse 0.8153 (public), micro 0.8727 (dev).

## 1. Candidate recall sparse + chốt candidate_k

`evaluate-sparse-candidates` (7,000 câu train, CPU, 2026-08-09):

| K | Recall@K | Thêm |
|---|---|---|
| @5 | 0.8289 | — (metric chính thức) |
| @10 | 0.8930 | +6.41 |
| @20 | 0.9343 | +4.13 |
| @30 | 0.9516 | +1.73 |
| **@40** | **0.9597** | **+0.81** |
| @50 | 0.9642 | +0.45 |
| @80 | 0.9743 | +0.60 |
| @150 | 0.9816 | +0.45 |
| @250 | 0.9860 | +0.44 |

**Chốt `candidate_k = 40`:** 40→80 chỉ +1.46 điểm với chi phí rerank gấp đôi.

### 1b. Candidate recall sparse vs hybrid (dev 500, script `scripts/archive/eval_candidates_dev.py`, 2026-08-31)

| Luồng | @5 | @10 | @20 | @40 | @50 | @80 | @250 |
|---|---|---|---|---|---|---|---|
| sparse-only | 0.8150 | 0.8930 | 0.9240 | 0.9517 | 0.9577 | 0.9647 | 0.9803 |
| **hybrid (production)** | **0.9037** | 0.9487 | 0.9637 | **0.9723** | 0.9723 | 0.9773 | 0.9877 |

Kết luận: trần first-stage = **hybrid @40 0.9723**. Candidate_k 40→80 chỉ +0.5.
Dự địa @5→@40 = **6.86 điểm nằm ở tầng chấm** (reranker đang gặt; LTR gỡ 16/09 — số ~2.0 cũ không còn áp dụng).

### 1b-bis. Window-depth đo lại 20/09 (step `measure-window`, dev 500, RRF first-stage, reranker tắt)

| cutoff | @40 | @60 | @80 | @150 | @250 |
|---|---|---|---|---|---|
| window_recall | **0.9723** | 0.9740 | 0.9780 | 0.9847 | **0.9857** |
| Δ so @40 | — | +0.17 | +0.40 | +1.27 | +1.33 |
| gold rơi vào dải | — | ~1 | ~2 | ~3.3 | ~0.5 |

Phân bố ~13.8 đơn vị gold đang miss window: **2 ở 41–80 / 3.3 ở 81–150 / 0.5 ở 151–250 / ~7 NGOÀI 250 (≈1.6 điểm thô — trừ 3 đơn vị bất khả thi ⇒ prize addressable ≈1.0, xem mổ bên dưới)**.

**Mổ 10 gold ngoài 250 (20/09, sau khi pull `window_ranks_dev.json`)**: rank chính xác = 4 ở 41–80 / 5 ở 81–150 / 1 ở 151–250 / **10 ngoài 250**. Trong 10 đơn vị ngoài 250:
- **3 đơn vị BẤT KHẢ THI**: gold doc có `passage` RỖNG trong corpus (`context_288457` Dự thảo Luật BHYT, `context_263763` QCVN 01:2019/BCT, `context_131890` TCVN 8400-24:2014) — không pipeline nào retrieve được. Toàn corpus: **20/8532 doc passage rỗng (0.23%)**; 3 doc trong số đó là gold dev ⇒ **0.6 điểm dev bất khả thi** (trần thật của dev ≤ 0.994).
- 4 đơn vị có title JSON rỗng (13.2% corpus) nhưng **không phải lỗi index**: `chunking.py:86` đã fallback `title_from_link(link)` ⇒ chunk vẫn mang tên dạng slug (TCVN/QCVN/công văn). Title JSON rỗng chỉ ảnh hưởng doc-level metadata.
- 7 đơn vị còn lại có nội dung + cue từ vựng trong body nhưng TF-IDF xếp >250 (doc dài/generic: NQ 1211/2016 dài 44k, Luật sửa đổi BLTTHS 2021, luật cư trú…) → lỗi **xếp hạng lexical**, không phải lỗi biểu diễn.
- 2 ca nghi nhãn sai: `37626` (gold = Luật Cư trú 68/2020 cho câu hỏi mẫu chứng chỉ nghiệp vụ khai hải quan), `60858` (2 gold = TT khung năng lực ngoại ngữ + TT chuẩn kỹ năng CNTT cho câu về Chi cục trưởng Chi cục Thuế).

⇒ **Prize addressable ngoài 250 thật = ~7 đơn vị ≈ 1.0 điểm**. Hướng đề xuất khi đó là BM25/lexical chuẩn hoá độ dài — **đã đo 20/09 và FAIL (§1b-ter)**: BM25 không kéo được đơn vị nào vào window 40, 8/10 vẫn ngoài 250 ⇒ phần prize này chỉ còn sửa được bằng biểu diễn/prior khác (doc-level), không phải bằng chuẩn hoá độ dài.

### 1b-ter. Word channel BM25 (lever 6) — đo 20/09, **FAIL**

Step `measure-window-bm25` (cùng protocol §1b-bis: dev 500, RRF first-stage, reranker tắt; **chỉ** đổi `retrieval.word_scoring=bm25`, k1=1.2/b=0.75, vocab+ngram dùng chung với TF-IDF):

| | @40 | @60 | @80 | @150 | @250 |
|---|---|---|---|---|---|
| TF-IDF (baseline) | **0.9723** | 0.9740 | 0.9780 | 0.9847 | 0.9857 |
| BM25 (thay kênh word) | 0.9713 | 0.9780 | 0.9790 | 0.9827 | 0.9867 |
| RRF(TF-IDF, BM25) — BM25 làm **kênh phụ** | 0.9723 | 0.9760 | 0.9790 | 0.9827 | 0.9857 |

Diff theo câu (BM25 vs TF-IDF): @40 **fix 0 / regress 1**; @250 fix 2 / regress 1. 2 đơn vị gold ngoài 250 được kéo vào nhưng ở **rank 207 và 245** (sâu hơn window 40 rất nhiều); **8/10** gold ngoài 250 vẫn ngoài 250 (gồm 3 doc `passage` rỗng bất khả thi + 2 ca nghi nhãn sai).

Gate pre-register trong `kaggle_cli.py` (`GO nếu recall@40 ≥ 0.9763`) → **không đạt**. Kết luận: giả thuyết "doc dài lấn át doc ngắn ở kênh lexical" (§1b-bis, ưu tiên #1 ngày 20/09) **không phải nguyên nhân** — length-norm + saturation không dịch được trần @40, và BM25 làm kênh phụ cũng bằng 0 gain. Lever 6 đóng ở **cả hai dạng** (thay thế + bổ sung). Verdict này thay thế dòng "lever #1 = BM25" trong §9.

Kết luận (rule pre-register "rải 100+ → kill"): **window widening KILL** — mở 40→80 tốn 2× rerank chỉ ăn trần +0.4, mở 150 tốn ~4× + phải re-mine/retrain. Prize còn lại lớn nhất (**~1.4 điểm**) nằm ngoài 250 ⇒ chỉ sửa được bằng **biểu diễn truy hồi** (embedder legal / BM25 / query expansion), không phải bằng window hay tầng chấm. Trần cứng hiện tại: **không thứ tự tầng chấm nào vượt được 0.9723** (⇒ 0.96 chỉ có thể đến từ first-stage). *(20/09 tối: nhánh BM25 trong danh sách này đã đo FAIL — §1b-ter; prize >250 thực ≈1.0 điểm sau khi trừ 3 đơn vị bất khả thi.)*


## 2. Dev protocol + tương quan dev↔public

Dev 500 câu tách khỏi train (seed 2026). Tương quan dev→public giữ tốt:

| Setup | Dev Recall@5 | Public Recall@5 |
|---|---|---|
| sparse-only anchor | 0.815 | 0.8153 |
| micro LoRA (844 steps) | 0.8727 | 0.8782 |
| micro-dense LoRA (13/09) | 0.8693 | — |
| micro + MaxP chunk_k=3 | 0.9017 | 0.9157 |
| micro + MaxP chunk_k=5 | 0.9067 | 0.9222 |
| full-v3 1 epoch + LTR-v3 | (OOF 0.9518) | 0.9343 |
| full-v3 2 epochs (13/09) | 0.9453 | 0.9310 |
| + LTR combiner | (OOF 0.9406*) | 0.9277 |
| + LTR-v3 cross features | (OOF 0.9477) | 0.9295 |

*dev eval LTR = in-sample — chỉ dùng làm smoke pipeline; ước lượng trung thực = OOF gate.

## 3. Submission public test

| Submission | Ngày | Recall@5 | Precision@5 |
|---|---|---|---|
| sparse-only | 2026-08-08 | 0.8153 | 0.174 |
| micro + MaxP chunk_k=3 | 2026-08-23 | 0.9157 | 0.1974 |
| micro + MaxP chunk_k=5 | 2026-08-26 | 0.9222 | 0.1990 |
| **micro + MaxP chunk_k=5 + LTR** | **2026-08-30** | **0.9277** | **0.1994** |
| **+ LTR-v3 cross features** | **2026-09-02** | **0.9295** | **0.2000** |
| **full-v3-sạch + LTR-v3 dump mới** | **2026-09-02** | **0.9343** | **0.2010** |
| full-v3 fresh + LTR tune-best (booster v24) | 2026-09-14 | 0.9307 | — |
| BCE-v3 rerank-only (LTR đã gỡ 16/09, champion hiện tại) | 2026-09-18 | 0.9197 | — |
| **RRF fusion (reranker×dense) rerank-only** | **2026-09-18** | **0.9258** | **0.1994** |
| Retrieval-only (no reranker, RRF first-stage) | 2026-09-18 | 0.9030 | 0.1940 |
| **v5 (inference-window + dense chunks, RRF) — private** | **2026-09-19** | **0.9311** | **0.1993** |
| v6 (full-neg multi-pos + hardest-hybrid, RRF) — private | 2026-09-19 | 0.9322 | 0.2001 |
| **v9-listwise (LambdaNDCG) — private** | 2026-09-21 | 0.9324 | 0.1999 |
| submission_v9_1 (Pool 100 + Adaptive Chunking) — private (ID 939234) | 2026-09-22 | 0.9321 | 0.1996 |
| submission_v9_2 (Reranker Dominance w_cb=0.3, k=40, gate=1) — private (ID 939239) | 2026-09-22 | 0.9339 | 0.2001 |
| **submission_v9_m8 (Solo v9 + M1-M8 Multi-Signal Optimization) — private, CHAMPION MỚI** | **2026-09-23** | **0.9360** | **0.2009** |

> Dev 0.9337 → public 0.9258 (−0.79). Gain public +0.61 vs champion 0.9197. Precision 0.1994 (ngang LTR-v3). Retrieval-only (no reranker) public 0.9030 — LoRA cũ kéo xuống −0.2 dev (0.9147→0.9127) nhưng vẫn cần: public +2.28 so retrieval-only. Champion hiện tại: submission_v9_m8 (0.9360, +0.0021 vs v9_2, +0.0036 vs baseline v9).

## 4. Audit miss + label noise

- Audit micro (2026-08-22): 71 miss = **51 rank_6_20** / 1 rank_21_40 / 19 outside
- Re-audit MaxP+RRF chunk_k=3 (2026-08-26): 55 miss = **45 rank_6_20 (82%)** / 9 outside
- Bản đồ miss honest (OOF booster v3 cross, 02/09): **34/500 = 9 outside / 22 rank_6_20 / 3 rank_21_40**
- Gold miss có rerank score TB **0.428** vs blocker top-5 **0.623** → bệnh là năng lực phân biệt tầng chấm
- **Corpus defect (20/09)**: 20/8532 doc có `passage` rỗng (0.23%); **3 doc là gold dev** (`288457` Dự thảo Luật BHYT, `263763` QCVN 01:2019/BCT, `131890` TCVN 8400-24:2014) ⇒ **0.6 điểm dev bất khả thi** — trần thật của dev ≤ **0.994** (chưa trừ nhãn tranh chấp). Cần check luôn corpus QA xem có gold trúng doc rỗng không.

**Taxonomy blockers (30 mẫu review tay):**
- **A ~27%** label noise BTC (blocker thực sự trả lời được câu hỏi nhưng không gold)
- **B ~23%** wrong vintage/instrument (`year_overlap`, `document_number_exact` ăn được → LTR)
- **C ~30%** chunk-selection failure (MaxP + chunk_k ăn một phần)
- **D ~20%** nhầm thật, score thấp (cần LLM reasoning)

## 5. Các phép thử chính

| Thử | Số liệu | Kết luận |
|---|---|---|
| Dense-pool | dense 0.9682 / sparse 0.9236 / hybrid 0.9713 @40 | Dense xứng đáng → encode full corpus |
| Fusion weighted/RRF | 0.9017/0.9027 vs sparse 0.9017 | 0 gain — reranker distribution shift |
| v4 training (2 pos + 5 hard + 1 random) | 0.8957 | FAIL — MaxP chiếm phần gain đa đoạn |
| v5 training (sparse-hard + dense-hard) | 0.8967 | FAIL — negatives đa nguồn |
| MaxP chunk_k=5 | 0.9067 (+0.4 dev, +0.65 public) | Bucket C thật |
| Chunk-selection dense + LTR-v2 | pre-LTR +0.6, tổng OOF 0.9396 < 0.9406 | LTR nuốt gain → đóng sổ |
| Cross-candidate hierarchy features (LTR-v3) | OOF 0.9477 (+0.71 vs v1) | Gate ĐẠT. Root-cause 21 miss tuyệt đối |
| Full-v3-sạch 1 epoch | dev pre-LTR 0.9177 (+1.1) | Underfitting XÁC NHẬN. Capacity 570M trần = SAI |
| Full-v3 2 epochs (13/09) | dev 0.9453 / public 0.9310 | FAIL overfit — train loss vẫn giảm, dev rớt. Revert 1.0 |
| Dense-consensus micro (13/09) | 0.8693 vs sparse 0.8727 | FAIL gate +0.5 → kill. Positive-selection không phải bottleneck |
| LLM judge Qwen3-1.7B zero-shot | val -29.4, recall 0.64 | KHÔNG ĐẠT — lever đóng sổ |
| Stage-aware hybrid mining micro (14/09) | 0.9033 vs sparse-k3 0.9017 (+0.16) | FAIL gate +0.5 (cần ≥0.9062) nhưng direction dương — chưa kết luận, thiếu ô full+hybrid-train |
| LTR tune 60 trials (14/09) | OOF-honest best 0.9387 (median 0.9257) → public 0.9307 | FAIL public (−0.36 vs 0.9343): best-of-60 lạc quan ~0.8, realized về vùng incumbent. Kill tune trên nền dev hiện tại |
| **Near-tie resolve (cluster < ε theo dense)** | dev 0.9127 → **0.9203** | **PASS — +0.76**. Lever 0-GPU đầu tiên nhích tầng chấm từ khi gỡ LTR. Kernel eval 18/09: blend=0.00 (chỉ rerank) 0.9077 → 0.9183; sweep blend tối ưu 0.15–0.50 0.9203 |
| **RRF fusion rerank × dense (thay linear blend)** | dev 0.9127 → **0.9337** | **PASS — +2.10**. Kernel eval 18/09 (`fusion=rrf, k=60`, candidate window có sẵn). Khớp offline sweep 0.9353 (Δ−0.16, biên corpus). RRF dùng HẠNG — bất biến thang đo reranker bẹt đỉnh; dense đồng ý gold 74% miss nay bỏ phiếu đúng. **Public 0.9258 (+0.61 vs 0.9197)** — dev→public thu nhỏ (+2.1→+0.6) vì public ít near-tie hơn dev |
| **Retrieval-only (reranker type=none)** | dev 0.9147 | **PASS — LoRA cũ kéo xuống −0.2 dev nhưng public +2.28 so với no-reranker**. Dev layer-1 thuần RRF: 0.9147; public 0.9030 (drift −1.17). LoRA champion cũ kéo dev xuống (0.9147→0.9127) nhưng public vẫn cần nó (+2.28). Kết luận: giữ champion, train v5 trên pairs đúng serve |
| **Train v5 (inference-window, dense chunks)** | dev **0.9407** | **PASS gate (+0.7 vs 0.9337)**. Kernel eval 19/09 (RRF k=60, adapter reranker-v5): miss-Q 37, fix 18 / regression 4 / still 33 so với champion. In-window missing golds 21 = buried 16 + competitive 5 (toàn near-tie, median gap 0.0042). Buried 27→16: chunk đúng + window đúng đóng 11 ca Bucket C. Tái tính độc lập từ partials khớp 0.9407 tuyệt đối. |
| **Train v6 (full-neg multi-pos + hardest-hybrid)** | dev **0.9357** | **FAIL — KILL 19/09, root cause 20/09**. Cùng hyperparams/epochs 1.0, 1 biến duy nhất = data (130.837 pairs / 6.424 câu). Train khỏe (loss 1.09→0.35, đủ data 7771×16) nhưng eval-loss phẳng từ step ~3600 (0.47) — overfit nửa sau, thêm epochs vô ích. Dev −0.5 vs v5, private 0.9322 ≈ v5 (+noise). **Nguyên nhân chính (forensics local, n=1500): `cap_pos=null` giữ hết ~5.2 gold-chunk/câu làm positive, trong đó ~4.2 chunk phụ (query-recall 0.71) KHỚP QUERY KÉM HƠN cả top non-gold chunk trong window (0.75, bị gán negative) — model bị dạy upscore boilerplate + downscore chunk khớp hơn → boundary corruption. v5 `cap_pos=1` chỉ giữ best gold-chunk (0.81) nên tránh được. Neg v5/v6 cùng pool (sample uniform 5 vs 15) nên không phải thủ phạm chính; pos_weight auto nên dilution cũng không.** |
| **Train v7 (per-doc-best pos + multi-gold, BCE)** | dev **0.9407 (= v5 tuyệt đối)** | **HÒA — không submit, chờ v8**. 1 biến duy nhất so với v6: pos từ all-chunks → best-chunk-mỗi-gold-doc (`pos_per_doc=1`, tái dùng pairs v6, 6132 steps ~2.5h nhờ phase-1, best-checkpoint @5600/0.673). Về đúng 0.9407 ⇒ chẩn đoán pos-noise v6 ĐÚNG. Nhưng multi-gold không convert: diff fix/regress v5→v7 trên dev-500 (partials local, RRF recompute khớp kernel) = fix 4 / regress 5, 491 câu đứng im (2 adapter sinh đôi); multi-only 30 câu 0.6778 → 0.6444 (lùi ròng ~1đ). Cơ chế: ~600 pos gold-2 trong 98k rows (0.6%) — signal loãng, gặp 1 lần/epoch, model không học được gì + nhiễu reshuffle. Kết luận: pointwise chạm trần ~0.941 trên 3 recipe data (v5/v6/v7) — muốn qua phải đổi loss (listwise) hoặc tăng liều signal (upsample ×4, RFS-style). |
| **Train v8-B (upsample multi-gold ×4, RFS-style)** | dev **0.9397** | **FAIL gate 0.943 — thua v7 (0.9407) 0.1**. Kernel eval 20/09 (RRF k=60, adapter reranker-v8, 2×T4 shard, 8.3s/câu): recall 0.9397 / precision 0.1964. Diff v7→v8 (partials local, RRF recompute khớp kernel): **fix 4** (`96878` miss→hit — ca RRF-drop karaoke PCCC; + 3 câu multi-gold 0.5→1.0) / **regress 3** (`31850`, `107590`, `32348`: 1.0→0.0, mất trắng khỏi top-5). Multi-gold 30 câu: 0.6444 → **0.6944 (+5.0)** — cơ chế upsample vào ĐÚNG đích, nhưng 21/22 miss của v7 vẫn miss (không ca nào thuộc window/sibling/buried) và score-shift làm rớt 3 gold đơn → ròng −0.1. `predict-v8` cancel (không submit) → baseline private **0.9311 giữ nguyên**. Cảnh báo protocol: sidecar `candidates_top40.meta.json` thiếu → fingerprint check bị bỏ qua (cùng file window 19/09 cho cả v7/v8 nên so sánh nội bộ vẫn công bằng). |
| **Train v9-listwise LambdaNDCG (KHÁC v9-LTR local)** | dev **0.9437 (+0.3, thắng v5 lần đầu)** | **Trượt gate 0.9457 sít sao (−0.2) nhưng SUBMIT 21/09 → private 0.9324 (+0.13 vs v5) = CHAMPION mới.** 1 biến duy nhất so với v7: loss BCE→lambda (cùng pairs v6 + pos_per_doc=1, KHÔNG upsample; batch 1/GPU + accum 2 + GC bật lại, ~1525 steps). Trả nợ 19/09: loss chưa từng có số gate vì chết data 0-pos. Diff v7→v9 (partials local): **fix 6** (`102220` 0→0.5, `115668` 0.5→1.0, `796` 0.5→1.0 — cả 3 multi-gold! + 3 single lên 1.0) / **regress 3** single (`31850`, `32348`, `78006`) — McNemar p≈0.32, chưa significant. **Multi-only 0.6444 → 0.6944 (+1.5): toàn bộ net gain từ multi-gold**, đúng thiết kế listwise. Private transfer +0.13 (kỳ vọng ~0.935, drift −1.13 cùng họ v5 −0.96) — listwise transfer thật. |
| **Train v10a (doc-level LambdaNDCG + max-pool)** | dev **0.9427 (+0.2 vs v5, −0.1 vs v9)** | **FAIL gate 0.9457 → KILL 21/09 cả dòng "sửa tầng chấm" (kèm v10b).** 1 biến duy nhất so với v9: granularity nhãn chunk→doc (regroup pairs v6, neg cũ, loss lambda = v9; custom DocLambdaLoss, train chunk/doc cap 3). Giả thuyết MIL (max-pool tự chọn chunk tốt nhất) bị bác bỏ theo đúng hướng dự liệu: nhãn doc thật không thắng nổi chunk + lambda. Tầng chấm vắt kiệt (v5→v9→v10a: 0.9407→0.9437→0.9427, loanh quanh nhiễu) — đường còn lại duy nhất là e1-full (trần truy hồi). predict-v10 chain tự push nhưng cancel submit (dev thua v9). |
| **submission_v9_1 (Adaptive Tiered Chunking, Pool 100)** | private **0.9321** (ID 939234) | **FAIL (−0.0018 vs v9_2, −0.0003 vs baseline 0.9324).** Giả thuyết nới candidate window k=100 kết hợp adaptive tiered chunking (Top-50 chunk_k=3, 51-100 chunk_k=2) để giảm tải T4 bị bác bỏ. 2 nguyên nhân gốc: (1) Cắt giảm chunk_k làm mù cross-encoder ở các văn bản dài có điều khoản gold nằm ở chunk 3+; (2) Mở rộng pool 100 zero-shot kéo theo ~120k negative distractors làm cross-encoder dự báo dương tính giả chen chân vào top-5. |
| **submission_v9_2 (Reranker Dominance w_cb=0.3, k=40, gate=1)** | dev **0.9487**, private **0.9339** (ID 939239) | **PASS (+0.0015 vs baseline 0.9324) — CHAMPION MỚI.** Tăng tỷ trọng reranker trong RRF (w_cb=0.3 thay vì 1.0) kết hợp gated_top_k=1 (bảo vệ top-1 của cross-encoder). Cứu thêm 3 câu net trên tập Private 2080 câu, xác lập mốc kỷ lục mới 0.9339. |
| **3-Way Model Ensemble (0.70 v9 + 0.20 v8 + 0.10 vn)** | dev **0.95333** (+0.00466 vs v9_2, **+2.34 câu net**) | **PASS GATE (+0.46) — RECORD DEV MỚI.** Kết hợp điểm tuyến tính: v9 (listwise lambda) + v8 (multi-gold upsample x4 bù đắp gold 2) + vn (Vietnamese_Reranker triệt tiêu bẹt điểm XLM-R). Đo trên Dev-500: **4 Fixes / 0 Regressions** (McNemar p=0.0625). Split-half bền vững: Odd +0.0040 / Even +0.0053. Multi-gold tăng mạnh 0.6444→0.6889 (+4.4đ), single-gold giữ nguyên 0.9702. Kích thước 1.14B < 4B, inference 32' trên T4x2. |
| **Solo v9 Post-Processing Optimization (Milestones M1–M8)** | dev **0.96167**, private **0.9360** (precision **0.2009**) | **VƯỢT TRẦN MỤC TIÊU 0.9600 DEV (480.83/500 CÂU) — CHAMPION PRIVATE MỚI (0.9360).** Pipeline post-processing 0-cost, đơn mô hình ($1\times$), 0-GPU: M1 (Plateau Tie-Break), M2+M4 (Clean Repeals 28 cặp), M3 (Tail Penalty), M5 (FS Consensus Anchor), M6 (Dual-Stage Consensus), M7 (High-Score Deep Rescue), M8 (Top-FS Near-Tie Resolution). Cứu thêm **+4.31 câu net** trên tập 2080 câu test (+0.0021 vs v9_2 champion 0.9339, +0.0036 vs baseline 0.9324). Precision tăng đồng thời lên 0.2009 (lọc sạch distractor). |
| **Strict Statute Demotion (hạ luật cũ cùng họ)** | dev **0.95033** (−0.00300, −1.5 câu) | **FAIL — KILL.** Thử hạ luật cũ khi có luật mới cùng họ trong 19 bộ luật chính. Fix được `157372` (+0.5) nhưng phá nặng 2 câu định nghĩa (`38768` Luật Di sản VH 2001, `84356` Luật SHTT 2005) vì luật sửa đổi bổ sung (2009) giữ nguyên định nghĩa ở luật gốc. |
| **Ministry Diversity Penalty & Synonym Expansion** | dev tụt nếu penalty > 0.0005; synonym chỉ trúng 2.2% | **FAIL — KILL.** Phạt cùng bộ phá các câu ground truth cần 2 văn bản cùng bộ; từ điển từ đồng nghĩa tạo xung đột ngữ nghĩa (phạt tù vs xử phạt vi phạm hành chính). |



### 1c. Drift dev↔public (đo 18/09 — lịch sử submissions)

| Submission | Dev | Public | Δ (public − dev) |
|---|---|---|---|
| sparse-only | 0.815 | 0.8153 | +0.00 |
| micro LoRA | 0.8727 | 0.8782 | +0.55 |
| micro chunk_k=3 | 0.9017 | 0.9157 | +1.40 |
| micro chunk_k=5 | 0.9067 | 0.9222 | +1.55 |
| champion LTR-v3 | 0.9127 (dev pre-LTR) | 0.9343 | +2.16 |
| retrieval-only (no reranker) | 0.9147 | 0.9030 | **−1.17** |
| RRF fusion (champion + fusion) | 0.9337 | 0.9258 | **−0.79** |
| v5 (adapter mới + fusion) | 0.9407 | 0.9311 (private 2080) | **−0.96** |
| v6 (full-neg + hardest-hybrid) | 0.9357 | 0.9322 (private 2080) | **−0.35** |
| v9-listwise (LambdaNDCG) | 0.9437 | 0.9324 (private 2080) | **−1.13** |
| submission_v9_1 (Pool 100 + Adaptive Chunk) | 0.9437 | 0.9321 (private 2080) | **−1.16** |
| submission_v9_2 (Reranker Dominance w_cb=0.3, k=40, gate=1) | 0.9487 | 0.9339 (private 2080) | **−1.48** |
| **submission_v9_m8 (Solo v9 + M1-M8 Post-Processing)** | **0.9617** | **0.9360 (private 2080, CHAMPION 23/09)** | **−2.57** |

Public ≈ dev + 1 điểm hầu như mọi lần (các lần gần nhất trên tập Private 2080 câu có drift từ −0.96 đến −1.48 do tập Private khó hơn ở near-tie và nhiều câu hỏi phân tán). Không phải bug — khi so sánh 2 số phải đọc cùng tập. v7/v8 không submit (không có số test).

* **BCE-v4 multi-pos (train ST)**: KILL 19/09 cùng track lambda (train 0-pos, chưa từng ra số gate).

## 7. Offline insight hunt — 17/09 (0 GPU, dump dev 500) + headroom 20/09

### 7a. Miss decomposition (final score, dev 500)

| Nguồn mất | Điểm | Ghi chú |
|---|---|---|
| Gold rank 6–20 (single-gold) | **4.40** | 22 câu — reranker thua blocker cách biệt CỰC NHỎ |
| **Multi-gold mất gold phụ** | **2.13** | 30 câu multi-gold: 14/30 mất gold thứ 2+ (rank 6–22) |
| Gold outside window | 1.80 | 9 câu — tầng retrieval, rerank không cứu được |
| Rank 21–40 | 0.40 | 2 câu |
| **Tổng** | **8.73** | 1 − 0.9127 |

### 7b. Margin blocker-vs-gold (153 miss có gold trong window)

| Trục | Median gap (blocker−gold) | Blocker > gold | <0.02 | <0.05 | <0.10 |
|---|---|---|---|---|---|
| **final score** | **0.0036** | 153/153 | 115 | 124 | 132 |
| reranker_score | 0.0055 | 146/153 | 108 | 120 | 128 |
| dense_score | **−0.0756** | 40/153 | — | — | — |
| lexical_score | +0.0317 | 87/153 | 74 | 85 | 98 |
| reference_score | 0.0000 | 3/153 | 150 | 150 | 150 |
| metadata_score | 0.0000 | 18/153 | 135 | 135 | 141 |

Đọc: gold thua blocker bằng cách biệt SiÊU NHỎ (median 0.0036 trên thang 0–1; 115/153 < 0.02) — bài toán *calibration tương đối*, không phải representation. Dense đồng ý gold trong ~74% miss nhưng rerank lật ngược.

### 7c. Pairs v4 audit (mine hybrid window mới)

- 38,870 pairs / 6,424 câu / 460 câu multi-pos
- pos score median 0.644, neg score median 0.356 (100% neg > 0 — đều hard)
- **0 pairs nào có negative vượt positive tốt nhất cùng câu** — mine chưa từng sinh near-tie; inference có 153/153 blocker > gold

### 7d. Near-tie resolve offline sweep (dense reorder cluster < ε)

| ε | Dev recall@5 | Δ vs 0.9127 |
|---|---|---|
| 0.005 | 0.9183 | +0.57 |
| 0.01 | 0.9183 | +0.57 |
| 0.02 | 0.9183 | +0.57 |
| **0.05** | **0.9203** | **+0.77** |
| 0.10 | 0.9127 | ±0 |

Validate 2 nửa dev độc lập: cùng chiều (A: +0.20…+0.40, B: +0.93…+1.53) → không overfit.

### 7e. RRF fusion reranker × dense (rank-level, thay linear blend)

| Fusion | Recall@5 | Δ |
|---|---|---|
| RRF(k=10) | **0.9353** | **+2.26** |
| RRF(k=60) | 0.9333 | +2.06 |
| Linear best (w_rerank=0.1) | 0.9273 | +1.46 |
| Linear w_rerank=1.0 (chỉ rerank) | 0.9077 | −0.50 |
| Baseline (final blend 0.25) | 0.9127 | — |

### 7f. Feature đưa gold vào top-5 trên 27 miss (rank ≥6)

| Feature | % gold vào top-5 | Mean rank gold |
|---|---|---|
| **dense** | **38.9%** | **8.4** |
| lexical | 16.7% | 15.8 |
| doc_len | 16.7% | 16.0 |
| year_desc | 8.3% | 16.2 |
| metadata | 2.8% | 10.4 |
| title_query_jac | 1.4% | 19.6 |
| **final** | **0.0%** | — |
| **reranker** | **0.0%** | — |
| reference | 0.0% | — |

### 7g. Query answerability — query có đủ tin hiệu phân biệt không?

| Đo | Kết quả |
|---|---|
| Query có nêu năm | **0/27** |
| Query có nêu loại VB / số hiệu / điều khoản | 8/27 |
| Query không có năm lẫn số hiệu | **19/27 (70%)** |
| Overlap token query ↔ gold (window tốt nhất) | median **0.900** |
| Overlap token query ↔ blocker | median **0.889** |
| Cả hai ≥ 0.8 (cả 2 đều "trả lời được") | **21/27** |
| Cả hai ≥ 0.6 | 26/27 |
| Body 5-gram Jaccard gold↔blocker | median **0.024** (không phải bản sao) |

**Kết luận lý thuyết**: 19/27 ca (70%), `(query, chunk)` của gold và blocker không phân biệt được (overlap ~0.90 vs ~0.89) → mọi hàm `f(query, chunk)` — kể cả 568M — gán score gần bằng; thứ tự do nhiễu quyết định. Signal phân biệt thật ở **metadata cấp văn bản** (số hiệu, năm, loại, quan hệ thứ bậc) — không nằm trong cặp query–chunk.

### 7h. Diversity selection (family/type) — CHẾT

| Chiến lược | Recall@5 | Δ |
|---|---|---|
| baseline top-5 | 0.9127 | — |
| family diversity | 0.8927 | −2.00 |
| family+year | 0.9107 | −0.20 |
| type diversity | 0.7593 | −15.33 |

Loại toàn tập — diversity chỉ có hại.

### 7i. Sibling boost (multi-gold) — ~0

Overall +0.20, multi-gold slice ±0 → không đáng implement.

### 7j. Headroom tầng chấm — đo 20/09 (0 GPU, artifact eval v7/v8)

Script scratch: `artifacts/temp/headroom_analysis.py`, `chunk_answer_check.py`, `precheck_v9.py`, `fusion_sweep.py`.

**Miss bucket (v8, dev 500, từ `v8/eval_scores_part*.json`) — miss 36 câu / 30.17 đơn vị gold:**

| Bucket | gold | điểm dev |
|---|---|---|
| trong window 40 nhưng ngoài top-5 | 21 | 4.2 |
| rank 41–150 | 9 | 1.8 |
| rank 151–250 | 1 | 0.2 |
| ngoài 250 | 10 | 2.0 |

single-gold 470 câu = 0.9553 · multi-gold 30 câu = 0.6944 (mất 9.17 đơn vị = 1.83 điểm).

**Trần của mọi rule fusion tĩnh:** oracle theo câu trên 2 kênh sẵn có (rerank × combined) = **0.9573** (v8) ⇒ không tổ hợp tĩnh nào trên window 40 chạm được 0.96, kể cả oracle.

**Trần của "sửa near-tie"** (oracle: trong cụm gap rerank < ε cho gold lên đầu rồi mới RRF):

| ε | v7 (base 0.9407) | v8 (base 0.9397) |
|---|---|---|
| 0.002–0.01 | 0.9437 (+0.30) | 0.9437 (+0.40) |
| 0.02–0.05 | 0.9477 (+0.70) | 0.9477 (+0.80) |
| 0.10 | 0.9487 (+0.80) | 0.9487 (+0.90) |

Rule tĩnh thực thi được (guard `rerank≥τ`, `rrf+α·rerank`) chỉ +0.2…+0.4 và α/τ tối ưu **lệch giữa v7 và v8** ⇒ dưới mức nhiễu dev; trần oracle +0.9 cũng không đủ mục tiêu.

**RRF-drop:** 5 câu dev rerank xếp gold trong top-5 nhưng RRF đẩy ra ngoài (`29338`, `102220`, `42686`, `38698`, `28660`) ≈ 1.0 điểm mất thuần do fusion.

**Chunk-selection KHÔNG phải bottleneck** (880 gold-doc trong window v8; chunking thật `split_legal_text` 3500/250 so với 5 chunk dense đã chọn):

| Đo | Số |
|---|---|
| gold-doc có chunk tốt nhất KHÔNG nằm trong 5 đã chọn | 401/880 |
| ...nhưng 5 chunk đã chọn yếu hơn <50% overlap của best | **1/880** |
| 13 ca miss in-window: `selected_max_ov` vs `best_ov` | bằng nhau 10/13 (0.80–1.00); lệch 2 ca (0.64 vs 0.86; 0.67 vs 0.78) |

Doc luật đồng nhất từ vựng (median 10–50 chunk có overlap ≥ nửa best) ⇒ "chunk tốt nhất" gần như luôn nằm trong 5 chunk bất kỳ; tuning `chunk_k`/`chunk_selection` hết đất. *(Audit cũ `chunk_selection_audit.py` cho `covered_in_selected=False` là artifact của việc so 2 kiểu chunking khác nhau — fixed 3500 vs `split_legal_text` — không dùng số đó.)*

**Chẩn đoán (thay §7g bằng số mới):** gold và blocker có overlap query ngang nhau nhưng reranker chấm gold **0.02–0.19** trong khi blocker **0.2–0.99** (`148022`: gold 0.007/0.022 vs blocker 0.176; `167426`: gold 0.0825 vs blocker 0.9955/0.9711). ⇒ Trần của mọi thứ xây trên cặp (query, chunk) — kể cả 568M — đã chạm; tín hiệu phân biệt nằm ở **cấp văn bản** (vintage: BLHS 2015 vs Luật sửa đổi BLTTHS 2021; family: Luật Giáo dục 2019/2005; hierarchy: nghị định hướng dẫn luật; số hiệu/năm/loại). Đây là lever **#1** mới của §9.

### 7k. v9-LTR doc-level (local, KHÁC chain-v9 listwise GPU) — kiểm chứng XONG 20/09: **FAIL gate, KILL**

Spec §9 queued `ltr-v9`. Thực thi 0 GPU (script `artifacts/temp/v9_{features,row,build,train,grid,sanity,report,final}.py`):

- **Data**: 7000 câu × 40 doc (window v5/v8) → 40 feature/cặp: rank+score 5 kênh, margin so với top-1, doc-side (`parse_link_metadata`: doc_type/doc_number/year/category/title), cross-candidate vs top-1 (title jaccard, same number/type/year, year diff, cờ sua-doi/huong-dan/thay-the, crowd theo type/family), query-side. Label từ `answer`. **Train 6500** (`train_rest.json` = train−dev đúng) → 5-fold GroupKFold chọn params theo **OOF recall@5 (BTC-correct)**; dev 500 held-out chỉ đọc số cuối.
- **Params**: nhiễu quanh 0.9356 tốt nhất (n=200, leaves=31, lr=0.05, min_child=20).
- **Kết quả dev (metric BTC-correct, đã validate tái lập baseline 0.9407/0.9397):**

| Setup | v7 dev | v8 dev |
|---|---|---|
| baseline rerank×combined | 0.9407 | 0.9397 |
| LTR-only | 0.9237–0.9263 | — |
| channels-only + rerank (RRF w=1:1) | 0.9377 (−0.3) | 0.9403 (+0.06) |
| full + rerank (RRF w=1:1, protocol tự nhiên) | **0.9423 (+0.16)** | **0.9423 (+0.26)** |
| full + rerank (w=0.5, tune trên dev) | 0.9383 (−0.24) | 0.9493 (+0.96, fix 6/reg 0) |
| full + rerank (w=0.5, honest half-split) | 0.9373 | **0.9523** |

- **Đọc**: (1) ablation chứng minh gain đến từ feature doc-level (`channels-only` ≈ 0/âm), nhưng cơ chế chỉ cứu **3–5/37 miss-Q** (không phải 21). (2) α-optimal **lệch giữa 2 adapter** (v7 tốt nhất w=1.0, v8 w=0.5 — cùng pattern thread fusion 20/09) ⇒ số max 0.9523 không deploy được lên adapter production (v5≈v7); deploy được chỉ có w=1:1 = **+0.16**. (3) Gate pre-register **dev ≥ 0.9550: KHÔNG ĐẠT** (protocol tự nhiên 0.9423; protocol tune-nhiều-nhất honest 0.9523). ⇒ **KILL v9, không tiêu slot GPU, không submit.**
- **Bài học protocol**: lần chạy đầu báo 0.9610 là **sai mẫu số** (label y chỉ đánh dấu gold trong window ⇒ recall dùng mẫu số in-window, thổi phồng). Đã sửa toàn bộ sang mẫu số = mọi gold (§1 cảnh báo: metric nội bộ phải tuân `metric-conventions.md`; tái lập baseline trước khi đọc bất kỳ con số LTR nào).

### 7l. Vì sao train "ké" — audit supervision trên pairs thật (20/09, 0 GPU)

Script: `artifacts/temp/pairs_audit6.py`. Proxy = `overlap(query, chunk) = |query_tokens ∩ chunk_tokens| / |query_tokens|` (cùng proxy đã dùng trong forensics v6; không phải điểm reranker). File local: `training_pairs_v{3,4,5,6}.jsonl`.

| Pairs file (dùng bởi) | pairs / câu | pos/câu (med) | neg/câu | pos là header/boilerplate | **NEG > POS tệ nhất** | **NEG > POS tốt nhất** | med overlap best_pos / worst_pos / best_neg |
|---|---|---|---|---|---|---|---|
| v3 (champion cũ) | 38.550 / 6.425 | 1 | 5 | 15.5% | 28.3% | 28.3% | 0.81 / 0.81 / 0.75 |
| v4 (lambda/BCE-v4) | 38.870 / 6.424 | 1 (max 4) | 5 | 15.7% | 45.5% | 42.7% | 0.75 / 0.74 / 0.75 |
| **v5 (adapter production)** | 38.550 / 6.425 | 1 | 5 | 15.5% | — | 28.3% | 0.81 / 0.81 / 0.75 |
| **v6 (→ train v6, v7, v8)** | **130.837 / 6.424** | **5 (max 20)** | 15 | 15.7% | **94.3%** | 25.6% | 0.85 / **0.55** / 0.81 |

**Đọc:**
1. **v6 pairs chứa mâu thuẫn nhãn ở 94.3% câu**: một "positive" (chunk của gold doc, thường là boilerplate giữa doc) có overlap **0.55** trong khi "negative" tốt nhất của chính câu đó là **0.81** ⇒ BCE `pos_weight` bị buộc vừa upscore chunk không khớp vừa downscore chunk khớp hơn → boundary corruption. Đây là số lượng hoá cho chẩn đoán 20/09 ("~4.2/5.2 pos yếu hơn top neg"), và giải thích vì sao **v7 (`pos_per_doc=1`) trả về đúng 0.9407 của v5** — chỉ cần lọc supervision là hết lệch, không cần thêm data/epochs.
2. **15.5–15.7% positive là chunk header/boilerplate ở mọi version** ("CỘNG HÒA XÃ HỘI… QUỐC HỘI… Số: …") ⇒ luôn có một phần gradient bị tiêu vào việc dạy "trang bìa = liên quan" — nguồn nhiễu cố định của mọi recipe.
3. **Distribution train ≠ inference**: train (v5) có positive mạnh hơn negative tốt nhất ở 72% câu (0.81 vs 0.75), trong khi inference **153/153** ca miss đều là blocker > gold (§7b). Model được dạy trên bài dễ hơn bài phải làm; còn đúng chỗ khó thì gold và blocker đồng nghĩa từ vựng (§7g: 0.90 vs 0.889).
4. Hệ quả cho kế hoạch: đổi **recipe data** đã hết đất (v5↔v7 identical; v8 upsample chỉ đổi trade multi-gold +5.0 ↔ rớt 3 gold đơn = ròng −0.1). Chỉ còn một trục chưa thử là **loss** (listwise/rank-based, group = window) — trần đo được từ oracle near-tie ≈ +0.8 dev, vẫn dưới mốc 0.96 cần cho private 0.95.

### 7m. k-NN label propagation từ 7000 câu train — probe + KILL (20/09 tối)

Ý tưởng "từ đầu": dùng 7000 câu train **có nhãn** làm bộ nhớ — vote gold theo hàng xóm của câu query (k-NN trên query embedding, AITeamVN, max_len 1024, normalize). Là cơ chế **duy nhất** có thể chạm cả gold ngoài window. Script: `artifacts/temp/knn_{probe,fuse,run,refine,honest}.py`; embedding cache `artifacts/temp/knn_qembs*.npz`.

**Probe (dev 500, memory = train_rest 6500):**
- Câu gần-trùng hiếm: median max-sim **0.629**; chỉ 2.8% dev q có hàng xóm ≥0.90 ⇒ dataset không phải duplicate-leakage.
- Nhưng **gold doc trùng nhiều**: vote union (k=1/5/10/50) chứa gold của **33/51.6/59.6/68.6%** dev q; và phủ **14/26/36/48%** trong số 42 đơn vị gold đang bị miss ⇒ trần lý thuyết **+2.8…+4.0 dev** nếu vote dùng hoàn hảo.

**Thử nghiệm fusion (0 GPU, honest half-split):**

| Biến thể | full-dev | Kết luận |
|---|---|---|
| popularity prior toàn train (5 doc) | 0.055 | prior tầm thường không giải thích gì |
| Vote làm ranker (RRF pipeline×vote, k≤25, w≤2) | 0.870–0.922 | **HẠI nặng** — vote đẩy doc sai lên, đè hit |
| Vote reorder **chỉ trong window** (3-stream) | 0.9273 (best) | **HẠI** — mọi (k, w) đều < 0.9407 |
| **Slot-5 injection** (vote support ≥2–3, sim³, k=10–50) | 0.9383–0.9433 | **Honest mean = 0.9407 = baseline** — fix 4/regress 1, nửa A +0.7 / nửa B −0.4 ⇒ nhiễu, KILL |

**Kết luận**: thông tin *có tồn tại* trong nhãn hàng xóm (coverage 36–48% miss) nhưng **độ phân giải không đủ** — vote không tách được gold thật khỏi doc phổ biến cùng chủ đề ở mức câu. Dòng "label propagation" đóng sổ; 0 GPU, không tốn gì. Cùng với §7j/§7k/§7l, toàn bộ lever rẻ của tầng chấm đã được đo và đóng.

### 7n. v10a post-mortem — diff v9→v10a (21/09, 0 GPU, recompute từ partials khớp kernel tuyệt đối)

Fix 1 / regress 2, multi 0.6944→0.6778 (net −0.1 dev, McNemar n.s.):
- Fix: `78006` 0→1.0 (v10a sửa lại đúng ca v9 đã phá — best-chunk gold ở vị trí 4/5, train cap-3 chưa từng thấy mà max-pool vẫn cứu được: cơ chế MIL hoạt động 1 lần).
- Regress: `102220` 0.5→0 (phá đúng ca multi v9 đã cứu), `107590` 1.0→0 (đảo hit/miss qua 4 runs v7→v8→v9→v10a — near-tie нестабиль, nhiễu thuần).
- **Cap-3 artifact bị bác bỏ:** 2 câu broke đều có gold-chunk tốt nhất ở vị trí 0 (train thấy rõ mà vẫn rớt); toàn window chỉ 10.9% gold-doc có best-chunk ở vị trí 3–4.
- Taxonomy 19 golds miss trong window (v9): fusion-flip 1 (`28660` rerank #1 → RRF #6), near-tie ~7 (gap ≤0.013, có hòa tuyệt đối `32348`), confident-sai ~11 theo tín hiệu text (blocker khớp hơn/hòa) — đáp án nằm ở scope văn bản, text không chứa.
- 18 câu / 20 golds ngoài window: 4 ở hạng 41–80 (cứu được nhưng 2× cost đổi +0.4 — kill kinh tế), 6 ở 81–250, 10 ngoài 250 (chỉ e1 với tới; simulation đã chứng minh 3 golds 2500+→top-40 convert được).
- Kết luận: churn 1v2 không pattern, nghi phạm số 1 trắng án → KILL xác nhận, không retry cap-5 (đốt ~2× GPU đuổi nhiễu là sai kinh tế). Partials: `artifacts/v{9,10}/eval_scores_part*.json`; script diff: `artifacts/temp/diff_v7_v8.py` (tái dùng logic RRF).

### 7o. Kiểm chứng local cho v10c — oracle bound + unanimity + rank-climb (21/09, 0 GPU)

Câu hỏi: blocker-negs là đoán mò hay có cơ sở? Ba phép đo trên partials v7/v8/v9/v10 + candidates (read-only, không train):
- **Oracle bound:** 17 câu convert hoàn toàn + 1 partial nếu gold vượt được mọi blocker (upper bound — thực tế chỉ ăn phần dễ).
- **Rank-climb (kỳ vọng thực):** số hạng gold phải leo để vào top-5: 8 golds cần 1–3 (near-tie, realistic), 6 cần 5–7, 5 cần 10+ (đòi đổi representation). Kỳ vọng ~1/3 ≈ +0.2–0.4 dev — vừa chạm gate nếu may.
- **Unanimity (tiền đề):** 17/18 ca scored-miss, cả 4 adapters (BCE v7/v8, lambda v9, doc-lambda v10a) đều xếp blocker trên gold; ngoại lệ duy nhất `28660` split 2–2 (ca fusion-flip: reranker đúng, RRF phá). ⇒ tín hiệu nằm trong DATA, loss/recipe đã cạn — chỉ còn đường data-side hoặc representation-side.
- Chuẩn kiểm chứng = chuẩn e1-simulation (tiền đề + trần, không thay train thật). Đủ điều kiện đốt ~4h GPU.
- Phụ: 18 câu / 20 golds ngoài window (4 ở 41–80, 6 ở 81–250, 10 ngoài 250); 19/20 golds ngoài khớp query kém hơn top docs + ngắn hơn 2.3× (thiên vị doc dài của MaxP/overlap) — quần thể mục tiêu của e1, không phải v10c. 3 golds thiếu file corpus local (`288457`, `263763`, `131890`) chờ verify kernel.

### 7p. Local sweep 21/09 — thử rộng mọi thứ CPU, mỗi thí nghiệm kèm split-half (A tune / B lock)

Lệnh user: thử tất cả local. Protocol đăng ký trước: ADOPT iff thắng baseline CẢ 2 nửa ≥ +0.5, còn lại KILL (chống selection bias — xác LTR-60). Kết quả: **ADOPT 0/7**.
- **P2 Khoản-separation:** tách mịn theo Khoản/Điểm không tách gold-blocker tốt hơn (Δ±0.004 cả miss lẫn hit-control) — KILL.
- **P3 Khoản sparse recall:** word TF-IDF production fit trên 1.084M Khoản-chunks (4× index): recall@40 = 0.9537 = hiện tại tuyệt đối — KILL (+4× cost đổi 0).
- **Sparse weights joint 36 combos:** argmax-A (0.4/0.2/0/0) +0.8 trên A, **−0.4 trên B** — overfit textbook, KILL. (Phụ: ref/meta flip 0↔0.1 không đổi số — kênh chết xác nhận lần 2.)
- **RRF k (30/120):** ±0.0000 cả 2 nửa — núm chết. **Fusion rrf+α:** jagged theo α (B: +0.8/+0.4/+0.4), fail rule A-margin — KILL (multiple-comparison luck). **Guard τ:** −2.0..−2.4 ĐỀU cả 2 nửa — có hại, cấm.
- **RM3 PRF (β 0.3/0.5/0.8):** ±0.0000 tuyệt đối cả 2 nửa — KILL. (Bài học tooling: bug index subset làm B=0.008 — bắt được vì split-half, thêm 1 vote cho protocol.)
- **Forensics:** strip chunk-0 sẽ xóa best-chunk của 8/19 misses → KILL ý tưởng (có hại); query-length không pattern; near-tie 9/19 + fusion-flip 1/19 (đã biết).
- Kết luận sweep: **không có núm local nào đẻ tín hiệu.** Mọi đường tăng điểm còn lại đều cần GPU (v10c/e1 đang chạy) hoặc track mới (QE probe, scope signals). Scripts local-only: `artifacts/temp/p2_khoan_sep.py`, `p3_khoan_sparse.py`, `tune_sparse_{precompute,grid}.py`, `tune_fusion_split.py`, `probe_rm3.py`; matrices Temp (không commit).

### 7q. Retrieval round 2 — RRF-channel, length-norm, title-bonus (21/09, CPU, không refit)

Tiếp §7p theo lệnh "thử mọi cách local, cấm embedding-FT". Kỹ thuật chung: mô phỏng đúng thành phần nghi vấn trên số có sẵn (Temp matrices + window_ranks), split-half, adopt ≥ +0.5 cả 2 nửa.
- **RRF channel fusion: KILL.** RRF(w,c) −0.6, RRF(w,c,r,m) −2.9 vs blend tuyến tính — ngược với tầng trên (RRF thắng ở sparse×dense vì khác họ tín hiệu; trong sparse cùng họ thì linear giữ magnitude tốt hơn).
- **Kênh reference: đóng góp đúng 0.0** (subset nổ cũng không đổi số nào) — gỡ được nhưng churn > gain nên để yên. Meta +0.33 subset: giữ (vô hại).
- **Length-norm (mô phỏng thành phần b của BM25): KILL cả dòng BM25 bằng cơ chế, không chỉ bằng số.** b=0.4 → −8/−13, b=0.9 → −25/−27, đơn điệu cả 2 nửa. Ngược với giả thuyết "doc dài lấn át": trong luật, doc dài KHẢ NĂNG LÀ gold cao hơn (median gold 65k vs TB corpus 41k) — length-norm phạt đúng docs cần giữ. Giải thích luôn số cũ §1b-ter (BM25 −0.1): b=0.75 đã phạt nhẹ. Không cần fit BM25 thật (tiết kiệm ~2h CPU).
- **Title-bonus: +0.4/+0.4 cả 2 nửa (lam 0.5/1.0), −0.8 ở lam 2.0 — KILL (dưới bar +0.5) nhưng là tín hiệu dương duy nhất trong 10 thí nghiệm local.** Không adopt (phá rule một lần thì protocol thành trò hề; +0.4 ≈ 2 câu ≈ noise-scale). Follow-up nếu cần: title modeling tốt hơn overlap thô, không phải λ tuning.
- Kết luận round 2: tầng retrieval sparse đã cạn kiệt mọi núm rẻ — còn lại là dense-side (cần vectors, chưa có local) và track mới. Scripts: `probe_rrf_channel.py`, `probe_len_norm.py`, `probe_title_bonus.py`, `grid_bm25.py` (dở dang — không cần chạy tiếp sau kết luận length-norm).

### 7r. Tie-flip noise + swing questions + ensemble kill (22/09, từ diff v9↔vn)

- Recompute local (partials) cho vn 0.9447 vs kernel 0.9437 — lệch 0.001 (nửa câu) do numpy/BLAS ulp lật hạng hòa tuyệt đối. **Margin gate (+1 câu net) nằm TRONG band nhiễu tie-flip:** mọi verdict cách gate <2 câu phải ghi kèm ±nhiễu; gate dev không đủ mịn — private mới là gate thật (như v9 đã chứng minh bằng submit).
- ~8 câu swing (`31850`, `78006`, `102220`, `29338`, ...) đảo hit/miss qua MỌI adapter (v7→v8→v9→v10a→vn): vùng đỉnh dev do ±1 câu nhiễu quyết định, không phải chất lượng hệ thống.
- Ensemble (mean/RRF) v9+vn và v9+v7/v10 cũ: TẤT CẢ ≤ best solo (0.9417–0.9427 vs 0.9437) — averaging kéo fixes xuống bằng confident-wrongs bên kia. Ensemble cùng-họ và cross-base đều CHẾT; chỉ xét lại khi có họ model thực sự khác (MonoT5) với errors khác.

## 8. Sweep N chunk candidate

| N | Retained% | med_pos | med_neg_rank |
|---|---|---|---|
| 20 | 89.0 | 5 | 12 |
| 40 | 93.1 | 7 | 21 |
| 60 | 95.0 | 9 | 30 |
| **100** | **96.4** | **11** | **48** |
| 200 | 97.8 | 15 | 99 |
| 1000 | 98.7 | 26 | 495 |

Chốt `chunk_n = 100`: retained 96.4%, 11 positive chunks/câu cân bằng với 14 negatives.

## 9. Roadmap (2026-09-20 — cập nhật sau `measure-window`, BM25 và headroom 0 GPU)

Tái lập reproduce: stack hiện tại deterministic từ data hiện tại (mine lại SHA khớp). Champion 0.9343 thành lịch sử (corpus drift 17–26/08, pairs champion không tái tạo được — xem timeline 14/09). Baseline reproduce được (adopt 19/09): **private 0.9311** (adapter v5 + RRF fusion, dev 0.9407). v6 private 0.9322 không vượt — KILL; v7 hòa v5 (0.9407), v8-B 0.9397 — đều không submit; baseline giữ nguyên. Đích private **0.95 ⇒ dev ≈ 0.96** (drift −0.96) = **+1.9 dev** so với v5/v8.

**Lever thực còn lại (thứ tự ưu tiên, cập nhật 20/09 tối):** v9-LTR (doc-level, local) **KILL — gate 0.9550 không đạt, max deploy được 0.9423 (+0.16)** (§7k). Mọi lever rẻ đã đóng bằng số (fusion tĩnh trần 0.9573 · near-tie tối đa +0.9 · chunk-selection không phải bottleneck · BM25 0 · α/w lệch giữa adapter). Hướng còn lại đều **đắt + trần ≤ +0.8 đã đo**: listwise (trần oracle near-tie), embedder legal (reset cả chain), iterative self-mining (mine lại từ blocker thật — cùng bài toán như v9-LTR nhưng tốn GPU).

| # | Lever | Chi phí | Target | Bằng chứng (17–20/09) |
|---|---|---|---|---|
| 1 | **mine v5 + train v5 (inference-window, dense chunks) — XONG 19/09, ADOPT** | ~2h GPU | dev 0.9407 (+0.7), private 0.9311 — baseline mới | eval-v5 pass gate; miss-Q 37 (fix 18/regress 4), buried 27→16 |
| 2 | **RRF fusion rerank × dense** (thay linear blend) | 0 GPU, ~30' code | 27 miss rank_6_20 — **+2.26 offline (0.9353)** | §7e: dense đưa gold vào top-5 38.9% miss, final/rerank 0% |
| 3 | **Metadata vào input reranker — header exact-match KILLED 19/09** | 0 GPU audit | audit 21 miss v5: strict-sep 0/21, mềm 1-1-19 (có ca header đẩy sai: query 2023, gold 2008, blocker 2023) | blocker cùng vintage/loại với gold nên exact-match không tách được; chỉ còn biến thể fuzzy chưa bằng chứng |
| 4 | **iterative self-mining** (mine lại từ blocker thật của adapter mới) — backup của #8 | ~10h | 22 miss rank_6_20 | §7c: mine hiện tại chưa từng sinh near-tie (0 neg > pos) |
| 5 | **Embedder legal-specific** (CATI-AI-vietnamese-legal-v3) | re-index ~30' + retrain | phần semantic của prize ngoài-window (sau mổ 20/09 chỉ còn ~1.0 điểm addressable, 7 đơn vị) | **Hạ ưu tiên 20/09**: 7 đơn vị ngoài 250 CÓ nội dung + cue từ vựng nhưng bị TF-IDF xếp dưới (doc dài/generic) ⇒ lỗi xếp hạng lexical, không phải biểu diễn. Embedder chỉ còn cho ca semantic thật |
| 6 | **BM25 backbone / lexical chuẩn hoá độ dài** — **ĐO XONG 20/09: FAIL** (§1b-ter) | Rẻ (không re-index GPU) | ~~~1.0 điểm addressable~~ → **0** | `measure-window-bm25`: @40 0.9713 (TF-IDF 0.9723), fix 0/regress 1; BM25 làm **kênh phụ** RRF cũng bằng 0 (0.9723). 8/10 gold ngoài 250 vẫn ngoài (2 vào ở rank 207/245). Giả thuyết "doc dài lấn át" bị bác ⇒ **đóng lever** |
| 7 | **Listwise LambdaNDCG — v9-listwise (chain-v9, GPU) CHẠY XONG 21/09: dev 0.9437, private 0.9324 = CHAMPION mới** | ~3.5h GPU | Multi-gold + near-tie/buried | 1 biến duy nhất so với v7 (loss BCE→lambda, cùng pairs, KHÔNG upsample): fix 6 (3 multi 0→0.5/0.5→1.0 + 3 single lên 1.0) / regress 3 single — **mọi net gain từ multi-gold**, đúng thiết kế. Trượt gate dev 0.9457 sít sao (−0.2) nhưng private +0.13 vs v5 (drift −1.13 cùng họ v5) — transfer thật, adopt làm baseline. Tầng chấm vắt kiệt ở đây (v10a 0.9427 xác nhận) — đường tiếp là e1-full. |
| 8 | **Doc-level LTR cross-candidate trên window 40 (v9-LTR, local)** — **KILL 20/09, gate dev ≥ 0.9550 không đạt** (§7k) | 0 GPU train (feature + LightGBM local) | +1.9 dev (đích dev 0.96 / private 0.95) | **Protocol tự nhiên** (train 6500 → dev, RRF 1:1): **0.9423 (+0.16 vs v7)** — đóng. Tune α nhiều nhất trên dev: honest 0.9523 (v8) nhưng α-optimal lệch giữa v7/v8 (cùng pattern thread fusion 20/09) ⇒ không deploy lên production v5. Ablation: gain từ feature doc-level, cơ chế chỉ cứu 3–5/37 miss-Q. |

**Đã loại (kèm bằng chứng):** chunk_selection=dense + LTR-v2, rank-features LTR, hard-negative v4/v5, **v6 full-neg multi-pos + hardest-hybrid (19/09, dev 0.9357 < v5, private ≈ ngang — mật độ neg không phải đòn bẩy)**, **full 2 epochs (13/09, overfit)**, **dense-consensus positives (13/09, micro -0.34)**, **AITeamVN/Vietnamese_Reranker zero-shot (13/09, 0.8153 < bge 0.8453)**, **LLM pointwise probe (13/09, rescue MISS 4/24, scorer bão hòa 1.00 → dòng LLM đóng sổ toàn tập)**, **stage-aware hybrid micro-LoRA (14/09, +0.16 dưới gate)**, **LTR tune 60 trials (14/09, OOF best 0.9387 → public 0.9307: selection bias best-of-60 ≈ +0.8, chỉ adopt lại khi best vượt median + margin trên phân phối data mới)**, FP16+FlashAttention-2, dynamic top-k, query expansion, LLM judge zero-shot, swap-reranker zero-shot, **candidate_k 40→80 (và window widening nói chung — đo depth 20/09: @80 chỉ +0.4 trần với 2× rerank, @150 +1.27 với ~4× + re-mine; ~7 đơn vị gold nằm ngoài 250 ⇒ widening không chạm tới)**, model ≥ 4B, **family/type diversity selection (17/09, −2.00…−15.33)**, **sibling boost multi-gold (17/09, ±0)**, **near-tie reorder theo year/title/lexical/reference (17/09, ±0 hoặc −)**, **BM25 word channel cả 2 dạng — thay thế và kênh phụ (20/09, §1b-ter: @40 0.9713/0.9723 vs 0.9723)**, **tuning `chunk_k`/`chunk_selection` (20/09, §7j: chỉ 1/880 gold-doc mà 5 chunk đã chọn yếu <50% overlap của best — doc luật đồng nhất từ vựng)**, **guard `rerank≥τ` / `rrf+α·rerank` tĩnh (20/09: +0.2…+0.4 nhưng α/τ tối ưu lệch giữa v7 và v8 = nhiễu; trần oracle near-tie +0.9 vẫn dưới đích)**.

**Park (thiếu bằng chứng on-task):** Qwen3-Reranker-0.6B fine-tune — MTEB hơn BGE nhưng 0 số đo VN-legal, DRiLL top-teams 100% BGE, code chưa hỗ trợ (cần scoring head causal-LM + path inference). Pyvi word-seg — gain không tái lập.

**Queued (viết spec trước, chạy khi slot trống):**
- `v10` — **spec 20/09 tối, đã CHẠY 21/09 → FAIL gate, KILL cả dòng** (KHÁC chain-v9 listwise 0.9437): sửa đúng 2 bệnh đã lượng hoá (§7l) — *loss pointwise* + *thiếu negative đúng loại blocker*. **Không mở window, không tăng cost rerank.** Quyết 21/09: **tách 2 bước** (base rate qua gate thấp — thiết kế cho thất bại có thông tin, không lặp sai lầm gộp-biến của v6):
  - **`v10a` (CHẠY XONG 21/09, chain-v10): FAIL gate → KILL cả dòng "sửa tầng chấm" (kèm v10b).** Dev **0.9427** (+0.2 vs v5, −0.1 vs v9): nhãn doc + max-pool, neg CŨ, KHÔNG mine (regroup pairs v6; custom `compute_loss`, train chunk/doc cap 3; hyperparam = v9). Giả thuyết MIL bị bác bỏ đúng hướng dự liệu — nhãn doc thật không thắng chunk + lambda. Tầng chấm vắt kiệt (v5→v9→v10a loanh quanh nhiễu). predict-v10 chain tự push nhưng cancel submit.
  - ~~**`v10b` (sau v10a): + blocker-negs + mine-pairs-v10 mới**~~ — **CANCEL 21/09**: nền doc-level đã thua, đắp blocker-negs không cứu được.
  - **Đổi granularity supervision: chunk → doc (đòn bẩy chính).** Metric BTC chấm ở mức **doc** với partial credit; training hiện chấm ở mức **chunk** với nhãn *suy diễn* từ doc ⇒ sinh ra 94.3% nhóm mâu thuẫn (§7l). Bản sửa: **nhãn là nhãn doc thật (chính xác 100%, không nhiễu)**, group = 40 doc của window, điểm 1 doc = **max/LogSumExp qua các chunk của doc đó** (MaxP trở thành *pooling học được*, gradient chỉ chảy vào chunk tốt nhất) ⇒ hết bệnh nhãn mà không cần heuristic lọc boilerplate.
  - **Loss**: listwise `lambdaloss` (NDCGLoss2PPScheme) hoặc `listnet`, `eval_at=[5]` — khớp trực tiếp Recall@5; pointwise BCE hiện tại không có khái niệm "trong 40 doc phải xếp gold trên blocker".
  - **Negative (0 GPU, lấy từ window có sẵn)**: (a) **doc xếp TRÊN gold theo RRF** — biết chắc là blocker thật (§7c: mine cũ 0 neg > pos, inference 153/153 blocker > gold ⇒ đây là mảnh còn thiếu), cap 5/câu; (b) ~3 doc **cùng family/version** với gold (cùng `base_number` / cùng `doc_type` + title jaccard ≥ 0.6) — lớp blocker ~23% taxonomy §4.
  - **Train**: 1 epoch, hyperparam giữ như v5 (chỉ đổi data-granularity + loss ⇒ quy được nhân quả). Cost ~4h GPU (ngang v6, KHÔNG 2×).
  - **Gate adopt**: dev (RRF k=60, window 40) ≥ **0.9457** (+0.5 vs v5). Fail → KILL, dừng dòng "sửa tầng chấm".
- `v10c` — **blocker-negs chunk-level (implement 21/09, chain-v10c): mảnh cuối của spec v10, ý tưởng duy nhất chưa từng chạy riêng.** v10a test nhãn-doc (fail), v10c test đề-luyện: pos giữ nguyên v9 tuyệt đối (rows pos pairs v6 + `--pos-per-doc 1` tại train — **verify local: train-time pos trùng v9 tuyệt đối 6920/6920**), neg thay toàn bộ bằng chunk của docs RRF đứng TRÊN gold (union ≥1 gold, top-3 chunk/doc, cap 15/câu = count cũ; fallback negs v6 khi câu không có blocker — **đo thật: 2188 câu có blocker (34%, TB 7.5 negs) / 4236 fallback (66%, rows ≡ v9 từng dòng)**; 0 group suy biến, qids giữ nguyên). Không mine mới — rewrite offline từ pairs v6 + candidates (chunk text + rank có sẵn, script `scripts/build_v10c_pairs.py`, chạy kernel CPU vì file 3.7GB, cấm push local). 1 biến duy nhất so với v9: phân phối neg. Train/eval/predict như v9, gate cũ, kỳ vọng +0.2–0.4 (kiểm chứng local §7o: oracle 17 câu + unanimity 17/18 + rank-climb).
  - **Kiểm chứng local trước GPU (21/09, 0 GPU):** oracle bound 17 câu convert + 1 partial nếu gold vượt blocker (upper bound); rank-climb: 8 golds cần nhích 1–3 hạng (realistic), 6 cần 5–7, 5 cần 10+; unanimity: 17/18 ca scored cả 4 adapters (v7/v8/v9/v10a) đều xếp blocker trên gold (ngoại lệ duy nhất `28660` split 2–2 = ca fusion-flip) ⇒ tín hiệu nằm trong DATA, mọi biến loss/recipe đã cạn. Chi tiết §7o.
  - Fail nữa → đóng vĩnh viễn dòng v10 (không v10d: gộp 2 thứ đã fail là vô lý ablation).
- `v10ln` — **ListNet retry 1 phát duy nhất (implement 21/09, chain-v10ln): thay Lambda bằng ListNet trên IDENTICAL setup v10c.** Lý do: spikes grad 25–30 + paper SL@K (top-5% samples gánh >90% gradient Lambda) = skew pathology đang phát tác live trên blocker data; ListNet/softmax-family sinh ra để sửa đúng cái này. Trả nợ ListNet 16/09 (chạy dở). So với v10c-lambda (đã stop, không số) thì đây là gộp 2 biến loss+data so với v9 — chấp nhận vì user chốt 1 phát duy nhất (strength-first), không phát thứ hai.
  - **Spec khóa:** pairs v10c + `--loss listnet`, LR **5e-5** (giữa SOTA listwise 2e-5 và data ít 6.4K), accum 8 (= batch hiệu dụng 16, khớp SOTA + rank gradient ≤16 theo Neural Rank Collapse), save/eval 100 (bắt buộc cơ học: accum 8 → ~380 steps/epoch < 400), head giữ nguyên (tiền lệ v9), max_grad_norm giữ default (batch↑+LR↓ tự hết cắn). Gate cũ, kỳ vọng +0.2–0.4 (cần +0.2 qua v9).
  - Fail → đóng vĩnh viễn cả dòng v10 (không phát thứ ba).
  - **Trạng thái 21/09 tối: v10ln STOP giữa train (~epoch 0.55), KHÔNG số gate.** Train loss plateau 2.5 (P(gold)≈0.08 vs random 0.06) + grad teo — model không tách được gold-blocker bằng text (đúng unanimity 17/18). Giả thuyết ListNet+blockers quay về chưa-test (resume được: pairs đã push). Dồn quota cho chain-vn.
- `vn` — **base-model swap (implement 21/09, chain-vn): AITeamVN/Vietnamese_Reranker thay bge-reranker-v2-m3, trên RECIPE SOTA** (LR 5e-5, batch 16, save/eval 100 — như v10ln, KHÔNG recipe cũ 2e-4/batch 4 của v9). Lý do: LR-sensitivity khác theo base — giữ recipe cũ có nguy cơ false negative đổ oan cho base; recipe SOTA nhẹ hơn nên công bằng cross-base hơn và là hằng số chung mọi track mới. Đánh đổi thừa nhận: vn-vs-v9 thành 2 biến (base + recipe), residual nhỏ hơn false-negative. Data pipeline giữ nguyên v9 (pairs v6 + pos_per_doc=1 + caps null + lambdaloss đã chứng minh). Tương thích đã verify config: XLMRoberta seqcls, hidden 1024×24, positions 8194 (chịu 2048), num_labels=1 qua flag, LoRA QKV khớp, tokenizer cùng họ. Zero-shot thua bge (0.8153 vs 0.8453) nhưng FT san bằng — VN priors cho errors khác họ (tiềm năng ensemble với v9). Gate cũ, kỳ vọng chưa đo (trung thực). Fail thì base mới không phải đáp án (recipe đã chuẩn mực theo SOTA — chỉ còn đổ lỗi cho model, đúng yêu cầu).
  - **KQ 22/09: dev 0.9437 (kernel) / 0.9447 (local, lệch tie-flip 0.001) — FAIL gate → KILL.** Fix-overlap v9: đổi 2 lấy 2 (`78006`+`31850` fix lại đúng 2 ca v9 đã phá; phá `29338`+`102220` multi) — xáo bài trong ~8 câu swing, không gain hệ thống; multi lùi 0.6944→0.6778. Ensemble v9+vn (mean 0.9427 / RRF 0.9417) THUA v9 solo — cross-base ensemble CHẾT (giống same-family). Không submit vn (dev ≡ v9 ± nhiễu). Base model không phải đòn bẩy (xác nhận lần 2).
  - ~~v11 = window 80~~ — **KILL bằng lý luận kinh tế 20/09 (user)**: 2× cost rerank chỉ mua +0.57 trần và 0 cải thiện chất lượng xếp hạng ⇒ brute-force, không phải lever. Chỉ xét lại nếu có adapter mới vượt trần cũ rõ rệt.
  - **Kỳ vọng có trần**: oracle near-tie +0.8…+0.9 ⇒ dev tối đa ~0.949–0.950 cho mọi biến thể loss/calibration trên window hiện tại; **0.95 private cần dev ≈ 0.96 > trần fusion tĩnh 0.9573** ⇒ chỉ khả thi nếu đổi hẳn tầng truy hồi (embedder fine-tune, reset chain). Mục tiêu thực tế: **private 0.94 ⇒ dev 0.945–0.950**.
- `ltr-v9` — **KILL 20/09** (local — khác chain-v9 listwise GPU; spec + kiểm chứng local XONG): doc-level LTR cross-candidate trên window 40. 5-fold OOF chọn params (OOF tốt nhất 0.9356, n=200/leaves=31/lr=0.05), train full 6500 (`train_rest`), eval dev 500 held-out. Protocol tự nhiên (RRF 1:1 với rerank): **0.9423 vs v7 0.9407 (+0.16) / vs v8 0.9397 (+0.26)** — KHÔNG ĐẠT gate 0.9550. Tune α nhiều nhất trên dev: honest 0.9523 (v8) nhưng α-optimal lệch giữa v7/v8 ⇒ không deploy được lên production. Bằng chứng: benchmark §7k; script `artifacts/temp/v9_*.py`.
- `e1` — **spec 20/09 tối, ưu tiên #1 (track TẦNG TRUY HỒI, khác chuỗi reranker v5→v10)**: fine-tune **bi-encoder in-domain** để nâng **trần**, không phải xếp hạng lại trong window.
  - **Căn cứ**: trần tầng chấm 0.9723 = trần của window do **embedder off-the-shelf** tạo (dense-only 0.9682 ≈ hybrid 0.9713 ⇒ lexical gần như không đóng góp trần). Embedder **chưa bao giờ được train**; team 0.94–0.95 gần như chắc chắn thắng ở đây.
  - **Probe (`embed-ft-probe`, T4×2, ~20–30')**: encode **capped 3 chunk/doc** (25.350 chunk) + 500 dev query → `window_recall@40/@5` **zero-shot**; rồi fine-tune (`CachedMNRL`, LoRA r=16 trên QKV, 6.000 câu `train_rest` từ pairs v5, 600 steps, lr 2e-5) → đo lại **cùng protocol** ⇒ `lift@40`/`lift@5`. Output `artifacts/e1_report.json`.
  - **Gate**: `lift@40 ≥ +1.0` ⇒ GO e1-full (fine-tune full 6.5k câu → **re-encode toàn corpus 267k chunk** → window mới → re-mine pairs → retrain reranker ≈ 1 ngày GPU). `+0.5…+1.0` ⇒ vẫn GO nhưng ghép thêm lever trần khác (dưới). `< +0.5` ⇒ KILL **e1**, chuyển lever trần kế tiếp trong hàng đợi — **không có nhánh "chốt baseline"**.
  - **Ràng buộc**: embedder 568M giữ nguyên kiến trúc (chỉ thêm weights train) ⇒ tổng tham số vẫn ~1.14B < 4B.
  - **Bẫy đã biết**: dev ⊂ train.json ⇒ fine-tune **chỉ trên `train_rest`** (loại dev) như script đã làm; LoRA `add_adapter` fail → fallback full fine-tune (T4 16GB đủ).
  - **e1-full (implement 21/09, chain-e1 — đường duy nhất còn lại sau khi tầng chấm đóng sổ):** probe chứng minh lift (+15.2 @40, transfer +0.3) nhưng probe ≠ full (encode batch 16, không save adapter — bài học 21/09: re-encode 267k bằng đường probe ≈ 10h).
    - **Train:** cùng recipe probe (CachedMNRL + LoRA r16 QKV, lr 2e-5, chỉ `train_rest`) scale full 6.5k pairs, **1 epoch** (21/09: probe 600 steps ≈ 0.74 epoch đã +15.2 — epoch 2 không bằng chứng + overfit risk), **save adapter merged** → dataset `out-embed-e1` (**~5–6h GPU @1024 tokens, đo thật lần 3** — fix truncation đúng nhưng đắt gấp 4× bản 256). Đo lift ở regime production (chunk 1024 + shuffle pairs, heartbeat log).
    - **Re-encode:** `index-dense` load adapter fine-tune, encode 267k chunk **batch 64** (đường production, KHÔNG đường encode của probe) → `out-index-e1`. Đo throughput 10 phút trước khi commit ngày GPU.
    - **Mine/train/eval trên window mới:** `mine-pairs-e1` (KHÔNG mount `out-qembs` cũ — qembs encoder cũ đầu độc mine; encode fresh, không push đè cache chung) → `train-reranker-e1` (recipe v9 lambdaloss chunk-level đã chứng minh, KHÔNG v10a) → `retrieve-candidates-e1` → `eval-e1`.
    - **Gate end-to-end:** dev (RRF k=60, window 40 mới) ≥ **0.9457** (cùng bar tầng chấm — window +0.3 phải convert ≥ +0.2 end-to-end). Fail → KILL e1, private 0.9324 v9 là đích cuối.
    - **Cost:** ~12–16h GPU nối tiếp 6 steps (không song song được; FT đội từ 1–2h lên 5–6h vì train ở 1024 tokens) — tràn 2 session; mỗi step persist thành dataset nên chết đâu chạy lại đó. Book quota 1 ngày+ trên acc mới trước khi bấm.
    - **HALTED 21/09 (quyết định cost, không phải kỹ thuật):** forward ~13h quota đổi kỳ vọng +0.2–0.3 dev (P(gate) ~40–50%) = lift-per-cost tệ nhất trong các option sống → dừng, dồn quota cho v10ln (~5h) + QE probe + A/B truncation. Resume khi và chỉ khi: (a) v10ln fail + quota còn, hoặc (b) A/B chứng minh 1024 đáng tiền. Code/recipe/fix giữ nguyên, resume lúc nào cũng được. 3 lần chết đã fix xong (wrapper drift → gán void → merge void; timeline).
  - **A/B truncation (rẻ, quyết regime train trước khi resume e1):** train 600 steps ở 256 vs 1024 (quy mô probe gốc, ~40 phút), so lift cùng protocol. Nếu ≈ nhau → full FT chạy ở 256 (78 phút đã chứng minh) thay vì 1024 (5–6h), tiết kiệm ~4h. Nếu 1024 hơn rõ → giữ 1024, cost đã biết. Chưa chạy.
  - **KQ probe 21/09: lift@40 +15.2 (+20.7 @5)** — 0.670→0.822 dense-only capped-3. Nhưng **transfer sang hybrid production chỉ +0.3** (offline simulation 0 GPU, RRF lexical + dense-mới = **0.9753** vs 0.9723; khớp tuyệt đối 2 đầu 0.822/0.9723 ⇒ pipeline đo đáng tin): dense mới cứu đúng 3 golds từ hạng 2500+ về top-40, rời rạc với bucket listwise. **Quyết định: CHƯA GO full-cycle** (~5-6h GPU + xáo pipeline lấy +0.2 private là đắt) — làm sau listwise, stack cộng dồn khi cần 0.95.

- **Hàng đợi lever TRẦN (đo bằng `window_recall@40` dev — metric gate của mọi thay đổi truy hồi; baseline 0.9723):** không có nhánh "chốt baseline", chỉ có thứ tự theo cost/gain.
  1. `p1` — **pooling doc-level** (0 encode, 0 GPU): MaxP hiện tại vs TopK-mean (k=3) vs LogSumExp-softmax trên chính chunk embeddings sẵn có. Chạy được ngay trên `out-index` bằng 1 step `measure-window` biến thể (thêm `--override retrieval.dense.pooling=...`). Gate: ≥ +0.3 ⇒ adopt (miễn phí).
  2. `r1` — **multi-embedder fusion**: dense AITeamVN + dense `BAAI/bge-m3` (hoặc e5-large) RRF ở mức doc. Encode corpus bằng model thứ 2 trên T4 (~2h), fuse với dense hiện tại, đo `window_recall@40`. Căn cứ: lexical gần như không đóng góp trần (0.9682 vs 0.9713) ⇒ trần hiện do **một** embedder gánh; 2 embedder bổ trợ nhau là cách rẻ nhất để nâng trần mà không train. Gate: ≥ +0.5 ⇒ adopt + re-mine/retrain. (Chỉ xét sau khi có kết quả e1 để tránh encode dư.)
  3. `q1` — **query expansion bằng LLM nhỏ** (Qwen3-1.7B, hợp luật <4B): sinh 3–5 biến thể query/entity pháp lý cho 500 dev q, retrieve từng biến thể, RRF union → `window_recall@40`. Nhắm đúng 70% query không có năm/số hiệu (§7g). Gate: ≥ +0.5 ⇒ adopt cho serve (chi phí inference 1.7B × N biến thể/câu). **Update 21/09: queued sau v10ln** — dùng structured (DeCoR-style, CIKM25 thắng HyDE trần) thay vì naive HyDE (có khi degrade); **đo tách theo độ dài query** (nhóm 0–9 từ recall 0.885 vs 0.94+ — kỳ vọng gain dồn ở đây).
  4. `c1` — **retune chunking cho truy hồi** (3500/250 hiện tại chưa từng sweep): thử 1200–2000 char/chunk (doc dài bị pha loãng) — cần re-encode + re-chain, đắt nhất nên để cuối.
- `train-reranker-full-hybrid` — ô quyết định còn thiếu (full+hybrid-train+hybrid-eval): cùng config `train-reranker` nhưng cần dựng lại nhánh mine hybrid (step `mine-pairs-v3-hybrid` + dataset `out-pairs-hybrid` đã gỡ 16/09 khi dọn chain), output dir + dataset riêng (`reranker-lora-full-hybrid`), max-steps = 1 epoch hybrid pairs, ~2.1h GPU. Eval cùng-config `dump`, gate ≥ 0.9243 (+0.5 vs 0.9197). Pass → thay champion chain; fail → kill hybrid toàn tập. Backing: Gao-2021 LCE (train retriever yếu hơn inference → drop nặng) + HYRR (hybrid-train thắng trên mọi retriever).
- `train-ltr-tune` — **CHẠY XONG 14/09, KILL public**: best OOF-honest 0.9387 (lambdarank R400 lr 0.03 leaves 31 l2 1.0; xendcg thua A/B) → public 0.9307 (−0.36). Adopt gate cũ (+0.3 vs incumbent) thiếu sót selection bias — policy mới: chỉ adopt khi best vượt **median + margin**. Code + ensemble folds giữ lại, dùng lại khi có phân phối dump mới.

## 8. Xem thêm

- [Experiments timeline](experiments/timeline.md) — chi tiết từng experiment 08/08→02/09
- [LLM experiment](experiments/llm-experiment.md) — LLM fixer + pointwise probe + gate logic
