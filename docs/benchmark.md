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

> Dev 0.9337 → public 0.9258 (−0.79). Gain public +0.61 vs champion 0.9197. Precision 0.1994 (ngang LTR-v3). Retrieval-only (no reranker) public 0.9030 — LoRA cũ kéo xuống −0.2 dev (0.9147→0.9127) nhưng vẫn cần: public +2.28 so retrieval-only.

## 4. Audit miss + label noise

- Audit micro (2026-08-22): 71 miss = **51 rank_6_20** / 1 rank_21_40 / 19 outside
- Re-audit MaxP+RRF chunk_k=3 (2026-08-26): 55 miss = **45 rank_6_20 (82%)** / 9 outside
- Bản đồ miss honest (OOF booster v3 cross, 02/09): **34/500 = 9 outside / 22 rank_6_20 / 3 rank_21_40**
- Gold miss có rerank score TB **0.428** vs blocker top-5 **0.623** → bệnh là năng lực phân biệt tầng chấm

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

Public ≈ dev + 1 điểm hầu như mọi lần (2 lần gần nhất là −1.17/−0.79 vì public khó hơn ở near-tie). Không phải bug — khi so sánh 2 số phải đọc cùng tập.
| **BCE-v4 multi-pos (train ST)** | — | KILL 19/09 cùng track lambda (train 0-pos, chưa từng ra số gate) |

## 7. Offline insight hunt — 17/09 (0 GPU, dump dev 500)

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

## 9. Roadmap (2026-09-19 — cập nhật sau offline insight hunt)

Tái lập reproduce: stack hiện tại deterministic từ data hiện tại (mine lại SHA khớp). Champion 0.9343 thành lịch sử (corpus drift 17–26/08, pairs champion không tái tạo được — xem timeline 14/09). Baseline reproduce được (adopt 19/09): **private 0.9311** (adapter v5 + RRF fusion, dev 0.9407). v6 full-neg private 0.9322 không vượt (+noise) — KILL, baseline giữ nguyên. Cách top-1 (0.96) +2.89.

**Lever thực còn lại (thứ tự ưu tiên — cập nhật sau offline insight hunt 17/09):**

| # | Lever | Chi phí | Target | Bằng chứng mới 17/09 |
|---|---|---|---|---|
| 1 | **mine v5 + train v5 (inference-window, dense chunks) — XONG 19/09, ADOPT** | ~2h GPU | dev 0.9407 (+0.7), private 0.9311 — baseline mới | eval-v5 pass gate; miss-Q 37 (fix 18/regress 4), buried 27→16 |
| 2 | **RRF fusion rerank × dense** (thay linear blend) | 0 GPU, ~30' code | 27 miss rank_6_20 — **+2.26 offline (0.9353)** | §7e: dense đưa gold vào top-5 38.9% miss, final/rerank 0% |
| 3 | **Metadata vào input reranker — header exact-match KILLED 19/09** | 0 GPU audit | audit 21 miss v5: strict-sep 0/21, mềm 1-1-19 (có ca header đẩy sai: query 2023, gold 2008, blocker 2023) | blocker cùng vintage/loại với gold nên exact-match không tách được; chỉ còn biến thể fuzzy chưa bằng chứng |
| 4 | **iterative self-mining** (mine lại từ blocker thật của adapter mới — tên working cũ, KHÔNG phải chain-v7) | ~10h | 22 miss rank_6_20 | §7c: mine hiện tại chưa từng sinh near-tie (0 neg > pos) |
| 5 | **Embedder legal-specific** (CATI-AI-vietnamese-legal-v3) | re-index ~30' + retrain | 9 outside — trần first-stage 0.9723 | — |
| 6 | **BM25 backbone** | Rẻ | 9 outside — chunk 350-3500 chars | — |
| 7 | **v8-B upsample multi-gold ×4 (RFS-style) → v8-A listwise LambdaNDCG, cùng pairs v6** | ~2.5h + ~3.5h | Multi-gold 1.93đ còn lại dưới v7 + near-tie/buried (BCE chạm trần 0.941 trên 3 recipe) | v7 hòa v5 tuyệt đối (fix 4/regress 5): pos sạch đã đúng nhưng 0.6% signal multi không đủ liều. B test dilution (1 biến sampling), A đổi loss đúng bản chất ranking. Chuẩn mực: RFS (LVIS 2019) + RankT5 (2023); 2026: scaling-law (pointwise hết hơi sớm) + ListNet-109M thắng LLM 4B |

**Đã loại (kèm bằng chứng):** chunk_selection=dense + LTR-v2, rank-features LTR, hard-negative v4/v5, **v6 full-neg multi-pos + hardest-hybrid (19/09, dev 0.9357 < v5, private ≈ ngang — mật độ neg không phải đòn bẩy)**, **full 2 epochs (13/09, overfit)**, **dense-consensus positives (13/09, micro -0.34)**, **AITeamVN/Vietnamese_Reranker zero-shot (13/09, 0.8153 < bge 0.8453)**, **LLM pointwise probe (13/09, rescue MISS 4/24, scorer bão hòa 1.00 → dòng LLM đóng sổ toàn tập)**, **stage-aware hybrid micro-LoRA (14/09, +0.16 dưới gate)**, **LTR tune 60 trials (14/09, OOF best 0.9387 → public 0.9307: selection bias best-of-60 ≈ +0.8, chỉ adopt lại khi best vượt median + margin trên phân phối data mới)**, FP16+FlashAttention-2, dynamic top-k, query expansion, LLM judge zero-shot, swap-reranker zero-shot, candidate_k 40→80, model ≥ 4B, **family/type diversity selection (17/09, −2.00…−15.33)**, **sibling boost multi-gold (17/09, ±0)**, **near-tie reorder theo year/title/lexical/reference (17/09, ±0 hoặc −)**.

**Park (thiếu bằng chứng on-task):** Qwen3-Reranker-0.6B fine-tune — MTEB hơn BGE nhưng 0 số đo VN-legal, DRiLL top-teams 100% BGE, code chưa hỗ trợ (cần scoring head causal-LM + path inference). Pyvi word-seg — gain không tái lập.

**Queued (viết spec trước, chạy khi slot trống):**
- `train-reranker-full-hybrid` — ô quyết định còn thiếu (full+hybrid-train+hybrid-eval): cùng config `train-reranker` nhưng cần dựng lại nhánh mine hybrid (step `mine-pairs-v3-hybrid` + dataset `out-pairs-hybrid` đã gỡ 16/09 khi dọn chain), output dir + dataset riêng (`reranker-lora-full-hybrid`), max-steps = 1 epoch hybrid pairs, ~2.1h GPU. Eval cùng-config `dump`, gate ≥ 0.9243 (+0.5 vs 0.9197). Pass → thay champion chain; fail → kill hybrid toàn tập. Backing: Gao-2021 LCE (train retriever yếu hơn inference → drop nặng) + HYRR (hybrid-train thắng trên mọi retriever).
- `train-ltr-tune` — **CHẠY XONG 14/09, KILL public**: best OOF-honest 0.9387 (lambdarank R400 lr 0.03 leaves 31 l2 1.0; xendcg thua A/B) → public 0.9307 (−0.36). Adopt gate cũ (+0.3 vs incumbent) thiếu sót selection bias — policy mới: chỉ adopt khi best vượt **median + margin**. Code + ensemble folds giữ lại, dùng lại khi có phân phối dump mới.

## 8. Xem thêm

- [Experiments timeline](experiments/timeline.md) — chi tiết từng experiment 08/08→02/09
- [LLM experiment](experiments/llm-experiment.md) — LLM fixer + pointwise probe + gate logic
