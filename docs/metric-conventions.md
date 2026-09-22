# Quy ước metric (nguồn duy nhất)

Mọi số recall/precision trong pipeline phải tra bảng này trước khi so sánh.
Nhầm lẫn kinh điển: đem trừ 2 số khác công thức/khác tập câu (vd hit-rate@40
train vs mean-recall@5 dev).

## 1. BTC chính thức (Task 1 LegalIR)

- Mỗi câu: `Recall = |Relevant ∩ Predicted| / |Relevant|`,
  `Precision = |Relevant ∩ Predicted| / |Predicted|`, với `Relevant`/`Predicted`
  là tập `document_id`.
- Điểm cuối = trung bình trên toàn bộ câu hỏi. Recall chính, Precision phụ
  (phân hạng khi Recall bằng nhau).
- Submission mỗi câu 3–5 docs; câu nào quá 5 docs → 0 điểm câu đó.
- Hệ quả multi-gold: câu 2 gold phải lọt cả 2 mới full điểm (lọt 1 = 0.5).
  Dev có 30/500 câu multi-gold, train 553/7000.

## 2. Bảng số nội bộ

| Số | Công thức | K | Level | Tập câu | Mục đích | So được với |
|---|---|---|---|---|---|---|
| eval/dump recall@5 | mean-recall | 5 | doc | dev 500 | **Gate duy nhất** (adopt ⇔ ≥ 0.9177) | submission, eval khác adapter |
| submission/BTC | mean-recall | 5 | doc | test | điểm thật | eval (lệch dev-vs-test) |
| retrieve window_recall@40 | mean-recall | 40 | doc | train 7000 | trần first-stage đúng-nghĩa-BTC | — (ceiling, không phải metric) |
| retrieve window_hit_rate@40 | hit-rate (≥1 gold) | 40 | doc | train 7000 | trần lỏng, recoverability | — |
| retrieve recall@5 top-5 | hit-rate | 5 | doc | train 7000 | diagnostic thứ tự retrieval thô | — |
| mining recall | % câu có ≥1 pos | — | câu | train | coverage mine | — |
| zeroshot recall@40+confusion | hit-rate | 40 | doc | train | diagnostic reranker zero-shot | — |
| train/eval loss | BCE/ListNet/LambdaNDCG | — | pair/group | train/held-out | chọn checkpoint (`eval_loss`) | loss cùng loss-fn |

Ghi chú tên (xong 18/09): `retrieve_candidates.py` log `window_hit_rate@K`
(hit-rate cũ) + `window_recall@K` (mean-recall mới) + lát cắt dev-subset
(dev ⊂ train nên free) — tên `Recall@K` gây nhầm đã bỏ.

## 3. Luật so sánh

1. Chỉ so 2 số cùng công thức + cùng tập câu + cùng K.
2. `@40` là ceiling (reranker chỉ xếp lại được cái có trong window), `@5` là
   official — trừ nhau chỉ đọc hướng, không đọc số học.
3. Hit-rate vs mean-recall chỉ bằng nhau khi mọi câu đúng 1 gold (dev/train
   đều có multi-gold — xem §1).
4. `candidates_top40.jsonl` build trên train nhưng chứa cả dev (dev 500 ⊂
   train 7000) nên eval dev mới chạy được — đổi `train_questions` phải giữ
   tính chất này, không eval crash "không câu nào khớp".

## 4. Level và multi-gold

- Mọi metric @K đều doc-level: pipeline pool về doc TRƯỚC khi cắt top-K
  (RRF/MaxP), submission = 5 doc IDs distinct, không có bước dedup chunk nào
  (mỗi doc 1 entry by construction).
- Train reranker là tầng duy nhất chunk-level (pairs query-chunk, label mượn
  từ doc), MaxP là cầu nối sang doc.
- Training v3 1-pos/câu (gold thứ 2+ bị drop, không poison neg-pool);
  eval đã cho partial credit đúng. Training v4 multi-pos (giữ tất cả golds
  trong window, 18/09) — track lambda đã cắt 19/09 (chưa từng ra số);
  multi-pos thật sự chạy ở v6 (cap null cả 2 tầng).
  Training v7 (20/09): best-chunk-mỗi-gold-doc (`pos_per_doc=1`, dev hòa v5
  0.9407 — multi qua pointwise không convert). Training v8 (20/09): lặp
  group câu multi-gold ×4 (`upsample_multi`, RFS-style, train-only).

## 5. Drift dev↔public (đo 18/09, bổ sung private 19/09)

- Public ≈ dev **+ 1 điểm** hầu như mọi lần; 2 lần gần nhất **−1.17** (retrieval-only)
  và **−0.79** (RRF fusion) — public khó hơn dev ở near-tie. Private v5: **−0.96**
  (dev 0.9407 → private 0.9311), cùng pattern.
- Khi đọc submission public: trừ nhầm 1 điểm trước khi so với dev.
- Đầy đủ: [benchmark.md §1c](benchmark.md#1c-drift-devpublic-đo-1809--lịch-sử-submissions).

## 6. Baseline chính thức (quy ước adopt 19/09)

- **Baseline = số reproduce được cao nhất, không phải số cao nhất từng đo.**
  0.9343 (02/09) là lịch sử (corpus drift, không tái tạo) — chỉ reference, cấm so.
- Baseline hiện tại: **private 0.9324** (adapter v9-listwise + RRF, 21/09 — CHAMPION mới,
  +0.13 vs v5 0.9311; dev McNemar p≈0.32 chưa significant nhưng số test trên 2080 câu
  là ground truth nên adopt; v6 private 0.9322 ≈ ngang, v7 hòa dev không submit).
  v10a dev 0.9427 FAIL gate → KILL dòng "sửa tầng chấm".
- Bản cải tiến chỉ adopt khi hơn baseline trên cùng protocol (dev gate + số test):
  dev McNemar p < 0.05 và test không thua (trừ drift ±1 điểm đã biết).
- **Band nhiễu đọc gate (22/09):** recompute local lệch kernel ±0.001 (nửa câu) do numpy/BLAS ulp lật hạng hòa tuyệt đối; ~8 câu swing đảo qua mọi adapter. Mọi verdict cách gate <2 câu net phải ghi kèm ±nhiễu — gate dev không đủ mịn, private mới là gate thật.
