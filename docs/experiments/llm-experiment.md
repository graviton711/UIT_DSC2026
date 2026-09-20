# LLM Post-LTR Experiment

Lever LLM sau reranker + LTR. Mọi kết luận chỉ từ raw
`artifacts/llm_score_probe_raw.jsonl`.

## KILL 1 — MCQ fixer (05-06/09)

2 thiết kế độc lập (excerpt 400/k8/k2010 vs excerpt 2000/k20/max_model_len 32K),
cùng verdict **0/3 rescue**.

**Audit raw dump:**
1. all-A 5/5 lượt-1 = few-shot gold-ở-A + position anchor
2. Model tự nói "2015 mới hơn" rồi vẫn chọn Luật 1995 = mâu thuẫn nội tại run-2
3. 50608: best_passage che Điều 14 gold (lỗi excerpt pipeline, không phải model)

Step `llm-fixer-smoke` + `llm_fixer.yaml` giữ lại làm **negative result**.

## Diagnostic 34 miss (06/09)

Từ dump champion (public 0.9343):

- **25/34** rank 6-25, score gap top1-gold median **0.63** (reranker sai tự tin)
- **3 câu** rank-6 gap <0.05 (near-tie → nhóm "2-3 epochs train")
- **9 câu** ngoài top-40 (first-stage)

**Taxonomy 5 nhóm trên 25 câu bucket scorer:**

| Nhóm | Số câu | Mô tả | Lever |
|---|---|---|---|
| Vintage bản cũ/sửa đổi | ~6 | Dễ nhất bằng tín hiệu máy | LLM pointwise |
| Khung chặn con VÀ ngược lại | ~7 | Chiều ưu tiên phụ thuộc query | LLM reasoning |
| Sibling thuần | ~3 | Chỉ nội dung phân biệt | Khó nhất cho máy |
| Near-topic khác loại | ~4 | Pattern chung | Reranker/feature |
| Trap/K≥2 messy | ~2-3 | Trần thật | Bỏ |

## Pointwise score probe (step 0)

Thay vì LLM chọn doc (MCQ — đã KILL), LLM **chấm điểm liên tục [0,1]**
từng (query, doc) độc lập. Theo đội vô địch VLSP DRiLL 2025.

**Thiết kế:**
- Qwen3-1.7B thinking, pointwise CoT + anchor 0/0.5/1, JSON `"score"`
- Top-20 candidates (24 miss gate-eligible + 20 control ≈ 880 calls ≈ 25')
- Candidates shuffle seed-fixed (chống attention-decay)
- Think 1024, sampling model card (0.6/0.95/20/presence 1.5)

**Result (13/09): FAIL → dòng LLM đóng sổ toàn tập.** Rescue MISS **4/24** vs CONTROL **16/20**; scorer bão hoà **1.00** (chỉ đồng ý ở chỗ model đã thắng) ⇒ theo gate §Gate logic: **KILL**. Bằng chứng: timeline 13/09 + benchmark §5/§9.

## Gate logic (pre-registered, locked trong `tests/test_llm_score_probe.py`)

| Verdict | Điều kiện |
|---|---|
| **ALIVE** | ≥60% gate-miss có outside-gold top-3 theo LLM score **VÀ** ≥95% control giữ gold top-3 |
| **INVALID** | parse_fail_rate >10% (lỗi format → sửa prompt rồi chạy lại) |
| **KILL** | Còn lại → đóng sổ lever LLM v2 |

50608 loại khỏi gate (excerpt che Điều 14 gold — known confound).

**Nếu ALIVE:** fusion — pointwise score top-20 + collective top-10 → 2 features mới
vào LTR-v3 → retrain OOF, gate so vs 0.9518.

**Nếu KILL:** chuyển `2-3 epochs train` (3 near-tie) + first-stage bench (9 outside). *(Đã làm 19–20/09: 2-epoch KILL vì overfit, window widening KILL, BM25 FAIL — xem benchmark §1b-ter/§7j/§9.)*
