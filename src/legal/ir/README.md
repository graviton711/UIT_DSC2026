# legal.ir — Task 1 LegalIR

## Trách nhiệm

Truy xuất tối đa 5 `document_id` cho mỗi câu hỏi pháp luật, đánh giá bằng
**Recall (chính)** và **Precision (phụ)**, huấn luyện feature/transformer
reranker và tạo submission hợp lệ cho BTC. Tầng này chỉ chứa logic nghiệp vụ
của Task 1; engine truy xuất nằm ở `legal.core`.

## Input / Output

- Input: YAML config + `list[Document]` + `list[Question]` (có nhãn).
- Output: `list[RankedDocument]` (`pipeline`), dict metric (`pipeline.evaluate_rankings`),
  payload `question_id -> {"answer": [doc_id, ...]}` + JSON/ZIP (`pipeline` submission helpers).

## Workflow

```text
inspect ──▶ train-feature (mine_training_pairs + LogisticRegression)
    │       └─ hoặc: mine-negatives ──▶ train-transformer (LoRA)
    │
    ├─▶ cross-validate (GroupKFold theo nhóm document_id đúng, đề xuất top_k)
    ├─▶ evaluate (Recall/Precision trên tập có nhãn)
    └─▶ predict ──▶ validate ──▶ submission.zip
```

## Interface

- Import từ `legal.core` (re-export): `load_config/project_path`, `Document/Question`,
  `data`, `text.best_passage`, `pair_features/FEATURE_NAMES`, `HybridRanker`,
  `build_reranker`, `submission` utilities.
- Không import `legal.qa`.
- `legal.qa` không import `legal.ir`.
- `pipeline.py` gom toàn bộ nghiệp vụ Task 1: `LegalIRPipeline`, `evaluate_rankings`,
  `rankings_to_submission`, `create_submission_files`, `validate_submission`.
- `training.py` gom toàn bộ huấn luyện: `mine_training_pairs`/`save_training_pairs`,
  `train_feature_reranker`/`cross_validate_feature_reranker`,
  `train_transformer_reranker` (LoRA).

## Quyết định kỹ thuật

- **`LegalIRPipeline` là façade**: dựng `HybridRanker` từ config
  (`build_reranker(config.get("reranker"), project_root)`), expose `rank`/`predict`.
- **Cross-validation GroupKFold theo nhóm document_id đúng** để tránh rò rỉ;
  đề xuất `top_k` (3/4/5) theo thứ tự Recall → Precision.
- **Kỷ luật submission**: chặt 3–5 answer/câu, không trùng, ID phải tồn tại;
  nếu hơn 5 answer BTC chấm 0 toàn submission → validator kiểm tra chặt trước khi nộp.
- **Feature reranker**: 10 đặc trưng tay (điểm retrieval, reference, token
  recall/jaccard, title, sequence, log length), LogisticRegression `class_weight
  balanced`, lưu joblib kèm `feature_names`.
- **Transformer reranker**: LoRA r=16 trên `BAAI/bge-reranker-v2-m3`, BCE loss
  có `pos_weight` cân bằng positive/negative; dùng chung cho config Task 1 và
  Task 2 (reranker nằm ở `legal.core`).
