# legal.core — Engine dùng chung

## Trách nhiệm

Cung cấp toàn bộ cơ sở hạ tầng dùng chung cho Task 1 (LegalIR) và Task 2
(LegalQA): cấu hình, mô hình dữ liệu, đọc dữ liệu, xử lý văn bản tiếng Việt,
truy xuất văn bản pháp luật và rerank. **Không chứa logic nghiệp vụ riêng của
từng task** (metric, schema submission, training) và **không import** `legal.ir`
hoặc `legal.qa`.

## Cấu trúc module

```text
core/
  __init__.py       Re-export toàn bộ API public (import qua `legal.core`)
  config.py         DEFAULT_CONFIG, load_config, project_path, --override
  data.py           Document/Question/RankedDocument + đọc JSON/JSONL/thư mục/ZIP
                    + load_documents/load_questions/flatten_text
                    + write_json/write_jsonl + loads_json_strict/write_submission_files
  text.py           normalize_text/tokenize + extract_references/reference_match_score
                    + split_legal_text/best_passage
  retrieval.py      LexicalRetriever + DenseRetriever + HybridRanker
  rerank.py         pair_features/FEATURE_NAMES + FeatureReranker + TransformerReranker
                    + build_reranker
```

Quy ước: module nội bộ dùng import relative; bên ngoài chỉ import qua
`legal.core` (re-export) — không import sâu `legal.core.data.records` v.v.

## Input / Output

- Input: file YAML config (qua `load_config`), file dữ liệu BTC — JSON, JSONL,
  thư mục, ZIP `selected-contexts.zip` (qua `data`).
- Output: `list[Document]`, `list[Question]`, `list[RankedDocument]`
  (qua `HybridRanker.rank`), `str` passage (qua `text.best_passage`).

## Workflow

```text
load_config ──▶ load_documents/load_questions
                    │
                    ▼
        HybridRanker (LexicalRetriever + DenseRetriever tùy chọn
                      + reranker từ build_reranker)
                    │
                    ▼
        rank(query) → list[RankedDocument]
```

## Interface với tầng khác

- `legal.ir` dùng `legal.core`: `load_config/project_path`, `Document/Question`,
  `load_documents/load_questions/write_jsonl`, `best_passage`,
  `pair_features/FEATURE_NAMES`, `HybridRanker`, `build_reranker`,
  `loads_json_strict/write_submission_files`.
- `legal.qa` dùng `legal.core`: `load_config/project_path`, `Document`,
  `read_records/flatten_text/write_json/write_jsonl/load_documents`,
  `normalize_text/tokenize/reference_match_score/best_passage`,
  `HybridRanker`, `build_reranker`, `loads_json_strict/write_submission_files`.

## Quyết định kỹ thuật

- **HybridRanker là điểm duy nhất tính điểm rank**; công thức điểm:
  `word*0.55 + char*0.35 + reference*0.10 + dense*0.40` (trọng số đọc từ config).
  Các vector điểm được minmax chuẩn hóa riêng; reference feature giữ nguyên giá trị.
- **Reranker qua dependency injection**: `build_reranker(config, project_root)`
  trả về `FeatureReranker`, `TransformerReranker` hoặc `None`; `HybridRanker` chỉ
  biết interface `score(query, documents, retrieval_scores) -> np.ndarray`.
  Khi có reranker, điểm final = `(1-blend)*reranker + blend*retrieval` rồi cộng
  offset `max(combined)+1e-3` để candidate reranked luôn đứng trên phần còn lại.
- **TF-IDF kép**: word ngram(1,2) + char_wb ngram(3,5), `sublinear_tf`, giới hạn
  đặc trưng; dense dùng SentenceTransformer chunk index với max-passage pooling,
  FAISS (fallback brute-force), cache fingerprint theo nội dung corpus.
- **`text`** chuẩn hóa NFC, tokenize regex Unicode tiếng Việt, nhận diện số
  hiệu/điều/khoản/điểm/năm/loại văn bản, tách chunk theo ranh giới Điều/Chương.
- **Core không gọi `project_path`**: đường dẫn tuyệt đối do tầng nghiệp vụ
  truyền vào (ví dụ `cache_dir` cho `DenseRetriever`).
