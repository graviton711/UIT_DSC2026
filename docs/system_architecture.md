# Kiến trúc hệ thống

Ngày cập nhật: 2026-09-05.

## 1. Tổng quan

Workspace chứa **một pipeline duy nhất** cho cả hai task (LegalIR, LegalQA)
trên cùng kho văn bản pháp luật (~8.500 văn bản). Không còn tách tầng
`ir/`/`qa/`: pipeline chạy theo giai đoạn, task quyết định **điểm dừng** và
cách **đóng submission**:

```text
selected contexts
  → chunking + metadata
  → indexing (sparse + dense + db)
  → retrieve + rerank
  → top-5 document id kèm chunk với mỗi doc
  → LLM answer (chỉ QA)
  → submission
```

- **IR** chạy đến hết `retrieval`, thêm bước đóng submission (3-5 doc id/câu).
- **QA** chạy full qua `generation`, đóng submission (answer string).

Tất cả module là submodule của một package `src/legal/`:

```text
src/legal/
  chunking/     Chunk + metadata (parse link, match query)
  indexing/     Sparse (TF-IDF joblib), dense (FAISS npz), chunk store (DuckDB)
  retrieval/    Retrieve + rerank, IR metrics, IR submission
  generation/   LLM answer, QA metrics, QA submission
  prompts/      Prompt dạng YAML (RAG answer, instruction, rewrite query)
  training/     Train feature/transformer reranker, SFT generator
  utils/        Config, logging, graceful exit, models, data, io, text — dùng chung
```

## 2. Quy tắc dependency

```text
legal.utils  <-  legal.chunking  <-  legal.indexing  <-  legal.retrieval
                                                                   │
      legal.prompts  <-  legal.generation  <-─────────────────────┘
      legal.training  <-  legal.retrieval / legal.generation
```

- Dependency luôn hướng xuống dưới; **không module nào import ngược lên trên**.
- `legal.utils` không import bất kỳ module `legal.*` nào khác.
- `legal.chunking` không import `indexing/retrieval/generation` — kể cả `passage.py`
  (phụ thuộc `split_legal_text` của chính chunking, không phụ thuộc indexing).
- `legal.generation` không import `legal.training` và ngược lại; `training` là
  người dùng (top-level), không nằm trong luồng predict.

## 3. Luồng dữ liệu chung

```text
  legal.utils.data.load_documents
  └─ documents: list[Document] (metadata enrich 1 lần từ link)
        │
        ▼
  legal.chunking.load_chunks ── (JSONL cache theo fingerprint)
  │  Chunk: chunk_id, doc_id, title, content, metadata{link, span, heading}
  │
  ▼
  legal.indexing
  │  sparse.py  LexicalRetriever  (word+char TF-IDF, joblib cache)
  │  dense.py   DenseRetriever    (SentenceTransformer + FAISS, npz cache)
  │  store.py   ChunkStore        (DuckDB: chunks + documents + metadata)
  │
  ▼
  legal.retrieval.ranking.HybridRanker
  │  blend lexical + dense + reference + metadata
  │  (+ optional reranker từ retrieval.rerank.build_reranker)
  │
  ▼
  legal.retrieval (IR: dừng tại đây)
  │  top-k document id + chunks mỗi doc → submissions/
  ▼
  legal.generation (QA: chạy tiếp)
  │  evidence → Extractive / TransformersAnswerGenerator → answer
  ▼
  submissions/qa/
```

## 4. Bảng module

### `legal.utils` — dùng chung toàn pipeline

| File | Trách nhiệm |
|---|---|
| `config.py` | `DEFAULT_CONFIG`, `default_config`, `load_config` (deep-merge YAML + `--override`), `project_path` |
| `logging.py` | `setup_logging` (console→stderr + file `artifacts/logs/runtime.log`), `get_logger`, `stage`, `progress` |
| `graceful.py` | `force_utf8_stdio`, `run_cli` — bọc CLI: bắt `KeyboardInterrupt` → log "dừng an toàn", exit 130 |
| `io.py` | `write_json`/`write_jsonl`/`write_atomic`/`loads_json_strict`/`write_submission_files` (JSON+ZIP chuẩn BTC) |
| `models.py` | `Document`/`Question`/`RankedDocument` |
| `data.py` | `read_records` (JSON/JSONL/thư mục/ZIP), `load_documents` (enrich metadata), `load_questions`, `flatten_text` |
| `text.py` | `normalize_text`/`tokenize`, `extract_references`/`reference_match_score` (số hiệu-điều-khoản) |

### `legal.chunking` — chunk + metadata

| File | Trách nhiệm |
|---|---|
| `chunking.py` | `Chunk`, `split_legal_text` (Điều/Chương → numbered → câu), `chunk_documents`, `load_chunks` + fingerprint (JSONL cache) |
| `metadata.py` | `parse_link_metadata` (doc_type/doc_number/year/category/title từ link bằng regex), `metadata_match_score` (bỏ dấu 2 phía), `strip_diacritics`, `normalize_title` |
| `passage.py` | `best_passage` — chọn passage tốt nhất cho query (dùng bởi reranker + evidence); `max_content_chars` cap nội dung doc trước khi split (doc khổng lồ >1MB) |

### `legal.indexing` — sparse + dense + db

| File | Trách nhiệm |
|---|---|
| `sparse.py` | `LexicalRetriever` — word+char TF-IDF trên chunk, max-pooling về doc; inverted index reference + metadata; cache joblib theo fingerprint |
| `dense.py` | `DenseRetriever` (SentenceTransformer+FAISS), `resolve_dense_config`; cache npz theo fingerprint |
| `store.py` | `ChunkStore` — DuckDB chứa `documents` + `chunks` (+ metadata JSON); build theo fingerprint; query chunks theo doc_id, search metadata |

Chung fingerprint từ `chunking.load_chunks` → artifact build trên Kaggle copy về local đều tái dùng.

### `legal.retrieval` — retrieve + rerank

| File | Trách nhiệm |
|---|---|
| `ranking.py` | `HybridRanker` — blend lexical+dense+reference+metadata, offset bảo toàn thứ tự candidate; nhận reranker qua DI; `_ltr_rescore` reorder head qua `LTRRescorer` |
| `ltr.py` | `LTRRescorer` — booster LightGBM xếp lại head-40 candidates theo 23 features (6 scores + 11 `pair_features` + 6 cross-candidate hierarchy từ title), model flat qua `reranker.ltr_model`: chuẩn `artifacts/ltr_rerank.txt` (OOF 0.9406), v3 cross `artifacts/ltr_rerank_cross_sparse.txt` (OOF 0.9477), v3 cross trên dump full-v3 `artifacts/ltr_rerank_cross_fullv3.txt` (OOF 0.9518) |
| `rerank.py` | `pair_features` (11 đặc trưng) + `FEATURE_NAMES`, `FeatureReranker`, `TransformerReranker` (LoRA fine-tuned — production), `build_reranker` |
| `evaluation.py` | `evaluate_rankings` — Recall/Precision top_k 1-5 (metric chính thức IR) |
| `submission.py` | `rankings_to_submission`, `create_submission_files`, `validate_submission` (3-5 doc/câu) |

### `legal.generation` — LLM answer

| File | Trách nhiệm |
|---|---|
| `pipeline.py` | `QAExample`/`Evidence`, `load_qa_examples`, `EvidenceRetriever` (`HybridRanker` + `best_passage`), `LegalQAPipeline` |
| `answer.py` | `NearestAnswerMemory`, `ExtractiveAnswerGenerator`, `TransformersAnswerGenerator` |
| `evaluation.py` | `meteor_score`, `rouge_l_score`, `evaluate_answers`, `load_submission_answers` |
| `submission.py` | `answers_to_submission`, `create_submission_files`, `validate_submission` (answer string) |

### `legal.prompts` — prompt dạng YAML

| File | Trách nhiệm |
|---|---|
| `__init__.py` | `load_prompt(name)` → dict từ YAML; `render_prompt(name, **kwargs)`; `load_prompt_payload(name)` (system_prompt + few-shot cho LLM fixer) |
| `rag_answer.yaml` | Prompt RAG (câu hỏi + ngữ cảnh pháp lý) |
| `instruction.yaml` | Prompt SFT (câu hỏi đơn) |
| `rewrite_query.yaml` | Prompt rewrite query (dùng khi cần nâng retrieval) |
| `llm_fixer.yaml` | Prompt LLM fixer — sibling resolver sau-LTR (MCQ chữ cái + RESPONSE FORMAT `FINAL_ANSWER`; MCQ fixer đã KILL — giữ làm negative result) |
| `llm_score_pointwise.yaml` | Prompt pointwise score probe — LLM chấm điểm [0,1] từng (query, doc) độc lập, JSON `"score"` (bước 0 lever LLM v2, gate §9 benchmark) |

### `legal.training` — train reranker + SFT

| File | Trách nhiệm |
|---|---|
| `pairs.py` | `mine_training_pairs`/`save_training_pairs` (positive + hard-negative, train.json optional) |
| `training/reranker.py` | `train_transformer_reranker` (LoRA, `--resume`/`save_steps`/`max_steps`, `--group-by-length` — ghép batch theo độ dài, gain 2.05x đo được; `_cap_pairs_per_question` cắt theo câu giữ 100% coverage) |
| `sft.py` | `prepare_sft_records`, `train_generator` (LoRA, `--resume`/`save_steps`) |

## 5. Quyết định kiến trúc quan trọng

1. **Một pipeline, không tách `ir/qa`.** LegalQA = pipeline + lớp sinh câu trả
   lời; IR dừng trước bước sinh. Cấu trúc theo giai đoạn xử lý thay vì theo
   task nên mọi cải tiến (chunking, index, rank) áp dụng đồng thời cho cả hai.
2. **CLI chung `legal` với `--task ir|qa`**: `legal --task ir predict --config ...`.
   Entrypoint duy nhất trong `pyproject.toml`; lệnh chung (`inspect`,
   `index-dense`, `predict`, `validate`, `evaluate`) dùng chung handler theo
    task. Scripts (smoke, kaggle) đều gọi qua CLI chung.
3. **`HybridRanker` là engine rank duy nhất** (retrieval/ranking.py). Nhận
   reranker qua DI từ `build_reranker`; công thức blend và offset bảo toàn thứ
   tự candidate giữ nguyên từ trước refactor → **accuracy không đổi**.
4. **DuckDB là chunk store** (`indexing/store.py`): chunks + documents +
   metadata vào db query được bằng SQL (filter metadata, lấy chunk theo doc_id,
   debug). Dense vẫn FAISS npz, sparse vẫn joblib — storage engine không ảnh
   hưởng accuracy vì công thức scoring giữ nguyên. Nếu muốn thử BM25 thật,
   thêm `rank_bm25` vào `sparse.py` rồi A/B trên tập eval.
5. **Prompt nằm trong YAML** (`prompts/*.yaml`), nạp qua `load_prompt` — sửa
   prompt không cần sửa code.
6. **Core không biết đường dẫn project**: `project_path` chỉ gọi ở CLI; các
   module nhận `cache_dir`/`db_path` như tham số.
7. **Schema config YAML không đổi** sau refactor — chỉ thay đường dẫn import.
8. **Chunk-level retrieval** (chunking): passage thật trung bình ~39K chars
   (max 538K) — TF-IDF/embedding trên toàn văn bản loãng và không khả thi.
   Mọi retriever dùng chung một tầng chunking + một fingerprint cache.
9. **Logging chung + dừng an toàn**: console→stderr, stdout chỉ chứa JSON kết
   quả; `Ctrl+C` → `utils.graceful.run_cli` bắt `KeyboardInterrupt`, log "dừng
   an toàn", exit 130. Cache ghi qua `write_atomic` (`.tmp` + `os.replace`).
10. **GPU chạy trên Kaggle kernel qua `kaggle` CLI (WSL2)**: dense index,
    LoRA train, predict nặng chạy T4; code không biết Kaggle — chạy đúng
    `legal --task <t> <cmd>` như local; source nhúng base64 vào kernel script,
    data/artifacts trao đổi qua Kaggle datasets. Xem
    [Quy trình Kaggle](kaggle_workflow.md).
11. **Constraint cuộc thi: TỔNG tham số toàn pipeline < 4B** (ràng buộc mọi
    lựa chọn model, cả 2 task):

    | Thành phần | Tham số |
    |---|---|
    | Reranker (bge-reranker-v2-m3 + LoRA) | ~568M |
    | Dense embedder (AITeamVN/Vietnamese_Embedding_v2) | ~568M |
    | LTR LightGBM | ~0 |
    | **Đã dùng** | **~1.14B** |
    | **Còn dư cho model bổ sung (LLM fixer, QA generator, rewriter...)** | **≤ ~2.86B** |

    Hệ quả: Qwen3-1.7B là cấu hình LLM lớn nhất hợp lệ hiện tại (~2.84B tổng);
    mọi đề xuất ≥ 4B vi phạm luật — loại tại khâu đề xuất, không cần thí nghiệm.

## 6. Xem thêm

- README từng module: `src/legal/{utils,chunking,indexing,retrieval,generation,prompts,training}/README.md`
