# Kiến trúc hệ thống

Ngày cập nhật: 06/08/2026.

## 1. Tổng quan

Workspace chứa **hai pipeline độc lập** (LegalIR, LegalQA) dùng chung một kho
văn bản pháp luật (~8.500 văn bản). Cả hai chia sẻ cùng engine truy xuất và xử
lý văn bản tiếng Việt, do đó được tổ chức thành **một package `legal` với ba
tầng**:

```text
src/legal/
  core/     Engine dùng chung: config, data, text, retrieval, rerank
  ir/       Tầng nghiệp vụ Task 1 (LegalIR): recall/precision, training reranker
  qa/       Tầng nghiệp vụ Task 2 (LegalQA): generation, METEOR/ROUGE-L, SFT
```

## 2. Quy tắc dependency

```text
legal.core  <-  legal.ir
legal.core  <-  legal.qa
legal.ir  và  legal.qa  KHÔNG import lẫn nhau
legal.core  KHÔNG import legal.ir / legal.qa
```

- `legal.qa` không phụ thuộc `legal.ir`: tái sử dụng `legal.core.retrieval.HybridRanker`
  trực tiếp, không thông qua `LegalIRPipeline`.
- Đây là quy tắc bắt buộc; lệnh `ruff` + review giữ cho quy tắc này được tôn trọng.

## 3. Luồng dữ liệu chung

```text
                      ┌───────────────────────────────┐
                      │      legal.core.data          │
                      │  read_records / load_documents│
                      └──────────────┬────────────────┘
                                     │ documents: list[Document]
                                     ▼
                 ┌─────────────────────────────────────┐
                 │   legal.core.retrieval.HybridRanker │
                 │  lexical TF-IDF + dense + reference │
                 │  (+ optional reranker từ core.rerank)│
                 └───────┬──────────────────┬──────────┘
                         │ Task 1           │ Task 2
                         ▼                  ▼
              legal.ir.pipeline      legal.qa.pipeline
              (submission 3-5 doc)   (best_passage → Evidence)
                                              ▼
                                     legal.qa.generation
                                     (answer string)
```

## 4. Bảng module

### `legal.core` — engine dùng chung

| Module | Trách nhiệm |
|---|---|
| `config.py` | `DEFAULT_CONFIG`, `load_config` (deep-merge YAML), `project_path`, `--override` |
| `data.py` | `Document`/`Question`/`RankedDocument`; `read_records` (JSON/JSONL/thư mục/ZIP), `load_documents`, `load_questions`, `flatten_text`; `write_json`, `write_jsonl`; `loads_json_strict`, `write_submission_files` (tạo JSON+ZIP chuẩn BTC) |
| `text.py` | `normalize_text`/`tokenize` (chuẩn hóa/tokenize tiếng Việt), `extract_references`/`reference_match_score` (số hiệu-điều-khoản), `split_legal_text`/`best_passage` (tách chunk) |
| `retrieval.py` | `LexicalRetriever` (word+char TF-IDF), `DenseRetriever` (SentenceTransformer+FAISS), `HybridRanker` |
| `rerank.py` | `pair_features` (10 đặc trưng tay) + `FEATURE_NAMES`, `FeatureReranker`, `TransformerReranker`, `build_reranker` |

`legal.core/__init__.py` re-export toàn bộ API public; các tầng khác chỉ import
qua `legal.core`.

### `legal.ir` — Task 1

| Module | Trách nhiệm |
|---|---|
| `pipeline.py` | Toàn bộ nghiệp vụ: `LegalIRPipeline` (façade), `evaluate_rankings` (Recall/Precision, top_k 1-5), `rankings_to_submission`/`create_submission_files`/`validate_submission` (3-5 doc) |
| `training.py` | `mine_training_pairs`/`save_training_pairs`, `train_feature_reranker`/`cross_validate_feature_reranker`, `train_transformer_reranker` (LoRA) |
| `cli.py` | 8 lệnh: inspect, train-feature, mine-negatives, train-transformer, evaluate, cross-validate, predict, validate |

### `legal.qa` — Task 2

| Module | Trách nhiệm |
|---|---|
| `pipeline.py` | Toàn bộ nghiệp vụ trừ sinh/train: `QAExample`/`Evidence`, `load_qa_examples`, `EvidenceRetriever` (`HybridRanker` + `best_passage`), `LegalQAPipeline`, METEOR/ROUGE, submission helpers |
| `generation.py` | `NearestAnswerMemory`, `ExtractiveAnswerGenerator`, `TransformersAnswerGenerator` |
| `prompts.py` | `rag_prompt` (RAG), `instruction_prompt` (SFT) |
| `training.py` | `prepare_sft_records`, `train_generator` (LoRA) |
| `cli.py` | 6 lệnh: inspect, predict, validate, evaluate, prepare-sft, train-generator |

## 5. Quyết định kiến trúc quan trọng

1. **Gộp một package `legal` thay vì hai package `legalir`/`legalqa`.**
   LegalQA về bản chất là LegalIR + lớp sinh câu trả lời; giữ hai package riêng
   tạo dependency chéo (`legalqa` import `legalir`) và nhân đôi code tạo
   submission. Tầng nghiệp vụ vẫn được tách riêng `ir/`/`qa/` vì schema, metric
   và training khác nhau hoàn toàn.
2. **`HybridRanker` là engine rank dùng chung** (di chuyển từ `LegalIRPipeline`).
   Nhận reranker qua dependency injection từ `build_reranker`; giữ nguyên công
   thức blend lexical+dense+reference và offset bảo toàn thứ tự candidate.
   `LegalIRPipeline` và `EvidenceRetriever` đều dùng nó → không còn "config con
   ảo" mà `EvidenceRetriever` cũ phải dựng lại.
3. **CLI giữ nguyên 2 entrypoint** `legalir`/`legalqa` trong `pyproject.toml`
   (trỏ `legal.ir.cli:main` và `legal.qa.cli:main`) — không phá vỡ workflow
   nộp bài và smoke test.
4. **Core không biết đường dẫn project**: `project_path` chỉ được gọi ở tầng
   nghiệp vụ; `HybridRanker` nhận `cache_dir` như tham số.
5. **Schema config YAML không đổi** sau refactor — chỉ thay đổi đường dẫn import
   trong code.

## 6. Xem thêm

- [Quy trình làm việc](project-workflow.md)
- README từng tầng: `src/legal/core/README.md`, `src/legal/ir/README.md`, `src/legal/qa/README.md`
