# legal.utils

Tiện ích dùng chung cho toàn pipeline.

| File | Trách nhiệm |
|---|---|
| `config.py` | `DEFAULT_CONFIG`, `default_config`, `load_config` (deep-merge YAML + `--override`), `project_path` |
| `logging.py` | `setup_logging` (console→stderr + file append), `get_logger`, `stage`, `progress` (tqdm→stderr, fallback log) |
| `graceful.py` | `force_utf8_stdio`, `run_cli` — bọc CLI, bắt `KeyboardInterrupt` → exit 130 |
| `io.py` | `write_json`/`write_jsonl`/`write_atomic`/`loads_json_strict`/`write_submission_files` |
| `models.py` | `Document`/`Question`/`RankedDocument` |
| `data.py` | `read_records` (JSON/JSONL/thư mục/ZIP), `load_documents` (enrich metadata từ link), `load_questions`, `flatten_text` |
| `text.py` | `normalize_text`/`tokenize`, `extract_references`/`reference_match_score` |

Dependency: stdlib + joblib/numpy/PyYAML/scikit-learn; `data.py` import
`legal.chunking.metadata` (enrich link) — ngoại lệ duy nhất import xuống dưới,
không tạo cycle vì `chunking.metadata` chỉ phụ thuộc `utils.text`.
