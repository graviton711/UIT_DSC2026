# LegalIR & LegalQA — Vietnamese Legal Retrieval and QA

Single pipeline over a shared corpus of ~8,500 legal documents:

- **Task 1 — LegalIR:** retrieve up to 5 `document_id` per question. Scored by **Recall** (primary) + Precision (tiebreak).
- **Task 2 — LegalQA:** generate Vietnamese prose answers. Scored by **METEOR** (primary) + ROUGE-L.

One CLI (`legal --task ir|qa`) drives the whole pipeline from data to `submission.zip`. Heavy steps (dense index, LoRA train, predict) run on Kaggle T4 GPUs via `scripts/kaggle_cli.py`; everything else runs locally.

## Requirements

- [uv](https://docs.astral.sh/uv/) for environment management.
- GPU with ≥4GB VRAM for training/reranking (T4-class 16GB measured; 2 GPUs speed up index/train via DDP, 1 GPU works at ~2x runtime).
- RTX 50 series if torch reports missing kernel image:
  `uv pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128`

```powershell
uv sync --extra ml
```

## Data layout

Place the released files as follows (details: [data/README.md](data/README.md)):

```text
data/legalir/train.json                             # 7,000 training questions
data/legalir/public_test/public-official.json       # 1,000 public-test questions
data/legalir/private_test/private-official.json     # 2,080 private-test questions (current round)
data/legalir/selected_contexts/selected-contexts/   # corpus, extracted from selected-contexts.zip
data/legalqa/                                       # same structure for Task 2
```

`data/legalir/dev_500.json` (500 labeled dev questions, split from `train.json` with seed 2026) is committed. **Use it as-is** — do not re-split; all expected numbers assume this exact file. Sanity-check the data before running:

```powershell
uv run legal --task ir inspect --config configs/legacy_sparse.yaml
uv run legal --task qa inspect --config configs/qa_extractive.yaml
```

## Smoke test (<10 minutes, local GPU)

End-to-end check on a small slice of real data (seed-2026 fixture: ~104 docs, 60 train, 20 test). All artifacts go to `artifacts/smoke*/` and `submissions/ir/submission_smoke.zip` — never overwrites the real chain. First run downloads ~4.5GB of models.

```powershell
uv run python scripts/smoke_reproduce.py
```

## 3. Reproduce Task 1 — from data to submission.zip

```powershell
uv run python scripts/split_dev.py
uv run legal --task ir mine-negatives --config configs/production.yaml
uv run legal --task ir index-dense --config configs/production.yaml
uv run legal --task ir train-transformer --config configs/production.yaml
uv run legal --task ir evaluate --config configs/production.yaml
uv run legal --task ir predict --config configs/production.yaml
uv run legal --task ir validate --config configs/production.yaml
```

Steps read their own section of `configs/production.yaml` (mine → `training.pairs_path`, train → `training.*`, evaluate → dev gate + rankings dump, predict/validate → `output.*`). On 2×T4 via `accelerate launch` for training (DDP); on Kaggle use the equivalent chain (`docs/kaggle_workflow.md`). Measured numbers live in [docs/benchmark.md](docs/benchmark.md), not here.

## 4. Reproduce Task 2 — LegalQA

```powershell
# Extractive baseline (CPU, no model download):
uv run legal --task qa predict --config configs/qa_extractive.yaml

# Generator path (GPU): prepare SFT records, train LoRA, predict
uv run legal --task qa prepare-sft --config configs/qa.yaml
uv run legal --task qa train-generator --config configs/qa.yaml
uv run legal --task qa predict --config configs/qa.yaml

# Validate the submission
uv run legal --task qa validate --config configs/qa.yaml
```

## Verification

```powershell
uv run pytest -q
uv run ruff check src tests scripts
```

## Project structure

```text
configs/          production.yaml + smoke.yaml (Task 1), qa_*.yaml (Task 2),
                  legacy_*.yaml (frozen experiment snapshots — see configs/README.md)
src/legal/
  chunking/       Chunk + metadata
  indexing/       Sparse (TF-IDF), dense (FAISS)
  retrieval/      Retrieve + rerank + IR metrics/submission
  generation/     LLM answer + QA metrics/submission
  prompts/        YAML prompts
  training/       Mine pairs + train reranker + SFT generator
  utils/          Config, logging, data, io, text
scripts/          kaggle_cli.py + kaggle_runtime.py (Kaggle execution), smoke/split/dev utilities
tests/            Unit tests
docs/             System architecture, benchmarks, submission guide, Kaggle workflow
```

## Documentation

- [System architecture](docs/system_architecture.md) — pipeline, modules, constraints
- [Benchmark](docs/benchmark.md) — all measured experiments and results
- [Submission guide](docs/submission_guide.md) — schema and pre-submit checklist
- [Kaggle workflow](docs/kaggle_workflow.md) — GPU steps, datasets, recovery
