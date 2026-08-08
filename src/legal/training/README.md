# legal.training

Huấn luyện reranker + generator. Không nằm trong luồng predict — gọi riêng
qua CLI (`legal --task ir|qa train-*`).

| File | Trách nhiệm |
|---|---|
| `pairs.py` | `mine_training_pairs`/`save_training_pairs` — positive + hard-negative từ train.json |
| `reranker.py` | `train_feature_reranker`, `cross_validate_feature_reranker`, `train_transformer_reranker` (LoRA, `--resume`/`save_steps`) |
| `sft.py` | `prepare_sft_records`, `train_generator` (LoRA, `--resume`/`save_steps`) |

Dependency: `legal.utils`, `legal.chunking`, `legal.indexing`, `legal.retrieval`, `legal.generation`, `legal.prompts`.
