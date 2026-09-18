# legal.training

Huấn luyện reranker + generator. Không nằm trong luồng predict — gọi riêng
qua CLI (`legal --task ir|qa train-*`).

| File | Trách nhiệm |
|---|---|
| `pairs.py` | `mine_training_pairs`/`save_training_pairs` — **chunk-level mining**: top-`reranker.chunk_n` chunk (mặc định 100) theo điểm sparse; chunk thuộc doc trong answer → positive (giữ mọi chunk), chunk sai → negative (skip `reranker.chunk_neg_min_rank` hạng đầu tránh false negative, dedup `reranker.chunk_neg_dedup`, random sample `negatives_per_query` trong window, seed config); skip câu không có positive chunk. Mỗi chunk là 1 record với nhãn của doc. `sweep_chunk_n` — khảo sát N để chốt `chunk_n`: sort điểm chunk 1 lần/câu, với mỗi N log % câu có positive, median positives/câu, median rank negative → đã chốt N=100 (retained 96.4%, median 11 pos/câu). Cả mine lẫn sweep dùng chung `_negative_chunk_candidates` (không drift). Biến thể flag-off: `use_hybrid_candidates` (cửa sổ candidate = chunks trong top-K docs RRF hybrid, đúng phân phối inference — stage-aware; `_hybrid_candidate_doc_ids` dùng chung `rrf_fuse` với inference) — mine: sparse per-question + dense vectorized (1 matmul E@q/câu) + qembs disk-cache (`dense_cache/qembs_*.npz`) |
| `reranker.py` | `train_transformer_reranker` — **train trên sentence-transformers `CrossEncoderTrainer` (pin `==5.6.1`)**, không còn custom Trainer/collator/sampler/DDP-shard (xóa 17/09 — code sạch; nguyên nhân crash "does not require grad" thật là **cap `None`=bỏ-hết → group toàn negative → loss hằng số**, xem timeline 19/09). Cap theo câu `_cap_pairs_per_question`: **`None` = giữ hết, `0` = bỏ hết, `N` = giữ N đầu** (khớp `cap_pos=None` phía mine) — tổ hợp `pos=None` + `neg_hard=5` từng làm rơi toàn bộ positive (train 0 pos/30.359 neg, `pos_weight=30359`, BCE học đoán 0). Guard `0 positive → ValueError` + log `pos/neg` trong dòng "Nạp". Loss qua `--loss`: `bce` (champion — `BinaryCrossEntropyLoss(pos_weight=neg/pos)`, flat pairs) / `lambdaloss` (`LambdaLoss` scheme mặc định `NDCGLoss2PPScheme`) / `listnet`. Data: BCE = flat `(sentence_1, sentence_2, label)`; listwise = `(query, docs[], labels[])` 1 row/câu — ST loss tự gom group, multi-pos tự nhiên. LoRA: `model.add_adapter(PeftConfig)` (path chính thức ST + `peft_wrapper`; KHÔNG get_peft_model tay — `BaseModel.forward` truyền BatchEncoding positional, PEFT reject). `enable_input_require_grads` + `gradient_checkpointing_enable(use_reentrant=False)` **sau** adapter. Precision: `cuda_supports_bf16()` gate sm>=80 (T4 = fp16); `ddp_find_unused_parameters=False`. Eval held-out 5% câu (`--eval-fraction`) — `eval_loss` chỉ để **quan sát overfit** (load_best_model_at_end drop: transformers bug reload best checkpoint với native PEFT adapter), gate adopt đọc dev recall external. `--max-train-samples` cấm với listwise (xé group). Save: `model.save_pretrained` (ST tự ghi PEFT adapter + tokenizer) — cùng layout `adapter_config.json` mà `retrieval.rerank.TransformerReranker` đọc |
| `pairs.py` | `mine_training_pairs` — **chunk-level mining**. `inference_window=True` (mine v5): mirror đúng cửa sổ serve (top-K doc RRF giữ thứ tự → mỗi doc top-`chunk_k` chunk theo chunk scorer ĐÚNG như serve qua `_inference_chunk_scores`) — thay sparse top-N chỉ phủ ~6 doc. Guard: cần `--use-hybrid-candidates`. |
| `sft.py` | `prepare_sft_records`, `train_generator` (LoRA, `--resume`/`save_steps`) |

Dependency: `legal.utils`, `legal.chunking`, `legal.indexing`, `legal.retrieval`, `legal.generation`, `legal.prompts`.

`--max-steps` dùng để benchmark throughput hoặc kiểm tra OOM; khi đặt giá trị này,
Transformers dừng đúng số optimizer steps và ghi adapter vào output tạm.
Kết hợp `--max-train-samples` để microbenchmark không phải tokenize toàn bộ pairs
(BCE only — listwise cấm vì xé group).

Dependency: `legal.utils`, `legal.chunking`, `legal.indexing`, `legal.retrieval`, `legal.generation`, `legal.prompts`.

`--max-steps` dùng để benchmark throughput hoặc kiểm tra OOM; khi đặt giá trị này,
Transformers dừng đúng số optimizer steps và ghi adapter vào output tạm.
Kết hợp `--max-train-samples` để microbenchmark không phải tokenize toàn bộ pairs.
