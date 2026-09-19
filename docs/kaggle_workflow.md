# Kaggle Workflow

Chạy pipeline reproducible trên Kaggle kernel (T4×2). Source nhúng base64 vào kernel script. Kết quả gom vào `/kaggle/working/output/`, kernel tự push dataset khi cần.

## Kiến thức nền

Pipeline IR có 2 loại index:
- **Sparse** (TF-IDF word+char): fit qua `index-lexical`, push `out-lexical`.
- **Dense** (AITeamVN/Vietnamese_Embedding_v2, max_length 1024): encode qua `index-dense`, push `out-index`. Fusion sparse bằng **RRF**.

## Chuẩn bị (1 lần)

```bash
echo KAGGLE_API_TOKEN=<token> > .env
python scripts/kaggle_cli.py push-dataset data
```

## Chain chính thức

```bash
# Cách 1: chạy từng bước (chain chính — không qua score-zeroshot)
python scripts/kaggle_cli.py run index-lexical
python scripts/kaggle_cli.py run index-dense
python scripts/kaggle_cli.py run retrieve-candidates
python scripts/kaggle_cli.py run mine-pairs-v3
python scripts/kaggle_cli.py run train-reranker
python scripts/kaggle_cli.py run eval-ir-reranker-dev-maxp-hybrid-chunkk5-full
python scripts/kaggle_cli.py run train-ltr
python scripts/kaggle_cli.py run predict-ir-chunk-sparse-ltr-cross-full

# Diagnostic tùy chọn (không chặn chain): đo confusion/re-rerank trên window 200/câu
python scripts/kaggle_cli.py run score-zeroshot

# Cách 2: chain tự động (fire-and-forget)
python scripts/kaggle_cli.py run-chain
python scripts/kaggle_cli.py run-chain --from retrieve-candidates --to train-ltr
```

## Lệnh tiện ích

```bash
python scripts/kaggle_cli.py run predict-qa             # submission QA (Task 2 — on hold)
python scripts/kaggle_cli.py run migrate-datasets       # đồng bộ datasets acc cũ → acc mới
python scripts/kaggle_cli.py pull-output                # pull kết quả về debug
python scripts/kaggle_cli.py status                     # xem state
python scripts/kaggle_cli.py clear-state                # xóa state cũ
```

### Flow kernel

Mỗi lần `run <step>`:
1. Check mount datasets tồn tại.
2. Generate kernel script (source nhúng base64).
3. `kaggle kernels push` → poll → complete → pull output → unpack → clear state.

`run <step> --push-only` (chain dùng): push kernel rồi thoát ngay, không poll.

### Chain steps

| Step | GPU | Mounts | Mô tả |
|---|---|---|---|
| `index-lexical` | CPU | data | Fit TF-IDF lexical index → push `out-lexical` |
| `index-dense` | T4×2 | data, out-lexical | Encode corpus Vietnamese_Embedding_v2 max_length 1024 → push `out-index` |
| `retrieve-candidates` | T4×2 | data, out-index, out-lexical | Retrieve **hybrid RRF** top-40 docs × top-5 chunks (mirrors serve: 40 docs × 5 chunk/doc → 200/câu, MaxP), Recall@40 doc-window → push `out-candidates` |
| `score-zeroshot` | T4×2 | data, out-candidates | *(diagnostic)* Zero-shot bge-reranker-v2-m3 (DataParallel) trên 200/câu |
| `mine-pairs-v3` | CPU | data, out-candidates | Mine **doc-level retrieval-based semi-hard** (pos=gold doc max sparse; hard doc=non-gold `doc_rank>5` + `sparse<=0.95*pos`, random) → push `out-pairs-v3` |
| `train-reranker` | T4×2 | data, out-pairs-v3 | LoRA bge-reranker-v2-m3, 1 epoch → push `out-reranker` |
| `eval-...-chunkk5-full` | T4×2 | data, out-index, out-reranker, out-lexical, out-rankings | Gate 1 + dump rankings dev 500 → push `out-rankings` |
| `train-ltr` | CPU | data, out-rankings | LightGBM OOF 5-fold, 23 features → push `out-rankings` |
| `predict-...-cross-full` | T4×2 | data, out-index, out-lexical, out-reranker, out-rankings | Submission |

### D1 mini-train chain biệt lập

Direction 1 có chain riêng, không thuộc production `run-chain` và không publish
challenger thành Kaggle dataset:

> Trạng thái 18/09/2026: P10-v1 và `D1-v2-RC-SafeBand-v1` đã KILL. C-v1
> ranks 6--30 trước đây chỉ là diagnostic và chưa từng được train. Với 300
> calibration rows đã human-adjudicate, 17 điểm qua
> safety nhưng 0 điểm đạt đồng thời exact coverage + hardness. Controller vẫn
> bắt buộc chạy Phase A no-GPU và exit trước `_push_step`; không khởi động
> Kaggle kernel/GPU.

Nhánh exploratory `D1-v3-RC-SafeBand-Pool80-v1` chỉ thay đổi cửa sổ candidate
40→80 và **không train**. Nó giữ lower edge D0, risk/delta guard, family cap và
deterministic random sampling; không chuyển sang top-down. Job score-only v37
đã hoàn tất nhưng chỉ đạt 108/122 coverage, còn 14 query thiếu negatives và 0
điểm joint-feasible. Verdict là `KILL_POOL80_FEASIBILITY`; không rerun, widen
tiếp hoặc relax filter trên cùng evidence. Các lệnh dưới đây chỉ giữ cho mục
đích tái lập/audit:

```powershell
python scripts/kaggle_cli.py push-dataset d1-v36
python scripts/kaggle_cli.py run d1-pool80-score
```

Vì coverage/hardness joint gate fail, selected-policy certification queue 480
không được tạo và mini-train không được phép. Contract và kết quả:
`docs/research/d1-v3-pool80-contract-2026-09-18.md`,
`docs/experiments/d1-v3-pool80-result-2026-09-18.md`.

```powershell
# Lệnh được giữ để audit fail-fast; policy hiện tại sẽ dừng ở Phase A.
powershell -ExecutionPolicy Bypass -File scripts/run_d1_kaggle_chain.ps1 start

# Kiểm tra runner hiện tại
powershell -ExecutionPolicy Bypass -File scripts/run_d1_kaggle_chain.ps1 status

# Chỉ pull sau khi runner cuối đã COMPLETE
powershell -ExecutionPolicy Bypass -File scripts/run_d1_kaggle_chain.ps1 pull
```

Preflight blocked hoặc output cuối phải nằm dưới root mới
`artifacts/challengers/d1-v2-rc-safeband-20260917-<run-id>/`, không overwrite
v35/v36. Review queues lưu `maxp_chunk_id`, raw MaxP logit và passage đầy đủ.
`KILL_D1_FEASIBILITY` là gate hiện tại và có nghĩa `MINI NOT RUN BY DESIGN`.
Không được relax threshold/cap, backfill D0 hay chạy lại các policy P10/C-v1
cũ để né gate v2/v3. Một
mini pass trong policy tương lai cũng chỉ cho phép request full experiment;
không tự chạy production 2.351 bước và không được dùng để `ADOPT`.

### Semi-hard C ranks 6--40 (mini đã hoàn tất)

Policy `D1-C-SH6-40-v1` là một challenger mới, không sửa parser và không dùng
risk filter v2/v3. Nó uniform-sample năm negatives từ serving ranks 6--40 sau
hard guard; 300 nhãn chỉ làm development audit và không được mount hoặc train.
No-GPU audit đã khóa full top-40 payload, selection/pairs replay và hashes tại:

`artifacts/challengers/d1-c-semihard-6-40-20260918-policy-audit-002/`.

Controller biệt lập đã chạy chain versions 38--40 và pull output version 40:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_d1_semihard_kaggle_chain.ps1 start
powershell -ExecutionPolicy Bypass -File scripts/run_d1_semihard_kaggle_chain.ps1 status
powershell -ExecutionPolicy Bypass -File scripts/run_d1_semihard_kaggle_chain.ps1 pull
```

`start` kiểm tra hash/core gates của audit trước khi push. Chain là
`index-lexical -> index-dense -> d1-semihard-mini`; output không publish thành
dataset và không đụng production pointers. Contract đầy đủ:
`docs/research/d1-c-semihard-6-40-contract-2026-09-18.md`.

Paired shadow 256 query của mini cho Recall@5 D0 0,885091 và D1-C 0,881185
(delta -0,003906), rescued/lost 3/3, bootstrap 95% CI
[-0,023438; +0,015625]. Run không chạm kill gate đã khóa nhưng không có bằng
chứng gain; verdict `PARK`, full experiment chỉ là tùy chọn và tuyệt đối chưa adopt
production. Artifact và audit đầy đủ:
`docs/experiments/d1-c-semihard-6-40-mini-result-2026-09-18.md`.

### D2 grouped objective (mini đã hoàn tất)

D2 dùng nguyên 497 group D1-C đã khóa để so sánh fresh grouped-BCE với
grouped-LCE tau=1.0. Batch train là 1 group/GPU = 6 pairs/GPU trên đúng 2 T4;
global update gồm 2 groups/12 pairs. Hai arm cùng initialization, thứ tự,
padding và 249 optimizer steps, nên biến chính duy nhất là loss objective.

Kaggle version 42 hoàn tất và được pull về:

`artifacts/challengers/d2-grouped-lce-20260918-grouped-objective-mini/`.

Audit xác minh 42/42 hashes, 497/497 group và checkpoint loadable. Grouped-LCE
Recall@5 0,888997 so với grouped-BCE 0,882161, delta +0,006836; rescued/lost
4/2, median margin +0,136963 và mọi gate mini đạt. Verdict `PROMOTE` chỉ cho
phép đăng ký full experiment; CI hậu kiểm [-0,0078125; +0,0234375] còn chứa 0
và không được dùng shadow này để tune tiếp. Báo cáo:
`docs/experiments/d2-grouped-lce-mini-result-2026-09-19.md`.

Mỗi step đều log recall nếu có:
- `retrieve-candidates`: Recall@40 doc-window hybrid (đúng candidate set 40 docs, không phải pool toàn corpus) + Recall@5 doc-window, candidates/câu
- `score-zeroshot`: Recall@40 reranked + confusion rate
- `mine-pairs-v3`: Mining recall (% câu có ≥1 positive mined)
- `train-reranker`: Training loss
- `eval-full`: Recall@5 dev

Các phase model/scoring dài log lifecycle `tokenizer -> materialize weights ->
move device -> ready`, GPU memory khi có, và heartbeat mỗi 10 query với elapsed,
throughput, ETA cùng số passage đã xử lý. Cơ chế này dùng chung cho D1 mini,
pool80/zero-shot diagnostic và `evaluate`/`predict` full; thanh
`Loading weights: 100%` không còn là tín hiệu cuối duy nhất trước scoring.

### Mining pipeline — retrieval-based doc-level, tối đa Recall@5

```
retrieve-candidates (hybrid RRF 40 docs × 5 chunk/doc → 200/câu, MaxP window)
  → mine-pairs-v3 (CPU, mine hard DOC mà retriever đưa lên — retrieval-based semi-hard)
  → train-reranker (doc-level MaxP: 1 pos doc +5 hard doc, mỗi doc max 5 chunk)
```

`score-zeroshot` giữ làm **diagnostic tùy chọn** (`run score-zeroshot` riêng, không chặn chain chính) — đo confusion/re-rerank, không bắt buộc cho mine.

Mine doc-level: mỗi doc 5 chunk, `doc_score = max(5 chunk sparse)`, pos = gold doc có max sparse cao nhất, hard docs = non-gold trong window `doc_rank>neg_min_rank` và `sparse <= perc_pos*pos` (guard false-negative), `dedup 2/doc`, random semi-hard.

Mỗi step produce intermediate artifact riêng, fault domain tách rõ:
- Retrieve sai → rrf/index problem (sai window 40 doc).
- Mining sai → logic chọn hard doc (PercPos/dedup/rank).

## Datasets

| Dataset | Nội dung | Push từ |
|---|---|---|
| `legalir-data` | data (legalir + legalqa) | local `push-dataset data` |
| `legalir-out-lexical` | lexical TF-IDF joblib production (local + kernel push cùng nội dung) | kernel `index-lexical` |
| `legalir-out-index` | dense cache (FAISS npz) | kernel `index-dense` |
| `legalir-out-candidates` | `candidates_top40.jsonl` (40 docs × 5 chunk/doc → 200/câu, MaxP window) | kernel `retrieve-candidates` |
| `legalir-out-scores` | `reranker_scores.jsonl` (diagnostic 200/câu, DataParallel) — không chặn chain | `run score-zeroshot` riêng |
| `legalir-out-pairs-v3` | `training_pairs_v3.jsonl` (doc-level 1 pos +5 hard) | kernel `mine-pairs-v3` |
| `legalir-out-reranker` | `models/reranker-lora/` (LoRA adapter) | kernel `train-reranker` |
| `legalir-out-rankings` | `rankings_dev_full.json` + boosters | kernel `eval-full` + `train-ltr` |

### Lưu ý mount (bug 15/09)

- Push dùng `--dir-mode zip` → dataset mount chứa `<dir>.zip`.
  `extract_dataset_dir` tự bung nested zip (chịu cả 2 layout: giữ prefix
  `dense_cache/...` hoặc file phẳng). Không bung tay trên kernel.
- Pool chunk→doc luôn dùng `lexical.chunk_document_indices` (int position);
  `document_id` là str, không đưa vào `np.maximum.at` (IndexError).

## Ctrl+C / Resume

- Kernel vẫn chạy trên Kaggle khi Ctrl+C local.
- Chạy lại `run <step>` → thấy state → poll tiếp (không push kernel mới).
- `clear-state` khi kernel đã chết.

## Lỗi thường gặp

| Triệu chứng | Xử lý |
|---|---|
| Dataset chưa tồn tại | `push-dataset data` trước |
| Kernel `queued` lâu | Kaggle bận — chờ |
| Kernel `error` | `pull-output` → xem log |
| `kaggle ... 403` | Kiểm tra `.env` |

## Hạn chế

- Log realtime không stream về local — xem trên web.
- Quota GPU free ~30h/tuần (reset Chủ nhật UTC), session tối đa 12h.
