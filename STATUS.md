# Trạng thái dự án

Cập nhật: 2026-09-19 (Asia/Saigon).

## Git và phạm vi thay đổi

- Working branch/merge target: `minhphu` tại
  `1c924b23d6eeaaaa59bef2ffda510ed191195d7f`.
- Merge source `main` (`MERGE_HEAD`):
  `c913fd26f57ca76ca573c403b893a9945d255ee8`.
- Merge-base: `e05de644a343fa1c19c5ce2d2cd1f35d75b43932`.
- Merge đang được giải quyết trong working tree; không tự tạo merge
  commit, không push và không dịch chuyển nhánh `main`.
- Thư mục `kaggle/` có dữ liệu untracked từ trước; phải giữ nguyên.
- Mọi thay đổi của phiên này chỉ nằm ở working tree local, chưa commit.

## Quyết định về auto-chain

Không lấy controller tuần tự từ `minhphu`. `main` đã có cơ chế tốt hơn cho nhu
cầu hiện tại: distributed fire-and-forget chain. Sau khi input dataset `data` đã
được push và sẵn sàng, lệnh:

```powershell
python scripts/kaggle_cli.py run-chain
```

push kernel đầu tiên. Kernel thành công sẽ collect output, push dataset trung
gian, chờ version mới `ready`, rồi tự gọi kernel kế tiếp. Không cần người dùng
đợi và kích hoạt từng step.

Production chain sau merge giữ nguyên theo `main`:

`index-lexical -> index-dense -> retrieve-candidates -> mine-pairs-v5 -> train-reranker-v5 -> eval-v5 -> predict-private`

Chain challenger mới giữ index/retrieval/multi-positive mining của `main`,
rồi chỉ thay phần reranker training:

`mine-pairs-v6 -> train-lce-base -> mine-d1c -> train-lce-d1c -> eval-lce-d1c -> predict-lce-d1c`

Checkpoint `out-reranker-lce-d1c` cho phép predict thẳng; LTR cũ của
`minhphu` được giữ dưới dạng nhánh tùy chọn:

```powershell
python scripts/kaggle_cli.py run-chain --chain chain-lce-d1c
python scripts/kaggle_cli.py run-chain --chain chain-lce-d1c-ltr
```

Lưu ý: `run-chain` không tự upload input organizer. Bước chuẩn bị một lần vẫn là:

```powershell
python scripts/kaggle_cli.py push-dataset data
```

### Hardening trong working tree

`scripts/kaggle_runtime.py` đã được siết fail-fast:

- `push_dataset()` phải đọc được version cũ và chỉ trả thành công khi thấy
  **version mới** ở trạng thái `ready`;
- thiếu output, push lỗi, dataset error hoặc timeout đều trả lỗi và chặn handoff;
- preflight chỉ chấp nhận mount dataset ở trạng thái `ready` và xử lý đúng các
  step không có mount;
- push kernel kế tiếp thất bại làm kernel hiện tại exit lỗi thay vì báo thành
  công giả;
- regression tests được thêm vào `tests/test_kaggle_push_poll.py`.

Trước hardening, runtime có thể chỉ log lỗi publish rồi vẫn push step sau; nếu
dataset cũ còn tồn tại, step sau có nguy cơ dùng artifact stale.

## Kết quả khảo sát dự án

### Mục tiêu và metric

- Task 1 LegalIR: Recall là chính, Precision phụ; tối đa 5 documents/câu.
- Task 2 LegalQA: METEOR chính, ROUGE-L phụ; hiện on hold.
- Best lịch sử Task 1: public Recall 0,9343 / Precision 0,2010 (02/09).
- Baseline tái lập với data hiện tại khoảng 0,930; pairs champion cũ không tái
  tạo do corpus organizer drift.

### Pipeline Task 1 hiện tại

- Chunk pháp luật theo Điều/Chương/đánh số, cache theo fingerprint.
- Sparse: TF-IDF word+char, max-pool chunk -> document, cộng reference và
  metadata signals.
- Dense: SentenceTransformer + FAISS/cosine cache; production dùng cùng chunk
  layout với sparse.
- First-stage fusion: RRF.
- Reranker: BGE reranker LoRA, top-40 docs, MaxP top-5 chunks/doc.
- LTR: LightGBM LambdaRank, 6 score channels + 11 pair features + hierarchy
  cross-candidate features, OOF 5-fold.
- Submission validation khóa 3–5 IDs và schema ZIP/JSON chính xác.

### Bài học nghiên cứu đã khóa

- MaxP là gain inference rõ; tăng số pairs kiểu v4/v5 không thay thế được.
- Weighted/dense fusion không tự cải thiện end-to-end do distribution shift;
  RRF được giữ vì bảo toàn candidate do một retriever tin mạnh.
- 1 epoch/full-v3 thắng micro; 2 epoch đã overfit dù train loss tiếp tục giảm.
- LTR phải đánh giá OOF honest; in-sample dev score không hợp lệ.
- LLM fixer/pointwise scorer đã fail gate; xem như negative result, không lặp
  lại nếu không có giả thuyết mới phá đúng failure mode.
- Corpus/data version là biến load-bearing. Pin hash/version trước mọi run mới.

### Drift tài liệu cần nhớ

- `docs/system_architecture.md` còn vài mô tả lịch sử như `+ db`, DuckDB và
  FeatureReranker, trong khi `main` đã xóa các phần đó.
- Một số doc/README module mô tả thí nghiệm cũ. Dùng code + tests +
  `configs/production.yaml` làm nguồn sự thật cao hơn.
- `docs/benchmark.md` và `docs/experiments/timeline.md` là biên bản bằng chứng,
  không phải danh sách step đang sống.

## Tình trạng kiểm thử của phiên này

- `uv` không có trong PATH và `.venv\\Scripts\\python.exe` hỏng vì trỏ tới
  Python đã không còn ở
  `C:\\Users\\USER\\AppData\\Local\\Programs\\Python\\Python312`.
- Đã dùng Python bundled với `.venv/Lib/site-packages` qua `PYTHONPATH`.
  Kiểm tra sau khi giải quyết merge và thêm chain LCE–D1-C:
  **234 passed, 16 skipped**.
- `ruff check src tests scripts`: pass.
- `compileall -q src scripts tests`: pass.
- `quick_validate.py` cho cả hai skill project-local: pass.
- Khi môi trường dự án được khôi phục, chạy lại:

```powershell
uv sync --extra ml
uv run pytest -q
uv run ruff check src tests scripts
```

## D1 incumbent-aware mini-train trên Kaggle (17/09)

- Kaggle version 35 dừng trước GPU vì dataset remote thiếu file không được D1
  tiêu thụ là `data/README.md` (598 bytes). Fingerprint gate đã được thu hẹp
  đúng vào corpus, train JSON và dev JSON của LegalIR; vẫn fail loud nếu một
  input thực sự được tiêu thụ bị drift.
- Version 36 hoàn tất D0 và D1-P10, mỗi arm đúng 40 step trên 2 Tesla T4; tổng
  runtime 2.580,13 giây. Output đã pull về
  `artifacts/challengers/d1-local-20260917-kaggle-mini/`. Không publish dataset,
  không chạy production chain và không sửa submission.
- 122 query train hợp lệ, 732 pairs/arm, shadow 32 query. D0 và D1 đều có
  Recall@5 = 0,84375 và Precision@5 = 0,175; delta bằng 0, không rescued/lost,
  bootstrap CI `[0, 0]`. Đây là kết quả trung tính/inconclusive.
- P10 có ambiguity 106/610 = 17,38%; policy C diagnostic có 109/610 = 17,87%.
  Cả hai vượt gate đã đăng ký là tối đa 15%, dù các gate hardness còn lại đạt.
- Version 36 có lỗ hổng provenance: candidate hash tính trên 160 query ban đầu
  nhưng bundle thiếu 6 manifest của query D0 không đủ điều kiện. Các hash đã
  ghi, replay pairs, steps, positive map và scored→selection vẫn khớp, nhưng
  không thể tái dựng toàn payload candidate. Evidence status vì vậy là
  `INVALID_PROVENANCE`.
- Bundle tương lai bắt buộc lưu `candidate_manifest_full.json`; fixture cuối đã
  xác nhận contract mới. Đã tạo `manual_review_enriched.jsonl` 200 dòng nhưng
  human false-negative audit vẫn chưa hoàn tất.
- Verdict: **KILL / DO NOT SCALE** P10-v1 và C-v1 hiện tại; **PARK** hướng D1
  tổng quát. Không chạy full D1 trước khi có guard mới dựa trên audit metadata,
  văn bản sửa đổi/thay thế và missing labels. Chi tiết ở
  `docs/experiments/d1-local-implementation-audit-2026-09-17.md`.
- Deep research sau audit chốt broader D1 thành **PIVOT có giới hạn**, không phải
  CONTINUE: chỉ thử một policy `D1-v2-RC-SafeBand-v1` dùng legal provenance,
  calibrated false-negative risk và semi-hard band. Bước kế tiếp có information
  gain cao nhất là diagnostic full-manifest không GPU + independent weighted
  contamination audit; chưa được train full và chưa iterative mining. Nếu policy
  không đồng thời đạt unsafe-rate UCB ≤5%, exact 1:5 coverage 100% và hardness
  gate thì **KILL broader D1**. Quyết định và protocol đầy đủ ở
  `docs/research/d1-v2-decision-2026-09-17.md`.
- Chain D1 biệt lập để người dùng tự chạy sau này:
  `scripts/run_d1_kaggle_chain.ps1`; chain này không nằm trong production
  `run-chain` và không publish challenger.

## D1-v2 RC-SafeBand Phase A (17/09)

- Đã thêm implementation riêng `src/legal/training/d1_v2.py` cho feature
  manifest, conservative hard-exclude/quarantine, review sampling, frozen human
  label taxonomy, L2 logistic + isotonic calibration, risk/delta threshold grid,
  deterministic safe-band family-cap=2, exact 1:5 materialization và byte replay.
  P10/C cũ chỉ còn để diagnostic/replay; production config không đổi.
- No-GPU preflight `scripts/d1_v2_phase_a.py` đã chạy trên scored payload v36,
  sinh 4.880 feature rows cùng hai queue không overlap: calibration 300 và
  certification-reserve 480. Mỗi row có raw MaxP, `maxp_chunk_id` và passage.
- Không tìm thấy human adjudication hợp lệ: `valid_supplied=0`, thiếu 300/300
  calibration và 480/480 certification-reserve labels. Không fit risk model,
  không freeze threshold và không khởi tạo trainer/GPU.
- Controller hiện chạy preflight trước `_push_step`. Lệnh `start` thực tế ngày
  17/09 tạo bundle
  `artifacts/challengers/d1-v2-rc-safeband-20260917-controller-preflight-20260917-212608/`
  rồi exit 1 có chủ đích; `kaggle_chain_started=false`, không có run-state và
  không push `index-lexical`, `index-dense` hay `d1-mini-train`.
- Wrapper PowerShell được sửa hai lỗi hạ tầng phát hiện khi chạy thật: chuỗi
  non-ASCII không parse trên Windows PowerShell 5.1 và array một phần tử bị
  unroll làm mất đối số `run-d1-chain`.
- Bundle preflight có exact scored source snapshot và mọi output tự hash-verify.
  Nó không dùng v36 để tuyên bố gate khoa học: upstream v36 vẫn
  `INVALID_PROVENANCE` vì thiếu `candidate_manifest_full.json`.
- Kết quả đúng research contract: `MINI NOT RUN BY DESIGN`; final verdict
  **`BLOCKED_MISSING_GROUND_TRUTH`**. Không có Kaggle version/job mới để pull.

## D1-v2 calibrated Phase A (18/09)

- Người dùng repository xác nhận đã trực tiếp review lại đủ 300 calibration
  rows. File chuẩn hóa giữ nguyên provenance reviewer model và thêm human
  adjudicator; audit có `calibration_complete=true`, 292 safe và 8 unsafe
  (4 confirmed relevant, 4 likely relevant), không có row lỗi.
- Risk model L2 logistic + isotonic đã fit no-GPU: cross-fitted Brier
  `0.025593827367175154`. Lưới preregistered có 68 điểm; 17 điểm qua safety
  Bonferroni familywise, nhưng **0 điểm** qua đồng thời safety + exact 1:5
  coverage + hardness.
- Điểm diagnostic tốt nhất có weighted unsafe `0.0035442`, one-sided UCB
  `0.0439262`, hardness pass, nhưng chỉ đủ 5 negatives cho 105/122 query
  (`86,07%`); 17 query fail sau frozen band và family cap.
- Verdict theo protocol: **`KILL_D1` / `KILL_D1_FEASIBILITY`**. Trainer/GPU và
  Kaggle chain không khởi động; không relax threshold/cap, không D0 backfill,
  không yêu cầu review certification vì feasibility đã fail.
- Bundle tự hash-verify 19/19 file:
  `artifacts/challengers/d1-v2-rc-safeband-20260917-human-adjudicated-grid-20260918/`.
  Báo cáo: `docs/experiments/d1-v2-phase-a-calibration-2026-09-18.md`.
- Source v36 vẫn `INVALID_PROVENANCE` cho mọi positive/adoption claim vì thiếu
  `candidate_manifest_full.json`; production config, model pointer và
  submission không đổi.

## D1-v3 Pool80 score-only result (18/09)

- Theo yêu cầu người dùng, đã đăng ký một exploratory policy chỉ đổi
  `candidate_k` từ 40 lên 80. Lower edge D0, risk/delta filters, family cap 2
  và deterministic uniform random sampling được giữ nguyên; không top-down.
- Core D1 manifest/scoring validation chấp nhận đúng hai cửa sổ `{40, 80}`;
  `configs/production.yaml` vẫn khóa serving ở 40.
- Frozen input đã publish thành `legalir-d1-v36-calibration` v1. Kaggle kernel
  v37 hoàn tất score-only trên 2 Tesla T4, runtime manifest 3.004,68 giây và
  exit 0. Output nằm ở
  `artifacts/challengers/d1-v3-pool80-score-20260918-pool80-score/`.
- Integrity đạt: 11/11 hash khớp; 122 query duy nhất, đúng 80 docs/query ở cả
  candidate và scored manifest, dev overlap 0, full candidate payload có mặt.
  Không có trainer/checkpoint; `trainer_initialized=false` và
  `gpu_training_started=false`.
- Cả 17 điểm safety chuyển tiếp đều fail joint gate. Điểm tốt nhất chỉ tăng
  coverage từ 105/122 lên 108/122, hardness pass nhưng còn 14 query không đủ 5
  negatives. Rescued `125508`, `28432`, `41588`; lost 0.
- Chỉ `41588` thực sự cần tail ranks 41–80. Hai query cứu còn lại đổi trạng thái
  do within-query quantile tái tính trên 80 làm risk prediction đổi. Trên 4.880
  row overlap, chunk MaxP không đổi nhưng quantile đổi 4.736 row, risk đổi 498
  và safe-band inclusion đổi 122; vì vậy top-40 calibration đúng là chỉ
  transferred diagnostic.
- Verdict: **`KILL_POOL80_FEASIBILITY`**. Queue certification 480 không được
  tạo, mini-train vẫn bị cấm. Theo stop rule, không widen tiếp hoặc relax
  lower/risk/delta/cap trên cùng evidence. Báo cáo:
  `docs/experiments/d1-v3-pool80-result-2026-09-18.md`.
- Pull output lớn hơn giới hạn 120 giây; controller đã tăng riêng timeout tải
  kernel output lên 600 giây và có regression test. Production config,
  incumbent model và submission không đổi.

## D1-C semi-hard ranks 6--40 audit (18/09)

- Đã khóa policy mới `D1-C-SH6-40-v1`: uniform sample không hoàn lại năm
  non-gold documents từ serving pre-LTR ranks 6--40; chỉ dùng hard guard. Không
  dùng risk filter/delta/lower edge của v2/v3, không sửa parser, không family cap
  và không backfill ngoài window.
- 300 human adjudications chỉ dùng development audit, không tham gia selection
  hoặc training. Trong pool ranks 6--40 có 264 labels: 259 safe, 3 likely
  relevant, 2 confirmed relevant. Weighted unsafe 1,9674%, Kish n=257,88 và
  one-sided 95% UCB=3,9665%. Frozen selected set trùng 34 labels, unsafe=0.
- Audit dùng full candidate/scored payload v37, xác minh 11/11 source hashes,
  derive lại serving top-40 và recompute rank trong top-40. Coverage đạt 122/122,
  exact 610 negatives, pool nhỏ nhất 33 docs/query, pair replay byte-identical và
  trainer preservation pass. Artifact:
  `artifacts/challengers/d1-c-semihard-6-40-20260918-policy-audit-002/`.
- Selected p50/p75 raw logit -2,834/-1,176 đều khó hơn D0 -3,248/-1,312; tỷ lệ
  query mean khó hơn D0 là 56,56%, chưa đạt gate P10 lịch sử 60%. Ambiguity
  115/610 chỉ báo diagnostic vì parser không đổi và không dùng để filter.
- Sau human go-ahead, chain biệt lập versions 38--40
  `index-lexical -> index-dense -> d1-semihard-mini` đã hoàn tất; output version
  40 được pull về `kaggle/output/20260918-200652/` và unpack dưới
  `artifacts/challengers/d1-c-semihard-6-40-20260918-sh6-40-mini/`. Production
  config/model/submission không đổi.
- Audit xác minh 46/46 artifact hashes (2.083.624.552 bytes), full candidate và
  scored-selection provenance, pair replay, không dev leakage, cùng 497 query /
  2.982 rows / positive map và đúng 187 optimizer steps cho mỗi arm. 512 query
  requested giảm còn 497 D0-eligible do 7 gold ngoài window và 8 query thiếu D0
  negatives; shadow giữ đủ 256 query.
- Paired shadow: D0 Recall@5 0,885091 so với D1-C 0,881185, delta -0,003906;
  Precision@5 delta -0,001563; rescued/lost 3/3; bootstrap 95% CI
  [-0,023438; +0,015625]. Hai query multi-gold còn mất recall một phần, giải
  thích vì rescued/lost cân bằng nhưng Recall@5 vẫn giảm. Margin gold-blocker
  cũng giảm 1,18296 -> 1,04131.
- Mini không chạm kill gate đã khóa (-0,005 hoặc lost-rescued >=3), nhưng không
  có directional gain và bất định còn rộng. Verdict:
  **`PARK`** (full experiment chỉ là tùy chọn); cấm adopt production. Có 37
  selected negatives trùng document với bộ 300 nhãn development nhưng chỉ 27
  giữ nguyên MaxP passage: 26 safe và 1 `likely_relevant`; 10 passage đã đổi
  nên không chuyển nhãn trực tiếp. Nhãn không tham gia selection/training và
  không phải certification độc lập.
  Báo cáo: `docs/experiments/d1-c-semihard-6-40-mini-result-2026-09-18.md`.
- Đã harden observability cho các lần chạy sau version 40: dense/reranker log
  riêng tokenizer, materialize weights, move-to-device và ready (kèm GPU memory);
  D0/D1/pool80/zero-shot và full evaluate/predict có heartbeat mỗi 10 query với
  passage count, elapsed, throughput và ETA. Reranker còn phát heartbeat theo
  batch nếu một query kéo dài hơn 60 giây. Thay đổi chỉ là logging, không đổi
  score, config, artifact contract hay kết quả kernel version 40 (cơ chế log
  mới chỉ áp dụng cho các run sau).

## D2 grouped-LCE mini result (19/09)

- Kaggle runner version 42 đã hoàn tất và output được pull về
  `artifacts/challengers/d2-grouped-lce-20260918-grouped-objective-mini/`.
  Version 41 trước đó fail trước trainer vì validator kiểm
  `retrieval_blend` nhầm layer; regression đã được sửa và test.
- Audit local PASS: 42/42 declared artifact hashes khớp; 497 group / 2.982
  pairs đều đúng 1 positive + 5 unique negatives; hai safetensors loadable,
  cùng initialization/order/batch/padding và đúng 249 optimizer steps/arm.
- Paired primary: grouped-LCE Recall@5 0,888997 so với grouped-BCE 0,882161,
  delta +0,006836; Precision@5 +0,001563; median margin +0,136963;
  rescued/lost 4/2. LCE cũng cao hơn old row-BCE anchor 0,881185.
- Mọi preregistered mini gate pass, nên verdict **`PROMOTE` sang full
  experiment**. Không adopt production: shadow 256 là smoke-only; bootstrap
  95% CI [-0,0078125; +0,0234375] chứa 0, sign-test p=0,6875 và Recall@1 giảm
  từ 0,630859 xuống 0,615234.
- Không tune tau/batch/negative policy trên cùng shadow. Production config,
  model pointer, D1-C artifacts và submission giữ nguyên. Báo cáo:
  `docs/experiments/d2-grouped-lce-mini-result-2026-09-19.md`.

## Cleanup trước clean retrain (16/09)

- Đã khóa tree hash của `data/` là
  `96d6dccb8cf1a046117dc3de5edeff2641a5264590ea4b5f7d67ef222f04cc4f`;
  chi tiết và checksum ba run cũ nằm ở
  `docs/experiments/retrain-audit-2026-09-16.md`.
- Giữ nguyên mọi raw output, đặc biệt `20260909-082233`,
  `20260910-080441`, `20260911-214919`.
- Đã chuyển `artifacts/` latest-wins cũ vào
  `kaggle/quarantine/20260916-pre-retrain/artifacts/`; tạo lại `artifacts/`
  trống chỉ có `.keep`.
- Đã xóa staging tái tạo được `kaggle/dataset-stage/` (~2,82 GB) và generated
  `kaggle/kernel/`. Không thay đổi dataset/version remote.
- Input Kaggle quan sát trước cleanup cho thấy latest `out-reranker` có
  checkpoint 6800/7056 (3 epoch), nên `out-reranker` và downstream
  `out-rankings` hiện phải xem là nhiễm cho tới khi full chain sinh version mới.
- Clean run phải bắt đầu từ `index-lexical`, không resume ở train/eval, vì cả
  corpus lẫn tầng retrieval đã drift. Không thể cam kết đúng 0.9343; baseline
  tái lập có bằng chứng hiện tại gần 0.9307.

## Bước thử nghiệm kế tiếp đề xuất

1. Không mini-train hoặc retune D1 P10/C/v2 trên cùng calibration; broader D1 đã
   chạm điều kiện KILL preregistered.
2. Chuyển ngân sách nghiên cứu sang lever độc lập ngoài broader D1, với contract
   và non-dev evidence mới; không coi một biến thể threshold/cap là lever mới.
3. Dùng một production-chain slice rẻ để kiểm chứng handoff fail-fast trước
   full 8 bước; không dùng cấu hình 3 epoch từ `minhphu`.

## Fix SaveKernel HTTP 400 — payload nhúng 2 lần (22/09, working tree chưa commit)

- Root cause: `render_script` (`scripts/kaggle_cli.py`) dùng `str.replace`
  toàn cục, trong khi docstring `scripts/kaggle_runtime.py:3-4` nhắc lại token
  `__B64_ZIP__` (cùng `__ARGS__`/`__MOUNTS__`/`__ENV_VARS__`/`__PUSH_DATASETS__`).
  Payload base64 512KB bị nhúng 2 lần → staged `kaggle_run.py` 1.070.927 bytes
  > giới hạn source Kaggle ~1 MiB → SaveKernel HTTP 400. Metadata, auth
  (401/403 loại trừ), datasets mount đều đã xác minh OK.
- Fix (không đổi logic/algo/contract, kernel vẫn self-contained, không dataset
  source mới, resume/handoff giữ nguyên):
  - `kaggle_runtime.py`: docstring không còn chứa token `__...__`.
  - `kaggle_cli.py render_script`: fail-fast khi placeholder ≠ đúng 1 occurrence.
  - `pack_source`: zip+gzip compresslevel 1→9, gzip mtime=0 (decoder-transparent,
    artifact byte-ổn định); walk prune `_source_files()` (đỡ quét `.venv`,
    cùng tập file với rglob cũ — có test khóa).
  - `push_kernel`: preflight `check_kernel_size()` — die loud khi vượt
    1.048.576 bytes, warn khi vượt 900.000.
- Đo sau fix (render đúng args mine-pairs-v6): staged 495.168 bytes, payload
  đúng 1 bản — dưới cả giới hạn Kaggle lẫn ngưỡng 900KB.
- Test mới `tests/test_kernel_pack.py`: 8 passed. Full suite local
  (`PYTHONPATH=src`, system Python 3.13 — `.venv` hỏng, `uv`/`ruff` vắng mặt):
  **328 passed, 25 skipped, 3 failed** — cả 3 fail đều do môi trường, không liên
  quan diff: 2 `test_training.py` thiếu extra ML (`sentence-transformers`/peft),
  1 `test_d1_kaggle_step.py` PermissionError WinError 5 khi stat file artifacts.
- Chưa push/run Kaggle lại — chờ người dùng xác nhận.

## Audit Kaggle mine-d1c-full exit -9 (21/09, working tree chưa commit)

- Kernel v50 `mine-d1c-full` chết SIGKILL sau ~103 phút im lặng ngay sau
  `Dense model ready`, tức bên trong `build_candidate_manifest`
  (retrieval ~6500 query, ~0,9s/query — đúng workload, không treo).
- Chẩn đoán chính (plausible, chưa confirm): CPU RAM OOM do tích lũy toàn bộ
  chunk text 40×5/query trong `rows` (~GB) + spike `canonical_json_bytes(rows)`
  + (sau đó) 3 bản manifest cùng lúc; smoke 500 query chỉ bằng ~1/13 nên qua.
  VRAM OOM và timeout đã loại trừ từ source (reranker chưa load; timeout 11h).
- Audit bổ sung mine-v5f vs mine-d1c-full: V5 giữ 6 passages/query (~120MB),
  D1-C giữ 200 passages/query (~4–8GB) rồi deepcopy 2 lần + serialize 3 lần —
  cùng chi phí compute, khác retention. `mine-v5f` KHÔNG dùng frozen retrieval
  (tự retrieval lại; mount exp-v5f-retrieval là dead mount).
- Quyết định: KHÔNG rerun bản cũ. Triển khai streaming `mine-d1c-stream`:
  translate frozen train_candidates (đã xác minh: 6500 query đúng thứ tự
  train.json, 40 docs unique, doc_rank 1..40, chunk_rank liên tục) + pipeline
  O(1) RAM/query (translate→score→select→pairs, sidecar JSONL, hash incremental
  cùng digest, manifest single-JSON byte-identical đã chứng minh bằng test).
  Chain `mine-d1c-full` đã trỏ sang entrypoint mới; rerun duy nhất step này
  khi sẵn sàng (không tốn quota khác).
- UPDATE 21/09: scoring đơn tiến trình quá chậm (330/6500, ETA ~900 phút ≈
  8,7s/query → tổng ~15,7h > timeout 11h của `run()` nên job hiện tại chắc
  chắn không xong). Phân tích `main()`/`collect_outputs()`: timeout của
  wrapper vẫn gom partial sidecar về output (resume được), nhưng stop tay
  (SIGKILL) thì mất hết vì sidecar nằm ở working dir. Quyết định: STOP job
  hiện tại để giữ quota, chấp nhận chấm lại từ đầu; triển khai sharding 2 GPU
  trong `mine-d1c-stream` (`--parallel 2`, mỗi shard 1 GPU, merge round-robin
  deterministic, bytes đồng nhất đã test) → ETA ~8,5h vừa trong timeout 11h.
  Lệnh rerun duy nhất: `run-chain --chain chain-v5-lce-d1c --from mine-d1c-full`.
