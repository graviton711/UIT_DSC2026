# Direction 1: incumbent-aware self-mining — 2026-09-17

> Phạm vi: Task 1 LegalIR. Tài liệu này cụ thể hóa Direction 1 thành mining
> policy và experiment contract có thể triển khai/falsify. Nó **không** ghi
> nhận một experiment đã chạy, không sửa source/config, không chạy Kaggle và
> không thay đổi remote state.
>
> Nguồn sự thật đã audit: code/tests tại `main` commit
> `aaf5834ee8572b4c9ab641a8115d2421ec6ad842`, `configs/production.yaml`,
> `STATUS.md`, benchmark/timeline và retrain audit. Local artifact chỉ được gọi
> là clean incumbent khi run manifest khóa đủ code/data/index/pairs/adapter SHA;
> chỉ có tên path hoặc đúng `global_step` là chưa đủ provenance.

## 1. Executive decision

**Direction 1 vẫn là experiment ưu tiên số 1 và vẫn là một experiment thuần về
phân phối negative.** Giữ nguyên model, loss, positive policy, LoRA, optimizer,
2351 steps, candidate top-40, five production-selected chunks/document, MaxP,
retrieval blend và LTR. Không ghép LCE, sample weight, curriculum hoặc vòng
self-mining thứ hai vào experiment đầu.

Quyết định cụ thể:

1. **Không giữ rank window 6–30 làm policy chính.** Hai mốc 6 và 30 là
   pragmatic prior từ một hệ DRiLL 2025, không phải optimum đã tune trên task
   này. Giữ nó làm comparator bảo thủ duy nhất.
2. **Không dùng absolute sigmoid margin 0.02 làm false-negative guard.** Nó
   không ổn định theo vùng xác suất và chưa có evidence on-task. Lưu raw logit,
   phân tích `delta_logit`, còn quyết định safe/quarantine phải dựa vào known
   labels, duplicate/alias provenance và manual audit.
3. **Policy chính cần test:** toàn bộ hybrid RRF top-40 non-gold documents →
   sparse-selected five chunks/document như production → frozen clean incumbent
   → MaxP document score; sau hard guard, giữ deterministic hardest safe doc và
   sample không hoàn lại bốn docs từ top-10 safe theo `softmax(raw_logit)` với
   seed 2026, tối đa hai docs trong cùng normalized family.
4. Nếu top-10 không đủ sau guard/family cap, backfill tuần tự từ safe ranks
   11–40, rồi relax **chỉ** family cap. Không được relax known-positive,
   duplicate/alias guard hay lấy random từ toàn corpus. Nếu vẫn thiếu năm,
   policy fail loud; không âm thầm bỏ query hoặc thay population.
5. Trước full train chỉ được có một challenger policy đã khóa. Diagnostic dùng
   train-only calibration slice; mini-train dùng một non-dev shadow slice;
   `dev_500` không được retrieve, score, mine hoặc dùng chọn policy.

Policy trên là **recommendation chưa có kết quả**. Verdict hiện tại là
`ADOPT FOR IMPLEMENTATION AND DIAGNOSTIC`, chưa phải `ADOPT` production.

### Evidence labels dùng trong báo cáo

- **R — direct on-task evidence:** code, artifact hoặc audit của repository.
- **D — Vietnamese legal adjacent evidence:** cùng ngôn ngữ/domain nhưng khác
  corpus, granularity, metric hoặc protocol.
- **T — general IR transfer evidence:** chỉ hỗ trợ mechanism.
- **H — unsupported heuristic:** phải audit/sweep train-only trước khi khóa.

## 2. Audit của Direction 1 hiện tại

### 2.1 Luồng production đang chạy

Luồng distributed hiện là:

`retrieve-candidates -> mine-pairs-v3 -> train-reranker -> eval pre-LTR -> LTR`

`scripts/retrieve_candidates.py` dựng hybrid RRF top-40 documents, rồi lấy năm
chunk/document theo sparse score. Đây là candidate/chunk distribution gần đúng
serving. Tuy nhiên `scripts/mine_pairs.py` không dùng clean incumbent để chọn
blocker: nó max-pool **sparse** score theo document, bỏ document ranks 1–5,
lọc bằng sparse `PercPos=0.95`, rồi random-sample semi-hard documents. File
`artifacts/reranker_scores.jsonl`, nếu tồn tại, chỉ được load làm diagnostic và
không tham gia selection.

Do đó production miner hiện đã ở mức document khi chọn negative, nhưng chưa
phải incumbent-aware MaxP self-mining. Nhận định “miner chủ yếu chunk-level” chỉ
đúng với API cũ `src/legal/training/pairs.py`; với chain đang sống, kết luận
chính xác hơn là: **document-level retrieval mining, sparse-defined hardness và
sparse-best training passage**.

### 2.2 Kết quả audit từng code finding

| Finding cần audit | Kết luận | Bằng chứng code và hệ quả cho D1 |
|---|---|---|
| Miner chủ yếu chunk-level | **Bác bỏ một phần** | `scripts/mine_pairs.py` group 200 chunks theo document và emit một passage/doc; nhưng `src/legal/training/pairs.py` vẫn mine chunk-level. Cả hai chưa chọn doc theo incumbent MaxP. D1 phải có một code path duy nhất, document-first. |
| `TransformerReranker` trả sigmoid | **Xác nhận** | `_score_passages()` lấy raw logits rồi chỉ trả `_sigmoid(logits)`. D1 phải expose cả raw logit và sigmoid, giữ API inference hiện tại không đổi. |
| `PercPos=0.95` chưa validate cho BGE legal cross-encoder | **Xác nhận** | Default 0.95 nằm trong CLI/library; production script còn áp dụng nó lên sparse score, không phải incumbent score. Con số đến từ NV-Retriever embedding mining, không phải evidence on-task. |
| Load/score lỗi có thể fallback sparse | **Xác nhận ở library miner** | `src/legal/training/pairs.py` catch lỗi load/score và warning rồi tiếp tục sparse. D1 phải raise và không tạo partial manifest. Production script không load incumbent, nên cũng chưa thỏa hypothesis. |
| Trainer có thể sort/cap lại five negatives | **Xác nhận** | `_cap_pairs_per_question()` sort mọi hard row theo `retrieval_score` giảm dần rồi lấy 5. Nếu miner emit >5 hoặc score field không đúng selection order, final five đổi âm thầm. D1 phải emit đúng 5 và loader phải assert selected IDs trước/sau cap giống hệt. |
| Candidate phải mirror hybrid top40 → five chunks → incumbent → MaxP | **Chưa thỏa đủ** | Candidate cache mirror top40/five sparse chunks; production mining không score clean adapter và cache không lưu raw logits, MaxP argmax chunk hay complete provenance. |
| Dev loại trước scoring/mining | **Không thỏa** | Cả script và library hiện retrieve/mine trước, rồi mới không ghi rows của dev. `train.json` có 7,000 IDs và `dev_500` có 500 IDs, toàn bộ 500 đều overlap. D1 phải set-subtract trước candidate generation và có scorer-spy test chứng minh zero calls cho dev IDs. |

Các gap bổ sung:

- `scripts/score_zeroshot.py` load stock `training.base_model`, không load clean
  incumbent adapter; output chỉ có sigmoid scores theo chunk và thiếu hashes.
- Candidate cache lưu `doc_rank` và sparse chunk scores nhưng chưa lưu riêng
  sparse rank, dense rank, RRF rank/score và candidate-cache SHA cần cho replay.
- Reranker inference dùng final candidate score
  `0.75 * sigmoid(MaxP logit) + 0.25 * RRF score`; D1 cần lưu cả raw scorer
  hardness lẫn exact serving pre-LTR order, không nhập nhằng hai khái niệm.
- Hiện không có manifest chứng minh negative passage chính là chunk gây MaxP.

## 3. Vì sao rank 6–30 và margin 0.02 chưa đủ căn cứ

### 3.1 Rank window 6–30

Nguồn của hai mốc:

- **6:** DRiLL simple system bỏ top-5 non-gold reranker hits vì lo near-positive
  và partial relevance.
- **30:** hệ đó chỉ xét top-30 reranker hits trước khi random-sample.
- Chính paper ghi các mining settings này là fixed pragmatic compromise vì hạn
  chế thời gian/compute, không phải extensive hyperparameter optimum. Hệ còn
  tune filtering/output trên validation gồm train + public test, nên không phải
  protocol nên chuyển nguyên sang dự án.
- Production miner của repository thực tế nhận top-40 và giữ `doc_rank > 5`,
  tức cửa sổ mặc định là **6–40**, không phải 6–30.

Vì vậy 6–30 là **D/H evidence**, không phải R evidence. Không được giả định:

- ranks 1–5 đều là false negatives; đây chính là nơi clean incumbent tự tin
  nhất và có thể chứa blocker cần học;
- ranks 31–40 quá dễ; first-stage rank thấp không đồng nghĩa incumbent logit
  thấp, nhất là khi dense và sparse bất đồng;
- skip-top5 làm giảm false-negative rate nếu chưa có manual annotation trên
  chính corpus/version hiện tại.

Trước mini-train, diagnostic trên train-only calibration slice phải báo cho năm
strata `1–5`, `6–10`, `11–20`, `21–30`, `31–40`:

| Trường bắt buộc | Định nghĩa |
|---|---|
| Candidate count | số query-document rows sau loại known gold, trước guard và sau guard |
| Unique-doc coverage | số distinct document IDs và tỷ lệ so với toàn candidate universe |
| Hardness | p10/p25/median/p75/p90 của raw logit, sigmoid và serving score |
| Old-pair overlap | exact `(query_id, document_id)` seen/unseen; passage-hash overlap báo riêng |
| Legal-family overlap | cùng normalized family với gold và redundancy trong five selected |
| Ambiguity | tỷ lệ theo reason code; không gộp missing metadata thành legal truth |
| Manual false-negative estimate | stratified sample, confirmed/likely/ambiguous/safe với Wilson 95% CI |

Manual audit tối thiểu 200 selected/counterfactual candidates, stratify theo năm
rank buckets và selection bucket. Hai reviewer độc lập nếu có thể; disagreement
được adjudicate và không tự động tính là safe.

### 3.2 Absolute sigmoid margin 0.02

Với `p = sigmoid(z)`, cùng khoảng xác suất 0.02 đại diện khoảng logit rất khác:

- `logit(0.58) - logit(0.60) ≈ -0.083`;
- `logit(0.97) - logit(0.99) ≈ -1.119`.

Do đó “negative cách gold không quá 0.02” là guard lỏng ở vùng 0.60 nhưng cực
rộng trên latent scale ở vùng bão hòa 0.99. Code hiện còn clip logit trước
sigmoid, làm probability tail mất thêm độ phân giải. Không có calibration
artifact chứng minh probability là calibrated relevance probability.

D1 phải lưu:

```text
z_doc       = max(z_chunk_1, ..., z_chunk_5)
p_doc       = sigmoid(z_doc)
z_gold_best = max(z_doc for every known gold present in the frozen window)
delta_logit = z_doc_negative - z_gold_best
```

Đồng thời lưu logit của **selected production positive**, vì positive policy có
thể chọn sparse-best gold thay vì logit-best gold. Fixed `0.02`, relative
`0.95 * p_gold`, raw-logit thresholds và rank/quantile policy chỉ là các
counterfactual overlays trong diagnostic; score closeness một mình không được
gán nhãn false negative.

Kết luận: policy chính dùng rank/top-M để xác định pool và provenance-based guard
để loại/quarantine. Raw logits dùng đo hardness và sampling, không dùng làm
legal relevance oracle.

## 4. Literature evidence

| Nguồn | Evidence có thể dùng | Không được chuyển nguyên |
|---|---|---|
| Gao, Dai & Callan 2021, LCE | **T:** negatives nên localized theo target retriever; cùng BERT, target-localized groups giúp reranking. | Paper đồng thời đổi BCE sang contrastive loss, dùng MS MARCO và top-100. D1 chỉ lấy localization mechanism; LCE là Direction 2 riêng. |
| Lu et al. 2024, HYRR | **T:** hybrid-generated training candidates tạo reranker robust hơn BM25-only/dense-only trên các first stages. | Hybrid representation, T5, listwise loss, top-250/rank10–210 ở một setting không tương đương RRF+MaxP của dự án. |
| Moreira et al. 2024/2025, NV-Retriever | **T:** positive-aware filters; TopK-PercPos 0.95 tốt nhất trong ablation của embedding training; top-1 + four sampled top-10 giữ hard negative mạnh. | 0.95, margin 0.05, top-10 và score scale là kết quả cho embedding models/BEIR, không validate BGE cross-encoder Vietnamese legal. |
| Hieu & Do 2025, DRiLL simple | **D:** BGE-v2-m3, Vietnamese legal, incumbent rerank hits, skip-top5/top30 và BCE là precedent gần. | Paper nói window là pragmatic; task/article length, F2/output filter và validation protocol khác. Không coi top-5 là false negative mặc định. |
| Tran et al. 2025, ViDRILL | **D:** Vietnamese legal; two-stage negatives ranks 10–40 rồi reretrieve, BGE reranker và group loss. | Không có isolated ablation cho mining; thay positive policy, retrievers, loss và epochs. |
| Zhou et al. 2023, R²anker | **T:** multiple adversarial generators có thể làm negatives gần ranker distribution và tăng robustness; paper cũng coi label noise là biến trung tâm. | Multi-generator và contrastive training thay nhiều biến; không đưa vào D1 đầu tiên. |
| Cai et al. 2022, CET | **T/counterevidence:** stronger retrievers có thể tăng false negatives khi labels thiếu do pooling bias. | CET là thay đổi learning method; ở đây chỉ dùng để biện minh cho quarantine/manual gate, không thêm CET. |

Synthesis: literature ủng hộ **serving-aligned, model-hard negatives** nhưng
không chứng minh một rank window hay probability margin phổ quát. On-task code
và train-only audit phải quyết định policy cuối.

## 5. Current-code gap analysis và change surface khi triển khai

Tài liệu này không sửa code. Khi triển khai, change surface tối thiểu nên là:

| Vùng | Thay đổi cần có | Invariant giữ nguyên |
|---|---|---|
| Candidate generation | Một D1 entrypoint lọc dev IDs **trước** retrieval; reuse exact production RRF and sparse top-5 chunk selection; xuất ranks/scores/hashes. | top-40, chunk_k=5, chunking 3500/250, RRF và dense/sparse models. |
| Reranker scorer | Thêm API trả raw logits + sigmoid cho supplied chunks; load exact clean adapter SHA; mọi lỗi raise. | Existing prediction score semantics không đổi. |
| Document aggregation | MaxP raw logits per doc; lưu five chunks và argmax chunk; tính exact serving blended score/order. | hard MaxP và blend 0.25. |
| Guard/selector | Module thuần, nhận immutable scored manifest và tạo selection manifest/pairs; replay không gọi model. | one positive + five unique-doc negatives, seed 2026. |
| Trainer input | D1 rows đã đúng 1:5; assert selected five không bị `_cap_pairs_per_question` thay đổi. Có thể bypass sort bằng explicit D1 contract, không đổi BCE. | BGE, LoRA r16, weighted BCE, LR/scheduler, maxlen 2048, step 2351. |
| Artifacts | Challenger-only directories/dataset slugs; hash every input/output. | production paths và config untouched cho đến ADOPT. |

Không tái sử dụng `score-zeroshot` làm incumbent scorer nếu nó còn load stock
base model. Không gọi `mine_training_pairs(score_source="reranker")` nếu còn
silent sparse fallback hoặc chunk-level selection.

## 6. False-negative taxonomy cho Vietnamese legal IR

### 6.1 Hard exclude hoặc quarantine

| Case | Action | Provenance bắt buộc |
|---|---|---|
| Bất kỳ known positive document ID | hard exclude | full label list của query, không chỉ primary gold |
| Duplicate passage từ cùng document | hard exclude | document ID + chunk mapping |
| Exact duplicate của gold | quarantine | SHA-256 của normalized full text/content, normalization version |
| True near-duplicate / likely missing label | quarantine | content-similarity evidence + manual/authoritative confirmation; threshold versioned |
| Gold alias xác định chắc chắn | quarantine | explicit alias table/source; URL/year guess không đủ |

Near-duplicate threshold là **H** và chỉ được khóa bằng calibration audit. Grid
nhỏ cho shingle-Jaccard là `{0.90, 0.95, 0.98}` trên normalized content; chọn
ngưỡng thấp nhất vẫn đạt manual precision ≥0.98 cho nhãn duplicate. Nếu không
ngưỡng nào đạt, chỉ hard-exclude exact duplicates và đưa near-duplicates vào
quarantine/manual review, không suy diễn tự động.

### 6.2 Legal contrast negatives: không tự động loại

- wrong vintage;
- wrong authority hoặc instrument type;
- parent thay vì child;
- child thay vì parent;
- sibling document;
- topical nhưng legally non-responsive;
- cùng chủ đề, cùng loại văn bản;
- cùng số hiệu nhưng khác năm/version;
- quan hệ văn bản mẹ–con, hướng dẫn hoặc được hướng dẫn.

Đây có thể là những negative giá trị nhất. Mỗi row có `relation_flags`,
`vintage_flags`, `ambiguity=true/false` và reason codes. Nếu metadata chỉ được
suy từ URL hoặc thiếu authority/effective-date, đánh dấu ambiguous; không loại
và không khẳng định legal truth chỉ từ năm/URL.

### 6.3 Normalized instrument family

Family key chỉ là redundancy control, không phải relevance label:

```text
observed doc_type + normalized number stem + observed issuer code
```

Mỗi thành phần phải mang provenance. Nếu thiếu, dùng `unknown:<document_id>` để
không gộp nhầm nhiều văn bản. Cùng family vẫn được chọn tối đa hai documents
trong policy chính (**H**, được audit ở diagnostic), vì legal contrasts trong
cùng family có thể hữu ích.

## 7. Diagnostic sweep design

### 7.1 Population và deterministic slices

Trước hết set-subtract toàn bộ 500 dev IDs khỏi 7,000 train IDs. Với mỗi non-dev
`query_id`, tính:

```text
bucket = int(SHA256("D1|2026|" + query_id)[0:8], 16) mod 20
```

- bucket 0: calibration/diagnostic slice (~5%);
- bucket 1: shadow evaluation slice (~5%), không mine/train trong mini stage;
- buckets 2–5: mini-train slice (~20%);
- full stage: sau khi policy khóa, baseline và challenger đều dùng cùng toàn bộ
  eligible non-dev population; slice IDs/hashes vẫn được lưu.

Không thay buckets để cân metric sau khi nhìn kết quả. Ghi actual counts và SHA
của ID lists vào run manifest.

### 7.2 Small grid

| Arm | Candidate/selection policy | Vai trò |
|---|---|---|
| D0 | incumbent production sparse-mined pairs, score lại bằng clean incumbent | paired hardness/overlap reference; không phải challenger |
| D1-C | reranker ranks 6–30, uniform sample five safe docs | conservative DRiLL-style comparator |
| D1-P10 | all non-gold top-40; deterministic hardest + four sampled without replacement from top-10 safe by `softmax(z)`; family cap 2 | **prespecified principal policy** |
| D1-P20 | như D1-P10 nhưng sample pool top-20 | fallback diagnostic arm chỉ để kiểm tra P10 có collapse/diversity issue |

Không tạo full Cartesian grid. Tối đa hai challenger arms qua gate được vào
mini-train; D1-P10 là default. D1-C chỉ thay thế nó nếu P10 fail noise/coverage,
không chọn dựa vào một chênh lệch nhỏ trên shadow Recall. D1-P20 chỉ được chọn
nếu P10 có effective sample size <2.5 hoặc source/family diversity thấp hơn D0
trên cả median query và corpus-level coverage; đây là **H gate** khóa trước khi
nhìn dev.

### 7.3 Diagnostic metrics và gates

Báo năm rank strata theo §3.1, cộng:

- selected logit/serving-score distribution so với D0;
- effective sample size của `softmax(z)` và selection probability;
- number of unique docs/families/sources;
- exact query-doc và passage overlap với old pairs;
- complete 1:5 group coverage và fallback reason distribution;
- confirmed/likely false negatives, ambiguous rows và relation taxonomy.

Gate trước mini-train:

1. zero dev IDs retrieved/scored/mined;
2. 100% selected docs thuộc frozen hybrid top-40 và selected negative passage
   đúng MaxP argmax trong five frozen chunks;
3. 100% baseline-eligible queries emit đúng 1 positive + 5 unique-doc negatives;
4. zero known-positive, same-document passage, exact-duplicate hoặc confirmed
   alias violations;
5. manual confirmed+likely false-negative point estimate ≤5% và Wilson 95%
   upper bound ≤10%; selected `ambiguous=true` ≤15%;
6. P50 và P75 selected-negative raw logits đều cao hơn D0, và ít nhất 60% query
   có mean selected logit cao hơn D0; các mốc này là **H diagnostic gates**, không
   phải expected metric gain;
7. manifest replay byte-for-byte selection không gọi model.

Nếu gate 5 fail cho mọi arm, verdict là `KILL` policy hiện tại; không chữa bằng
margin/skip window tùy ý sau khi nhìn dev.

### 7.4 Được sweep, được khóa, và bị cấm sweep

**Chỉ sweep ở diagnostic train-only:** P10/P20; conservative rank 6–30; near-
duplicate threshold; family cap `{1, 2, unlimited}` như sensitivity report;
fixed-margin 0.02 và PercPos 0.95 chỉ là counterfactual overlays, không tạo full
models.

**Khóa từ mechanism/contract:** candidate top-40; five production-selected
chunks; MaxP; one deterministic hardest; four samples; seed 2026; raw-logit
softmax temperature 1.0 (không tune); one positive/five negatives; backfill
order; hard guard; D1-P10 là principal policy.

**Cấm sweep vì selection-bias/confounding:** model/base revision, loss/weights,
positive policy, LoRA, LR/scheduler, epochs/steps, max length, candidate_k,
chunk_k, chunk selector, MaxP, blend, LTR params/features/folds, public
leaderboard, dev_500, sample weights, curriculum, second mining iteration.

## 8. Recommended mining algorithm

### 8.1 Inputs

- frozen non-dev query ID list and all known gold IDs;
- frozen hybrid top-40 candidate cache built from the same lexical/dense index;
- exact five sparse-selected production chunks/document;
- clean incumbent adapter, tokenizer, base-model revision and SHA manifest;
- old production-pair manifest for overlap only;
- duplicate/alias/family metadata with provenance;
- policy version and seed 2026.

### 8.2 Selection

1. Fail before model load if any query ID intersects dev IDs.
2. Verify candidate/index/data hashes and exact 40-document order.
3. Score exactly five cached chunks/document with the frozen incumbent; persist
   raw logits and sigmoid scores.
4. Set document logit to MaxP raw logit; record argmax chunk. Recompute exact
   serving score/order using frozen retrieval blend 0.25.
5. Preserve current positive policy: choose the same sparse-best positive
   document/chunk from known golds as production mining. Never turn another
   known gold into a negative.
6. Apply hard exclude/quarantine rules in §6. Keep legal-contrast candidates,
   with ambiguity/provenance flags.
7. Sort safe candidates by exact serving pre-LTR rank, breaking ties by raw
   logit then document ID. Select the first as deterministic hardest.
8. From the next safe documents within top-10 safe, sample without replacement
   until four more are selected, with probability proportional to
   `exp(z_i - max(z))`, RNG seed derived from `(2026, query_id, policy_version)`.
   Enforce family cap 2 by masking and renormalizing.
9. Backfill deterministically: remaining top-10 safe by hardness; then ranks
   11–40 safe; then relax only family cap and scan all safe candidates. Log each
   transition. If fewer than five remain, fail the policy artifact.
10. Emit one frozen positive passage and exactly five selected negative
    passages. Every negative passage is the incumbent MaxP argmax chunk.
11. Replay selection from manifest and compare document/chunk IDs byte-for-byte
    before materializing trainer JSONL.

## 9. Pseudocode

```python
dev_ids = load_dev_ids()
train = [q for q in load_train() if q.id not in dev_ids]
assert not ({q.id for q in train} & dev_ids)

verify_hashes(data, indices, candidates, incumbent)
manifest = []

for q in train:
    docs = frozen_hybrid_top40(q)              # exact serving first stage
    assert unique_ids(docs) and len(docs) == 40

    scored = []
    for doc in docs:
        chunks = frozen_sparse_top5_chunks(q, doc)
        logits = incumbent.raw_logits(q.text, chunks)  # any failure raises
        j = stable_argmax(logits)
        scored.append(doc_row(doc, chunks, logits, argmax=j))

    add_serving_scores_and_preltr_ranks(scored, retrieval_blend=0.25)
    positive = frozen_production_positive_policy(q, scored)
    z_gold_best = max(row.maxp_logit for row in scored if row.id in q.gold_ids)

    candidates = [row for row in scored if row.id not in q.gold_ids]
    classified = apply_provenance_guard(candidates, q.gold_ids)
    safe = stable_sort([row for row in classified if row.status == "safe"])

    selected = [safe[0]]
    selected += weighted_sample_without_replacement(
        safe_top10_excluding_selected(safe),
        n=4,
        weights=softmax_centered_raw_logits,
        rng=derive_rng(2026, q.id, POLICY_VERSION),
        family_cap=2,
    )
    selected = deterministic_backfill(selected, safe, n=5)
    assert len(selected) == 5
    assert all(row.document_id not in q.gold_ids for row in selected)
    assert all(row.training_chunk_id == row.maxp_argmax_chunk_id for row in selected)

    manifest.extend(rows_for_all_candidates(q, positive, z_gold_best,
                                            classified, selected))

write_immutable_manifest(manifest)
replayed = replay_selection_without_model(manifest)
assert byte_identical(replayed, materialize_pairs(manifest))
assert every_group_is_exactly_one_positive_five_unique_negatives(replayed)
```

## 10. Mining manifest schema

JSONL nên có một document-candidate row; query/run fields được lặp để artifact
self-contained. Five chunks là một array có stable order. Schema tối thiểu:

| Nhóm | Fields |
|---|---|
| Run identity | `schema_version`, `policy_version`, `created_at`, `code_commit`, `working_tree_diff_sha256`, `config_sha256`, `seed` |
| Query | `query_id`, `query_text_sha256`, `split_bucket`, `all_gold_document_ids`, `dev_overlap=false`, `eligible_in_baseline` |
| Positive | `selected_positive_document_id`, `selected_positive_chunk_id`, `selected_positive_policy="production_sparse_best"`, `selected_positive_raw_logit`, `best_gold_document_id`, `best_gold_raw_logit` |
| Candidate identity | `candidate_document_id`, `candidate_pre_ltr_rank`, `sparse_rank`, `dense_rank`, `rrf_rank`, `rrf_score`, `serving_score` |
| Chunks/MaxP | `chunks=[{chunk_id, chunk_text_sha256, sparse_chunk_rank, sparse_score, raw_logit, sigmoid_score}]`, `maxp_argmax_chunk_id`, `maxp_raw_logit`, `maxp_sigmoid_score`, `delta_logit` |
| Prior exposure | `old_pair_seen`, `old_pair_passage_seen`, `old_pair_manifest_sha256` |
| Legal provenance | `normalized_instrument_family`, `family_provenance`, `relation_flags`, `vintage_flags`, `metadata_provenance` |
| Guard | `guard_status=safe|excluded|quarantine`, `guard_reasons`, `exact_duplicate_sha`, `near_duplicate_score`, `alias_provenance`, `ambiguous`, `ambiguity_reasons` |
| Selection | `selected`, `selection_index`, `selection_bucket=hardest|sample_top10|backfill_top10|backfill_top40|family_relax`, `sampling_pool_size`, `sampling_probability`, `rng_seed`, `rng_draw`, `family_cap_applied` |
| Model/data | `base_model_revision`, `tokenizer_sha256`, `clean_incumbent_adapter_sha256`, `candidate_cache_sha256`, `lexical_index_sha256`, `dense_index_sha256`, `data_tree_sha256`, `corpus_tree_sha256`, Kaggle dataset slugs/versions |

Một run-level sidecar phải ghi counts, field definitions, normalization/duplicate
versions, dependency/model versions, GPU/runtime và SHA-256 của manifest/pairs.
Replay chỉ đọc manifest + policy version + seed; không được gọi retriever/model.

## 11. Unit và invariant test plan

Trước mọi mini/full job, thêm regression tests sau:

1. **Serving parity:** fixture candidate document order, five chunk IDs, MaxP,
   blend và pre-LTR order giống `HybridRanker` production.
2. **Dev-before-score:** scorer spy nhận zero calls cho dev IDs; candidate and
   pair manifests có zero overlap.
3. **Raw-score parity:** `sigmoid(raw_logits)` khớp existing scorer trong
   tolerance float; raw logits không được reconstruct từ clipped probability.
4. **MaxP provenance:** selected negative passage ID luôn bằng stable argmax
   chunk; tie-break deterministic.
5. **Fail loud:** missing/wrong adapter, tokenizer, candidate/index hash hoặc
   batch scoring exception không tạo pairs/partial success và không fallback.
6. **Gold/duplicate guard:** tất cả known gold IDs, same-document chunks, exact
   duplicates và confirmed aliases không thể selected.
7. **Legal contrasts retained:** wrong vintage/type, parent/child/sibling không
   tự động excluded; missing metadata sets ambiguity flags.
8. **Exact 1:5:** every baseline-eligible query có một positive + năm unique-doc
   negatives; no cross-query leakage.
9. **Sampling determinism:** same manifest/seed cho same IDs/probabilities;
   đổi row input order không đổi result.
10. **Replay:** manifest-only replay tạo pairs byte-identical.
11. **Trainer preservation:** document/chunk IDs trước và sau loader/cap giống
    selected five; test bắt được sort theo `retrieval_score` làm đổi set/order.
12. **Frozen controls:** test config/CLI snapshot khóa BGE, BCE, LoRA, 2351,
    maxlen 2048, candidate40, chunk5, MaxP, blend .25 và LTR v3/folds5.
13. **Population parity:** baseline/challenger có cùng eligible query IDs và
    cùng one-positive/five-negative count; khác biệt duy nhất là negative
    document/chunk selection.
14. **Manifest schema/hash:** missing required field hoặc hash mismatch fail
    before train.

Cheapest execution order: pure selector unit tests → 8-query fixture →
calibration diagnostic (không train) → mini-train → full job.

## 12. Mini-train protocol

Tối đa hai policies qua diagnostic gates, cộng D0 baseline control. Mỗi arm:

- dùng đúng buckets 2–5 và cùng eligible query IDs;
- fresh BGE-v2-m3 + identical LoRA initialization, seed 2026;
- đúng one positive/five negatives, BCE/positive weight, maxlen 2048,
  effective batch và scheduler;
- **400 optimizer steps**, no resume, không checkpoint-select theo shadow;
- evaluator duy nhất là bucket-1 shadow, candidate cache/index frozen;
- không LTR, không dev_500, không public leaderboard.

Mini stage chỉ loại arm có regression/noise rõ, không tuyên bố ADOPT. Eliminate
nếu bất kỳ diagnostic provenance gate fail, hoặc shadow pre-LTR Recall@5 giảm
≥0.005 so với D0, hoặc `lost - rescued >= 3`. Nếu D1-P10 và comparator đều không
regress, khóa D1-P10 theo prespecification; không chọn arm có shadow score cao
hơn vài query. Nếu P10 fail noise/coverage còn D1-C pass, khóa D1-C và ghi rõ
principal mechanism bị bác bỏ một phần.

Sau khi policy khóa, full paired baseline/challenger đều train trên cùng full
eligible non-dev population. Việc dùng lại shadow trong **cả hai** full arms
không tạo variable khác; shadow chỉ còn là training data và không được báo như
held-out full result.

## 13. Full paired experiment contract

### Identity và hypothesis

- **Failure bucket:** reranker ordering trong hybrid top-40, chính là 22/34 OOF
  misses ở rank 6–20 và phụ 3/34 ở rank 21–40; 9 outside-top40 vẫn tính zero.
- **Falsifiable hypothesis:** chỉ thay negative generator/selection policy sang
  frozen-incumbent blockers làm honest full-dev paired pre-LTR Recall@5 tăng
  ít nhất 0.005, không mất quá hai previously-correct queries.
- **Paired baseline:** clean production run trên cùng code/data/index/candidate
  versions và evaluator; historical public 0.9343 không hợp lệ làm paired
  baseline.
- **Independent variable duy nhất:** hard-negative document/passage selection
  policy encoded bởi locked manifest.

### Frozen controls

`BAAI/bge-reranker-v2-m3`; LoRA r16/alpha32/dropout.05 và target modules;
weighted pointwise BCE; current positive policy; 1:5 ratio; exactly 2351 steps;
fresh base/no resume; max length 2048; batch/effective batch, LR, warmup,
scheduler; hybrid RRF top-40; sparse five chunks/document; MaxP; retrieval blend
0.25; evaluator; LTR features/parameters/five folds; seed 2026.

### Data, artifacts và checkpoint policy

- Pin code commit + working-tree diff hash, full config, data/corpus/index/cache,
  tokenizer/base/adapter and manifest hashes plus Kaggle dataset versions.
- `dev_500` excluded before candidate generation, scoring, mining and training.
- Baseline and challenger start fresh from identical base/LoRA initialization;
  final global step must equal 2351. Keep checkpoint/final trainer state and
  environment manifest; no epoch 2/3.
- Challenger-only local root:
  `artifacts/challengers/d1-selfmine-20260917-<policy>-<manifest12>/`.
- Reserved isolated slugs (names only; not created/pushed in this task):
  `legalir-chal-d1-candidates-20260917`,
  `legalir-chal-d1-pairs-20260917`,
  `legalir-chal-d1-reranker-20260917`,
  `legalir-chal-d1-rankings-20260917`.

### Evaluation

- **Primary:** paired pre-LTR Recall@5 on all 500 dev queries.
- **Secondary:** pre-LTR Precision@5; fresh five-fold OOF LTR Recall@5 and
  Precision@5; rescued/lost/unchanged; rank transitions; gold-minus-top-blocker
  raw-logit and serving-score margins.
- Full-dev includes outside-candidate queries as zero; subset score chỉ là
  diagnostic và luôn đi kèm honest full score.
- Paired bootstrap 10,000 resamples over queries, seed 2026; report percentile
  95% CI for metric delta and rescued-minus-lost.
- Report riêng rank6–20, rank21–40, previously-correct lost, fallback queries,
  ambiguous-selected queries, old-pair seen/unseen và legal-relation taxonomy.
- Refit fresh OOF LTR separately on each arm with identical fold map. Không reuse
  old booster/dump và không dùng post-LTR để che pre-LTR regression.

### Registered performance/provenance gates

- pre-LTR ΔRecall@5 ≥ +0.005;
- post-LTR honest OOF ΔRecall@5 ≥ +0.003;
- Precision@5 không giảm quá 0.002 ở cả pre-LTR và OOF;
- `rescued > lost`, total previously-correct lost ≤2;
- report bootstrap CI; CI crossing zero makes result `PARK`, không tự động
  `ADOPT` dù point gate vừa đủ;
- mọi diagnostic/provenance/false-negative gate ở §7.3 tiếp tục phải pass.

Immediate `KILL` nếu sai provenance/hash, dev overlap, selected row ngoài frozen
top-40/five chunks, silent sparse fallback, trainer đổi selected five, hard-guard
violation, false-negative audit vượt gate, global step >2351 hoặc bất kỳ frozen
control nào drift.

## 14. Compute và runtime estimate

Đây là planning estimate, không phải runtime đã đo cho D1:

| Stage | Work | Estimate |
|---|---|---|
| Diagnostic score | khoảng 6,500 non-dev queries × 40 docs × 5 chunks = tối đa 1.3M pairs | 3–5 GPU-hours; code cũ ước khoảng 4h/1.4M nhưng chưa có clean throughput manifest |
| Guard/statistics/manual | hash/metadata CPU + 200-row review | 0.5–2 CPU-hours + human review |
| Mini-train | D0 + tối đa 2 policies, 400 steps/arm | khoảng 1–2 GPU-hours tổng, phụ thuộc startup/tokenization |
| Full challenger | 2351 steps | khoảng 2.1 GPU-hours theo full-v3 lịch sử, ±50% |
| Full pre-LTR eval | 500 × 40 × 5 scores | khoảng 0.5–1.5 GPU-hours |
| Fresh OOF LTR/bootstrap | 5 folds + 10k bootstrap | dưới 1 CPU-hour kỳ vọng |

Direction 1 không thêm resident parameters; pipeline giữ khoảng 1.14B, dưới hard
limit 4B. Tổng incremental planning cap là 8–12 GPU-hours sau khi clean baseline
và candidate/index artifacts hợp lệ đã tồn tại; nếu phải rebuild/retrain paired
baseline, budget riêng tăng tương ứng. Stop nếu estimate vượt cap trước full run
mà chưa có diagnostic/mini gate pass.

## 15. Failure modes và rollback

| Failure | Detection | Action/rollback |
|---|---|---|
| Feedback loop học bias incumbent | high blocker hardness nhưng mini/full lost > rescued | KILL; giữ manifest/failure taxonomy, production untouched |
| False negatives/label incompleteness | manual gate, duplicate/alias violations, ambiguity strata | KILL policy hoặc PARK chờ labels; không tăng margin tùy ý |
| Candidate-serving mismatch | parity/hash test | fail before scoring; rebuild isolated cache |
| Wrong/contaminated adapter | adapter/trainer-state SHA or step mismatch | fail before scoring; không dùng latest-wins path |
| Dev leakage | ID set/scorer-spy/manifest assertion | immediate KILL artifact and rebuild |
| Sigmoid saturation | raw logits absent or reconstructed inaccurately | fail scorer contract; không dùng probability margin |
| Trainer silently reselects negatives | pre/post loader ID mismatch | fail train before optimizer step 1 |
| Insufficient safe docs | deterministic backfill exhausted | policy diagnostic fail; không random full corpus/không drop query |
| Family parser overclaims legal truth | missing provenance or audit failure | set unknown/ambiguous; never exclude solely by family/year |
| LTR absorbs/reverses gain | pre-LTR pass, OOF fail | PARK/KILL integration; do not hide result or retune LTR |
| Artifact overwrite | output path/slug collision | abort; incumbent pointers remain unchanged |

Rollback chỉ xóa/retire challenger pointers sau khi lưu immutable manifest,
logs và negative-result verdict. Production config, model, pair dataset, LTR và
submission không bị ghi đè trong bất kỳ stage nào.

## 16. ADOPT / PARK / KILL rules

- **ADOPT:** tất cả provenance, diagnostic, false-negative và performance gates
  pass; bootstrap CI không cắt 0; no frozen-control drift. Sau đó mới đề xuất
  port policy vào production trong task riêng.
- **PARK:** mechanism có directional signal (pre-LTR positive/rescued > lost)
  nhưng CI cắt 0, manual sample chưa đủ, post-LTR chưa đạt, hoặc compute/artifact
  provenance chưa đủ. Không đổi production.
- **KILL:** primary/pre-LTR gate fail hoặc regression; lost/precision budget
  vượt; false-negative/ambiguity gate fail; mechanism contradicted; hay bất kỳ
  immediate-KILL invariant ở §13 xảy ra.

Nếu D1 bị KILL, Direction 2 không được “cứu” bằng cách vừa đổi loss vừa đổi lại
pairs. LCE chỉ được chạy sau khi một exact pair manifest của D1 đã khóa, và phải
được gọi là objective experiment riêng.

## 17. Direct bibliography

Tất cả nguồn web được truy cập ngày 2026-09-17.

1. Gao, Dai & Callan (2021), [Rethink Training of BERT Rerankers in Multi-stage Retrieval Pipeline](https://www.cs.cmu.edu/~callan/Papers/ecir21-Luyu-Gao-b.pdf).
2. Lu et al. (2024), [HYRR: Hybrid Infused Reranking for Passage Retrieval](https://aclanthology.org/2024.lrec-main.748/).
3. Moreira et al. (2024/2025), [NV-Retriever: Improving Text Embedding Models with Effective Hard-Negative Mining](https://arxiv.org/abs/2407.15831).
4. Hieu & Do (2025), [DRiLL: A Simple Two-Stage Retrieval Framework for Vietnamese Legal Document Retrieval](https://aclanthology.org/2025.vlsp-1.20/).
5. Tran, Truong & Nguyen (2025), [ViDRILL: A Multi-Stage Retrieval Framework for Vietnamese Legal Document Search](https://aclanthology.org/2025.vlsp-1.17/).
6. Zhou et al. (2023), [Towards Robust Ranker for Text Retrieval](https://aclanthology.org/2023.findings-acl.332/).
7. Cai et al. (2022), [Hard Negatives or False Negatives: Correcting Pooling Bias in Training Neural Ranking Models](https://arxiv.org/abs/2209.05072).

### Final readiness checklist

- [x] Direction 1 là data-distribution-only experiment.
- [x] Model, positive policy, BCE và 2351 steps được frozen.
- [x] `dev_500` không dùng chọn rank window/margin/policy.
- [x] Absolute sigmoid margin 0.02 bị loại khỏi selection policy.
- [x] Top-5 không bị loại chỉ vì rank; ranks 31–40 không bị coi easy mặc định.
- [x] Known positives/exact duplicates/confirmed aliases không thể train như negative.
- [x] Negative passage phải là chunk thật sự gây incumbent MaxP.
- [x] Trainer preservation và no-sparse-fallback có fail-loud tests.
- [x] Every pair/scorer/index/data artifact có provenance/hash bắt buộc.
- [x] Full challenger chỉ có một locked policy.
- [x] Evidence, transfer và unsupported heuristic được gắn nhãn riêng.

