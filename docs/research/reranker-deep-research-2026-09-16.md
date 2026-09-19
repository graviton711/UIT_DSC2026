# Deep research: ba hướng cải thiện scoring LegalIR — 2026-09-16

> Phạm vi: chỉ Task 1 LegalIR. Báo cáo này không sửa production code/config,
> không chạy Kaggle, không push dataset và không thay đổi remote state. Các con
> số từ dataset/metric khác nhau chỉ được dùng như bằng chứng cơ chế, không được
> so sánh trực tiếp với Recall@5 của dự án.

## 1. Executive summary

Kết luận chính là bottleneck hiện tại nghiêng về **training distribution +
ranking objective**, sau đó mới đến **legal structure trong LTR**; chưa có bằng
chứng rằng thiếu model capacity là nguyên nhân chính. Trên bản đồ OOF, 25/34
miss vẫn nằm trong top 40 và 22/34 nằm ngay rank 6–20. Gold miss có reranker
score trung bình 0.428, thấp hơn blocker top-5 0.623. Đây là dấu hiệu model đang
học sai ranh giới giữa các ứng viên gần nhau, không phải chủ yếu không tìm thấy
ứng viên.

Đúng ba hướng được chọn, theo expected value:

1. **Incumbent-aware self-mining**: mine hard negatives từ chính clean
   production reranker trên hybrid top-40, giữ nguyên BGE, BCE, MaxP và số step.
   Đây là thử nghiệm data-distribution thuần, nhắm trực tiếp blocker mà incumbent
   đang chấm quá cao. **ADOPT FOR EXPERIMENT.**
2. **Document-group LCE**: trên đúng tập pairs của hướng 1, chỉ đổi pointwise BCE
   thành localized group-softmax/LCE theo query và document; inference vẫn MaxP.
   Đây là thử nghiệm objective thuần, buộc gold thắng năm blocker trong cùng
   shortlist. **ADOPT FOR EXPERIMENT.**
3. **Typed legal-relation feature block cho LTR**: thêm một block feature có
   provenance về số hiệu, quan hệ trích dẫn/hướng dẫn/sửa đổi/thay thế, cấp văn
   bản và vintage; giữ nguyên LightGBM, fold và hyperparameter. Chỉ chạy full nếu
   extraction audit đạt chuẩn. **ADOPT FOR DIAGNOSTIC, rồi EXPERIMENT nếu pass.**

Không chọn model swap. Qwen3-Reranker-0.6B có benchmark multilingual tổng quát
tốt và vừa ngân sách, còn ViLegalBERT có bằng chứng domain pretraining tiếng
Việt; nhưng chưa nguồn nào chứng minh fine-tuned cross-encoder của hai model này
thắng BGE-v2-m3 trên Vietnamese statutory reranking. Ngược lại, project đã thấy
zero-shot swap thất bại, và các đội DRiLL mạnh đều ưu tiên hard mining, groupwise
loss hoặc multi-stage features. Model challenge được **PARK** đến khi hai thí
nghiệm data/objective đã trả lời xong.

Không đủ bằng chứng on-task để hứa một khoảng gain số học đáng tin cậy cho bất
kỳ hướng nào. Gate vì thế được đặt tương đối trên paired clean baseline cùng
data/artifact, không dựa vào historical 0.9343 và không dùng public leaderboard
để tune.

## 2. Verified current baseline

### 2.1 Snapshot đã kiểm chứng

- Nguồn sự thật đã đối chiếu: code và invariant tests; sau đó
  `configs/production.yaml`, `STATUS.md`, `docs/benchmark.md`, timeline,
  LLM experiment và retrain audit.
- Commit được audit: `main` / `aaf5834ee8572b4c9ab641a8115d2421ec6ad842`;
  working-tree fingerprint phải được lưu lại khi chạy vì tree hiện không sạch.
- Toàn `data/`: 17,071 files, SHA-256 tree
  `96d6dccb8cf1a046117dc3de5edeff2641a5264590ea4b5f7d67ef222f04cc4f`.
- Task 1 `data/legalir/`: SHA-256 tree
  `e76af1408efb38388716a55d67a56df49c1874143e9aa1b9ab401d0255703f5e`.
- Corpus `selected_contexts/`: 8,532 JSON, 488,693,666 bytes, SHA-256 tree
  `cb5f3ee5da970227a3e683c4549cee6c8466bc8d215b9a6c1ffffd8561dbd283`.
  Raw record chỉ có `id`, `link`, `passage`; một phần title/type/number/year hiện
  được suy ra từ URL. Đây là giới hạn provenance quan trọng cho hướng 3.
- Flow chạy thật: chunk 3500/overlap 250 → TF-IDF word+char + reference +
  metadata và dense `AITeamVN/Vietnamese_Embedding_v2` → RRF → top-40 docs →
  sparse chọn 5 chunks/doc → `BAAI/bge-reranker-v2-m3` LoRA, max length 2048 →
  MaxP + 0.25 retrieval blend → LightGBM LambdaRank → 3–5 unique IDs.
- Training reranker: one positive + five hard negatives, weighted pointwise BCE,
  seed 2026, `max_steps=2351` (xấp xỉ một epoch), `dev_500` excluded.
- LTR: sáu score channels, 11 pair features, sáu hierarchy cross-candidate
  features; five-fold OOF, full-dev honest score gồm cả query bị skip.
- Historical first-stage hybrid Recall@5/40 là khoảng 0.9037/0.9723. Đây là
  artifact lịch sử hữu ích cho localization, không phải paired baseline mới.
- Stack hiện khoảng 1.14B parameters; headroom tối đa khoảng 2.86B để tổng luôn
  dưới 4B.

### 2.2 Baseline hợp lệ cho thí nghiệm kế tiếp

Historical full-v3 + LTR-v3 có public Recall 0.9343, Precision 0.2010 và OOF
khoảng 0.9518, nhưng corpus/pairs gốc đã drift. Mốc public tái lập gần nhất là
0.9307; chính mốc này cũng chưa thay thế một clean-chain paired run mới. Vì vậy:

- **không** dùng 0.9343 làm paired incumbent;
- tạo baseline mới từ `index-lexical`, pin tất cả hash/manifest/version;
- dừng nếu trainer vượt step 2351 hoặc handoff lấy artifact cũ;
- latest remote reranker có checkpoint 6800/7056 và rankings downstream phải
  xem là contaminated cho đến khi clean chain tạo version mới;
- mọi challenger dùng cùng clean candidates, folds và evaluator của baseline.

### 2.3 Contradiction log

- `docs/experiments/llm-experiment.md` ghi pointwise probe chưa có kết quả,
  trong khi timeline/benchmark mới hơn ghi probe đã fail. Báo cáo dùng record
  mới hơn.
- Comment trong `tests/test_config_base.py` nói production bit-identical với
  champion 0.9343; audit chứng minh test chỉ khóa config, không khóa corpus,
  pairs hay artifact. Không coi comment đó là reproducibility evidence.
- Một số comment mining mô tả source order cũ. Code hiện mine/cap records rồi
  trainer `_cap_pairs_per_question` lại sort hard negatives theo retrieval
  score; báo cáo dùng hành vi code.
- `docs/system_architecture.md` còn mô tả DuckDB/FeatureReranker lịch sử; code
  `main` không còn các thành phần đó.

## 3. Experiment history and negative-result map

| Lever đã thử | Kết quả repository | Quyết định trong nghiên cứu này |
|---|---|---|
| MaxP chunk_k 3→5 | micro +0.5; public +0.65 điểm | Giữ làm control; xác nhận passage coverage có ích |
| full-v3 1 epoch | pre-LTR dev +1.1 so với micro | Giữ step 2351; capacity 570M chưa bị chứng minh là trần |
| 2/3 epochs | dev/public giảm dù train loss giảm; artifact mới nhất bị nhiễm 3 epoch | KILL; không kéo dài training |
| candidate 40→80 | candidate gain khoảng +0.5 nhưng không chữa scoring | KILL cho nhiệm vụ này |
| v4/v5: thêm positive/random/dense hard pairs | 0.8957/0.8967, dưới baseline micro | KILL kiểu “thêm nhiều pairs”; hướng 1 dùng scorer của incumbent và blocker policy khác |
| stage-aware hybrid mining micro | +0.16 điểm, dưới gate +0.5 | Không coi là success; chỉ dùng như weak directional evidence |
| weighted fusion | không gain, có distribution shift | Giữ RRF |
| dense chunk selection + LTR | pre-LTR tăng nhưng OOF tổng giảm | KILL standalone; cho thấy LTR có thể hấp thụ/đảo gain |
| hierarchy cross-features LTR-v3 | OOF +0.71 điểm | Giữ; hướng 3 chỉ thêm typed/global relations chưa có |
| LTR 60-trial tune trên cùng dev | best OOF 0.9387 → public 0.9307 | KILL retuning; selection bias khoảng 0.8 điểm |
| dense-consensus positives | micro −0.34 | KILL |
| Vietnamese_Reranker zero-shot | 0.8153 < BGE zero-shot 0.8453 | KILL zero-shot swap; không bác bỏ fine-tune mới nhưng tăng prior rủi ro |
| Qwen3-1.7B pointwise / LLM judge / MCQ fixer | rescue thấp hoặc recall giảm mạnh | KILL LLM scorer/judge/fixer hiện tại |
| generic query expansion, dynamic top-k, rank-only LTR | fail/đóng sổ | Không đề xuất lại |

Các hướng 1 và 2 không lặp v4/v5: hướng 1 thay **nguồn và policy chọn blocker**
theo lỗi của clean incumbent nhưng giữ loss; hướng 2 giữ nguyên pairs của hướng
1 nhưng thay **objective tương đối**. Hai phép thử tách rời để biết gain đến từ
distribution hay loss.

## 4. Failure decomposition

### 4.1 Bản đồ lỗi

Honest five-fold OOF có 34/500 query miss:

| Bucket | Số query | Có thể chữa bởi scoring? | Đòn bẩy chính |
|---|---:|---|---|
| Gold ngoài top 40 | 9 | Không, nếu giữ candidate pool | First-stage; vẫn tính 0 trong full-dev để tránh cherry-pick |
| Gold rank 6–20 | 22 | Có, mục tiêu chính | Blocker-aware data, relative loss, legal relations |
| Gold rank 21–40 | 3 | Có nhưng khó hơn | Như trên; theo dõi lost/rescued riêng |

### 4.2 Chẩn đoán nguyên nhân

1. **Training distribution — xác suất cao nhất.** Mining production chủ yếu từ
   sparse ranking, trong khi inference nhìn hybrid RRF, năm chunks/doc và score
   của chính cross-encoder. Gold/blocker ở top 20 có thể giống nhau hơn nhiều so
   với hard negatives ban đầu. LCE chứng minh reranker có thể tụt mạnh khi train
   negatives đến từ retriever yếu/khác target; HYRR cho thấy hybrid-infused
   negatives cải thiện robustness trên nhiều first stages
   ([Gao et al., 2021](https://arxiv.org/abs/2101.08751),
   [Lu et al., 2024](https://aclanthology.org/2024.lrec-main.748/)).
2. **Loss/objective — xác suất cao.** Pointwise BCE không biết một positive phải
   thắng năm blocker trong cùng query. LCE với cùng BERT và localized negatives
   tăng MRR@100 trên bốn retrievers MS MARCO; ví dụ HDCT 40.84→43.38, nhưng đây
   là English web documents, không phải Recall@5 luật Việt
   ([paper](https://www.cs.cmu.edu/~callan/Papers/ecir21-Luyu-Gao-b.pdf)).
3. **Chunk-to-document aggregation — xác suất vừa.** MaxP có gain on-task lớn,
   nhưng chỉ backprop/giữ một passage mạnh nhất và có thể bị một lexical passage
   sai chi phối. PARADE cho thấy learned passage-representation aggregation thắng
   BERT-MaxP trên Robust04, P@20 0.4277→0.4604 và nDCG@20 0.4931→0.5399
   ([official code/results](https://github.com/canjiali/PARADE)). Tuy nhiên paper
   cũng cho thấy lợi ích phụ thuộc loại relevance; chưa có Vietnamese legal
   evidence và project chưa định lượng bao nhiêu trong 22 miss là aggregation.
4. **Legal structure/vintage — xác suất vừa.** LTR-v3 hierarchy features đã gain
   +0.71 OOF, chứng minh features có signal. Nhưng current features chủ yếu là
   top-40 title/reference counts và year delta, chưa phải typed graph có nguồn.
5. **Score calibration/LTR design — xác suất thấp-vừa.** Retrieval blend và LTR
   có thể sửa scale, nhưng mean gold 0.428 so với blocker 0.623 là ordering error,
   không chỉ calibration. 60-trial tune thất bại nên không retune thêm.
6. **Model capacity — xác suất thấp hơn.** Một epoch full data đã tạo gain, còn
   zero-shot model/LLM swaps fail. Qwen3-0.6B general benchmark tốt hơn BGE nhưng
   chưa có Vietnamese legal reranking evaluation. Domain pretraining của
   ViLegalBERT tăng ALQAC/ZALO dense retrieval, nhưng model chỉ dùng 256-token
   context trong paper và không phải cross-encoder reranker
   ([Nguyen et al., 2026](https://aclanthology.org/2026.findings-acl.1801/)).

### 4.3 Vì sao gold ở rank 6–20 với confidence thấp?

Giải thích có xác suất cao nhất là ba hiệu ứng cộng dồn: (i) training negative
không phải blocker mà model hiện tại tự tin nhầm; (ii) BCE học quyết định tuyệt
đối từng pair thay vì margin trong một query group; (iii) MaxP chọn passage có
surface overlap cao, trong khi relevance thật phụ thuộc loại văn bản, quan hệ
hướng dẫn/sửa đổi hoặc Điều/Khoản nằm ở passage khác. Đây là giả thuyết cần bị
bác bỏ bằng cards 1–3, không phải kết luận nhân quả đã được chứng minh.

## 5. Literature and competition search methodology

Web research được thực hiện ngày 2026-09-16 theo ba vòng:

- **Landscape:** cross-encoder, localized/iterative hard mining, listwise/setwise
  loss, long-document aggregation, distillation, calibration/LTR, legal graph
  và temporal ranking.
- **Competition evidence:** official DRiLL/VLSP overview và system papers;
  official COLIEE pages, overview, proceedings và winning system paper; ưu tiên
  statutory/Vietnamese evidence hơn English case-law evidence.
- **Targeted follow-up:** ablation gốc, official code/model cards, parameter và
  context limits, counterevidence (Set-Encoder không luôn thắng pointwise;
  PARADE phụ thuộc relevance pattern), và paper/model cập nhật đến ngày đánh
  giá.

Tiêu chí nhận nguồn: proceedings/paper chính thức → official author repository
→ model card. Blog/SEO không được dùng làm evidence. Score hệ thống không được
coi là causal nếu không có ablation. Search dừng khi vòng cuối về Qwen3,
ViLegalLM, ListT5/Set-Encoder, PARADE và COLIEE graph không làm thay đổi thứ tự
ba hướng; nó chỉ củng cố việc PARK model swap và learned aggregation.

Evidence labels dùng dưới đây:

- **D**: direct — Vietnamese statutory retrieval/reranking gần task.
- **A**: adjacent — legal nhưng khác language/granularity/metric.
- **T**: transfer — general IR; chỉ hỗ trợ mechanism.
- **R**: repository — bằng chứng on-task của project, ưu tiên cao nhất.

## 6. Evidence matrix

Ma trận được tách ngang thành hai bảng để đọc được; cùng `ID` tạo thành một row
đầy đủ và bao phủ toàn bộ trường yêu cầu. Reported gains giữ nguyên metric gốc.

### 6.1 Task, architecture và training

| ID | Paper/team/year | Task & language | Corpus/document granularity | Retrieval/reranking architecture | Training objective | Negative mining | Document aggregation | Post-reranker/LTR |
|---|---|---|---|---|---|---|---|---|
| E1 | UIT DSC repo, 2026 | Task 1, Vietnamese statutes | 8,532 long documents, 3500-char chunks | TF-IDF+dense RRF → BGE-v2-m3 | weighted BCE | sparse hard, 1:5 | MaxP over 5 | LightGBM LambdaRank OOF |
| E2 | Gao et al., 2021 | MS MARCO English document ranking | 3M docs, top-100 | BERT reranker after multiple retrievers | LCE group softmax | localized to target retriever | FirstP | none |
| E3 | Lu et al., HYRR, 2024 | MS MARCO/BEIR English/general | passage, top-100 | hybrid-infused T5 encoder reranker | ranking loss via RAX | sparse+dense hybrid, rank windows | passage | none |
| E4 | Hieu & Do, DRiLL, 2025 | Vietnamese statutory article retrieval | 59,636 articles, some >1024 tokens | hybrid → BGE-v2-m3 | BCE | reranker top-30, skip top-5, sample 5/10 | article truncated; long docs discarded | threshold |
| E5 | ViDRILL, 2025 | Vietnamese statutory article retrieval | short 450-char retrieve; long 2000-char rerank | BM25 + three dense → BGE-v2-m3 | group softmax CE, group 10 | two-stage ranks 10–40 then reretrieve top-60 | representative positive chunk | threshold/fallback |
| E6 | Zhou et al., 2023 | MS MARCO/BEIR general | passage | multi-adversarial ranker | contrastive | multiple retriever generators + noise | passage | none |
| E7 | Li et al., PARADE, 2023 | English long-document ranking | multiple passages/document | BERT/ELECTRA passage encoder + aggregator | document ranking | first-stage candidates | learned attention/Transformer vs max/avg | none |
| E8 | Yoon et al., ListT5, 2024 | BEIR zero-shot general | candidate passages | FiD listwise reranker + tournament sort | listwise generation | benchmark candidates | joint candidate encoding | listwise rerank |
| E9 | Schlatt et al., Set-Encoder, 2025 | TREC DL/TIREx | passages | permutation-invariant inter-passage CE | listwise | benchmark candidates | inter-passage set attention | listwise rerank |
| E10 | EDM, DRiLL winner, 2025 | Vietnamese statutory articles | top500→100→10 | hybrid/HyDE/BGE/LLM | pairwise then rank_xendcg | retrieved candidates | article | two LightGBM stages + LLM |
| E11 | Louis et al., G-DSR, 2023 | French Belgian statutes | hierarchical articles | hierarchical encoder + GNN | NLL | in-batch/candidate | hierarchy-neighbor fusion | GNN retrieval score |
| E12 | THUIR, COLIEE 2023 winner | English Canadian case law | long cases | lexical + SAILER + LightGBM | contrastive; NDCG LTR | BM25 top-100 | structured case representation | LTR + temporal filter |
| E13 | ViLegalLM, 2026 | Vietnamese legal IR | ALQAC/ZALO articles, 256-token encoder context | ViLegalBERT dense retrieval | discriminative fine-tuning | dataset negatives | fixed encoder | none |
| E14 | Qwen3-Reranker, 2025 | multilingual general retrieval | top-100, up to 32K context | 0.6B causal-LM yes/no scorer | multi-stage proprietary training | diverse multilingual data | single input | none |

### 6.2 Effect, feasibility và transfer risk

| ID | Params | Metric & reported gain | Baseline của gain | Train/inference cost | Code/model | Similarity | Evidence | Rủi ro cho luật Việt Nam |
|---|---:|---|---|---|---|---|---|---|
| E1 | stack ~1.14B | OOF miss 34/500; LTR-v3 +0.71 điểm | paired repo variants | known production cost | code local | rất cao | R | artifacts drift/contamination |
| E2 | BERT-base | MRR@100: HDCT 40.84→43.38; gains significant trên 4 retrievers | cùng BERT + BCE | 4×2080Ti, 2 epochs in paper; no inference delta | [code](https://github.com/luyug/Reranker) | cao về mechanism | T | English/web; khác metric và scale |
| E3 | 125M/400M | MS MARCO 0.4222→0.4235 MRR; BEIR avg 0.491→0.504 nDCG for 400M hybrid model | same architecture, data generator khác | ~6.5h TPU-v3 reranker | [paper](https://aclanthology.org/2024.lrec-main.748/) | cao về hybrid mining | T | synthetic/general data |
| E4 | BGE ~568M | private ablation +Title+Filter→+FT: F2 .6555→.7055, R .7335→.7492 | cùng pipeline trước hard-negative FT | 2 epochs; validation included public set | [paper](https://aclanthology.org/2025.vlsp-1.20/) | rất cao | D, ablation trực tiếp nhưng bundled mining+FT | truncation; public-selection bias |
| E5 | BGE ~568M + retrievers | top-5 competition; không có isolated ablation | full system | 10 reranker epochs, không chuyển trực tiếp | [paper](https://aclanthology.org/2025.vlsp-1.17/) | rất cao | D nhưng system-level | quá nhiều epochs; threshold không hợp output 3–5 |
| E6 | paper-dependent | robust gains trên MS MARCO/BEIR | single-source negatives | multiple mining passes | [paper](https://aclanthology.org/2023.findings-acl.332/) | vừa-cao | T | false negatives/label noise |
| E7 | base encoder + small aggregator | Robust04 P@20 .4277→.4604; nDCG@20 .4931→.5399 | BERT-MaxP | reruns all passages + aggregation | [official repo](https://github.com/canjiali/PARADE) | vừa | T | relevance may be localized; data nhỏ |
| E8 | T5 scale | BEIR avg nDCG@10 +1.3 over RankT5 | RankT5 | tournament/cache; comparable pointwise per authors | [paper](https://aclanthology.org/2024.acl-long.125/) | vừa | T | generative stack rewrite, no legal/Vietnamese |
| E9 | CE scale | comparable SOTA listwise; strongest on novelty | listwise/pointwise baselines | more efficient than prior listwise | [code/paper](https://arxiv.org/abs/2404.06912) | vừa | T/counterevidence | no consistent generic win over pointwise |
| E10 | exceeds project budget once 32B–72B LLM resident | Stage1 R@100 .9408→.9655; stage2 R@10 .8662→.8803 | retrieval/reranker stage | LTR ~10 min CPU; full 19.4 sec/query on 4×L40 | [paper](https://aclanthology.org/2025.vlsp-1.19/) | cao | D; ablation partly direct | LLM violates budget; OOF unclear |
| E11 | 234M→262M | BSARD R@100 82.7→84.3, mAP 35.3→47.1 vs augmented DSR | same text model + 28M GNN | extra graph pass | [paper](https://aclanthology.org/2023.eacl-main.203/) | cao về statute graph | A | French hierarchy available; top-k much larger |
| E12 | model mix | winning Task 1; paper ablations include temporal filter gain | own ensemble stages | multiple models + LTR | [official result](https://coliee.org/archive/coliee-2023), [paper](https://arxiv.org/abs/2305.06812) | vừa | A | case law, English, date semantics differ |
| E13 | 135M | ALQAC nDCG@10 .6581→.6786 vs VNLawBERT; ZALO .6020→.6300 | domain encoder baselines | pretraining 144 GPU-h; released | [paper/model](https://aclanthology.org/2026.findings-acl.1801/) | cao về domain/language | D cho dense retrieval, không rerank | short context; objective khác |
| E14 | 0.6B | MMTEB-R 66.36 vs BGE 58.36; MLDR 67.28 vs 59.51 in authors' runs | BGE-v2-m3 on Qwen top-100 | slower causal scoring; 32K capable | [model card](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | vừa | T | no Vietnamese legal result; inference path khác |

## 7. What high-performing teams actually did

### 7.1 DRiLL 2025

Official overview xác nhận private winner EDM đạt F2 0.7261, P 0.6773, R
0.7394; ducanger và fasterunited dùng fine-tuned BGE-v2-m3 với hard negatives,
trong khi 8/10 đội top public giảm trên private. Điều này vừa ủng hộ multi-stage
scoring vừa cảnh báo public leaderboard selection
([official overview](https://aclanthology.org/2025.vlsp-1.16/)).

- **EDM:** hybrid + generated titles + inter-article references; pairwise
  LambdaMART top500→100; rank_xendcg LightGBM top100→10; sau đó LLM 32B/72B.
  Ablation LTR có ích, nhưng LLM vượt budget và paper không mô tả five-fold OOF.
- **Simple two-stage:** mine từ output reranker top-30, skip top-5 để giảm false
  negatives, rồi BCE. Giữ title+filter cố định, hard-negative fine-tuning tăng
  private F2 0.6555→0.7055 và recall 0.7335→0.7492. Đây là direct Vietnamese
  evidence gần hướng 1; ablation vẫn gộp mining với fine-tuning và validation có
  public set, nên không chuyển gain số sang project.
- **ViDRILL:** hai tầng hard mining và softmax CE group size 10 trên
  BGE-v2-m3. Đây là direct evidence gần hướng 2, nhưng full system thay nhiều
  biến và train 10 epochs, không thể mang con số sang project.

Thông điệp chung: top teams không thắng chỉ bằng zero-shot model swap. Họ làm
candidate-aligned hard mining, group/contrastive training, hoặc thêm LTR/legal
features.

### 7.2 COLIEE và statute retrieval khác

- Official COLIEE 2023 ghi THUIR thắng Task 1. Hệ thống dùng structure-aware
  representation, BM25-top100 hard negatives, contrastive learning, LightGBM và
  temporal filter. Đây là case-law English; chỉ hỗ trợ mechanism về structure
  và vintage, không phải direct evidence cho luật Việt.
- G-DSR trên Belgian statutes cho thấy chỉ thêm 28M GNN trên hierarchical article
  representations tăng rank-aware metrics mạnh; tác giả cũng cảnh báo transfer
  qua jurisdiction và việc dựng citation network từ raw text tốn công.
- COLIEE 2025 có graph-based CaseLink ở nhóm đầu Task 1 và một paper riêng về
  hierarchical/referential graph cho statutory articles
  ([official proceedings/results](https://coliee.org/documents/Proceedings/2025-Proceedings.pdf)).
  Cả hai là adjacent evidence, không đủ để ưu tiên GNN end-to-end hơn một feature
  block rẻ và auditable.

### 7.3 Bài học không được suy diễn quá mức

- DRiLL metric là macro F2 và output threshold, còn dự án khóa 3–5 IDs và tối ưu
  Recall@5; không copy threshold hay score tuyệt đối.
- COLIEE case-law “citation/support” khác statutory authority/hướng dẫn.
- Leaderboard rank của full ensemble không chứng minh từng component tạo gain.
- General MTEB/BEIR không chứng minh Vietnamese legal reranking.

## 8. Gap analysis against the current pipeline

| Lớp | Hiện có | Gap còn lại | Hệ quả quyết định |
|---|---|---|---|
| Reranker model | BGE-v2-m3 multilingual 568M, LoRA | chưa có paired fine-tuned backbone comparison | PARK swap; model card không đủ |
| Mining | sparse hard; code có hybrid/reranker hooks | chưa mine blocker từ **clean incumbent hybrid+MaxP** với false-negative guard | Hướng 1 |
| Objective | independent weighted BCE | không tối ưu thứ tự trong query group/document shortlist | Hướng 2 |
| Aggregation | sparse top-5 chunks + hard MaxP | không học contribution của nhiều passages; chưa có bucket audit | PARADE-like aggregator PARK sau diagnostic |
| LTR | LambdaRank OOF, rich scores + local hierarchy features | thiếu typed, corpus-global relation/authority/status provenance | Hướng 3 |
| Calibration | retrieval blend 0.25 + LTR | đã có cơ chế hấp thụ scale | không ưu tiên temperature/blend tune |
| Legal metadata | title/type/number/year phần lớn suy từ URL | không có authoritative effective-date/version graph | extraction audit bắt buộc trước hướng 3 |
| Evaluation | honest full-dev OOF và miss map | historical public artifacts drift; latest remote contaminated | clean paired baseline là prerequisite |

**LTR đang hấp thụ gì?** Nó đã hấp thụ rank/score redundancy và hierarchy
counts; bằng chứng là dense chunk-selection tăng pre-LTR nhưng giảm sau LTR.
**LTR có thể che gì?** Nếu dùng lại old OOF features, thay đổi reranker có thể bị
đánh giá sai vì score distribution mới chưa được fold-safe regenerate. Mỗi
challenger phải dump fresh pre-LTR scores và refit OOF đúng folds; báo cả
pre-LTR lẫn post-LTR, không chỉ score cuối.

**Aggregation nào đáng cân nhắc?** PARADE-style small Transformer/attention trên
năm chunk representations là ứng viên hợp lý hơn avg/noisy-OR, vì có ablation
against MaxP và parameter nhỏ. Tuy nhiên chưa đủ bằng chứng on-task để lọt top 3.
Chỉ mở lại nếu manual audit cho thấy ít nhất 20% rank6–20 misses có gold evidence
phân tán ở ≥2 chunks hoặc blocker thắng nhờ một spurious chunk.

## 9. Ranked direction 1 — incumbent-aware self-mining

**Core hypothesis có thể bác bỏ.** Với cùng BGE-v2-m3, BCE, positive policy và
2351 steps, thay sparse-mined negatives bằng non-gold documents mà clean
incumbent hybrid+MaxP chấm cao sẽ tăng paired pre-LTR Recall@5 ít nhất 0.005 mà
không làm mất quá hai previously-correct dev queries.

**Target.** 22 rank6–20 và phụ 3 rank21–40; không nhằm 9 outside-top40.

**Causal chain.** Clean incumbent tạo đúng distribution inference → chọn
score-confusable blockers theo document, không chỉ passage lexical → BCE nhìn
thấy false positives mà model thật đang tự tin → decision boundary tách gold
khỏi legal-near-miss tốt hơn → gold vượt top-5. LCE/HYRR hỗ trợ localization;
DRiLL simple system là direct Vietnamese precedent cho reranker-driven mining.

**Policy đã được cụ thể hóa.** Audit mới bác bỏ việc dùng ranks 6–30 hoặc
absolute sigmoid margin 0.02 làm default: 6–30 là pragmatic DRiLL prior, còn
0.02 không đồng nhất trên logit scale. Candidate universe là toàn bộ non-gold
hybrid top-40; frozen clean incumbent chấm đúng năm sparse-selected production
chunks/document, lưu raw logits, sigmoid, MaxP và argmax chunk. Sau
provenance-based false-negative guard, policy chính giữ deterministic hardest
safe document và sample bốn documents không hoàn lại từ top-10 safe theo
`softmax(raw_logit)`, unique IDs và family cap 2; backfill chỉ từ safe top-40.
Top-5 không bị loại chỉ vì rank và ranks 31–40 không bị coi easy mặc định.

`dev_500` phải được set-subtract trước retrieval/scoring. Mọi load/score lỗi
fail loud; manifest phải replay selection không gọi model; trainer không được
sort/cap làm đổi selected five. Diagnostic, mini-train và full contract chi tiết
nằm ở [Direction 1 specification](incumbent-aware-self-mining-2026-09-17.md).

**Vì sao negative results cũ không bác bỏ?** v4/v5 đổi số/source pairs dựa vào
retrievers; chúng không hỏi “model hiện tại đang bị blocker nào đánh lừa”.
Stage-aware hybrid micro chỉ thay retrieval distribution và đạt +0.16 dưới gate;
hướng này thêm scorer-confusability và document de-dup, nhưng vẫn phải vượt gate
full, không được coi signal cũ là success.

**Budget/cost.** Không thêm resident parameter; pipeline vẫn ~1.14B. Mining thêm
một full inference pass trên train population; planning cap incremental 8–12
GPU-hours sau khi clean baseline/candidate artifacts hợp lệ đã tồn tại, bất định
±50% vì chưa có clean throughput manifest. Inference production không đổi.

**Module/artifact impact, không triển khai ở đây.** Mining policy trong
module/entrypoint D1 riêng thay vì reuse hai miner đang drift; manifest lưu raw
score, exact MaxP chunk, guard và excluded IDs; challenger pairs/model/rankings
riêng. Không chạm production config trước gate.

**Risks/KILL.** False negatives do labels thiếu; feedback loop củng cố bias của
incumbent; score-source leakage; corpus drift. KILL trước training nếu có dev
overlap, sparse fallback, provenance/hash mismatch, hard-guard violation,
trainer đổi selected five, không tạo đúng 1:5 trên cùng eligible population,
manual confirmed+likely false-negative rate >5% (hoặc Wilson 95% upper >10%),
hay selected ambiguous >15%. Expected numeric gain: **không đủ bằng chứng để
định lượng đáng tin cậy** ngoài gate tối thiểu.

**Verdict:** **ADOPT FOR IMPLEMENTATION + DIAGNOSTIC; full experiment chỉ sau
diagnostic/mini gates**.

## 10. Ranked direction 2 — document-group Localized Contrastive Estimation

**Core hypothesis có thể bác bỏ.** Trên đúng groups/pairs và step budget của
hướng 1, chỉ đổi BCE thành per-query group softmax sẽ tăng paired pre-LTR
Recall@5 ít nhất 0.005 và tăng median gold-minus-top-blocker margin, không làm
mất quá hai previously-correct queries.

**Target.** 22 rank6–20 có gold score thấp hơn blockers; secondary target là
score ordering trong 3 rank21–40.

**Causal chain.** BCE tối ưu sáu decisions độc lập → không phạt đủ khi tất cả
scores đúng dấu nhưng blocker vẫn trên gold → group softmax chuẩn hóa positive
với năm negatives cùng query → gradient tập trung trực tiếp vào relative margin
→ ordering trong top-20 cải thiện. LCE cho paired same-model evidence; ViDRILL
dùng group softmax với BGE-v2-m3 trên Vietnamese statutory retrieval. ListT5 và
RankT5 hỗ trợ nguyên lý listwise, nhưng không được dùng để dự báo số gain on-task
([RankT5](https://arxiv.org/abs/2210.10634),
[ListT5](https://aclanthology.org/2024.acl-long.125/)).

**Thiết kế cụ thể.** Một group = một query, một gold document-passage hiện hành
và năm unique-doc blockers từ frozen direction-1 pair manifest. Loss duy nhất:
`-log exp(s_pos/tau) / sum(exp(s_j/tau))`; khóa `tau=1.0` ở experiment đầu để
không phát sinh tuning. Nếu query có nhiều gold, tạo một group/gold nhưng mask
các gold khác khỏi negative pool. Training vẫn passage-level; inference vẫn
five-chunk hard MaxP + blend 0.25. Nhờ vậy independent variable chỉ là loss,
không trộn learned aggregation.

**Vì sao không lặp 2/3 epochs hay v4/v5?** Cùng 2351 optimizer steps và cùng
pair manifest; không thêm dữ liệu, không train lâu hơn. Gain/fail quy được cho
objective tương đối.

**Budget/cost.** Không thêm parameter; ~1.14B total. Training có group batching,
ước 1.0–1.4× GPU memory và 1.0–1.3× wall time so với paired BCE; planning 2–4
GPU-hours cho full train, bất định ±50%. Production inference không đổi.

**Module/artifact impact.** Group-aware collator/loss trong reranker trainer;
pair manifest không đổi; checkpoint/rankings riêng. Log group coverage, margin,
gradient overflow và exact global step.

**Risks/KILL.** Một labeled positive có thể không phải positive chunk tốt nhất;
label incompleteness làm softmax đẩy near-positive xuống; effective batch giảm.
KILL nếu NaN/overflow, group coverage <95%, margin tăng nhưng Recall@5 giảm,
lost budget bị vượt, hoặc post-LTR OOF không qua gate. Expected numeric gain:
**không đủ bằng chứng để định lượng đáng tin cậy**; LCE gains khác metric/domain.

**Verdict:** **ADOPT FOR EXPERIMENT**, sau hướng 1 để reuse frozen pairs.

## 11. Ranked direction 3 — typed legal-relation features for OOF LTR

**Core hypothesis có thể bác bỏ.** Với cùng pre-LTR ranking dump, LightGBM
hyperparameters và five folds, thêm duy nhất typed legal-relation feature block
sẽ tăng honest full-dev OOF Recall@5 ít nhất 0.003, với rescued > lost và không
mất quá hai previously-correct queries.

**Target.** Bucket sai văn bản/vintage/authority trong rank6–20: luật gốc so với
nghị định/thông tư hướng dẫn; văn bản sửa đổi/thay thế; exact số hiệu,
Điều/Khoản/Điểm; cơ quan/ngày/thẩm quyền. Hướng này không chữa semantic misses
không có structural signal.

**Causal chain.** Cross-encoder ưu tiên lexical/semantic overlap → hai văn bản
cùng chủ đề có score gần nhau → parser tạo typed edges và provenance → feature
block cho LTR biết query intent và candidate relation/authority/vintage trong
toàn top-40 → LambdaRank có thể hạ blocker sai loại hoặc cũ mà không cần model
lớn. Direct support: DRiLL winner dùng inter-article references và heterogeneous
LTR features; citation expansion riêng chỉ tăng R@500 0.9732→0.9741 nhưng
multi-stage LTR có larger ablation. Adjacent support: G-DSR và COLIEE structure
systems. Không có nguồn nào chứng minh exact feature block này trên corpus hiện
tại, nên transfer uncertainty cao.

**Feature block định trước.** Tất cả features có `value + observed/missing flag`:

- exact normalized document number, year, issuer, document type;
- query mentions “hướng dẫn/thi hành/sửa đổi/bổ sung/thay thế/hết hiệu lực”;
- typed directed edges candidate↔candidate/query: cites, guides, amends,
  supplements, replaces, expires;
- within-top40 in/out degree by type, shortest typed path ≤2, parent/child family;
- authority compatibility (luật/nghị định/thông tư/quyết định), same-instrument
  but wrong-year indicator, only when both endpoints are observed;
- Điều/Khoản/Điểm and date/agency exact-match counts.

Không suy ra trạng thái hiệu lực từ năm đơn thuần. Nếu corpus không cung cấp
authoritative effective-date, feature là missing; không biến URL heuristic thành
legal truth.

**Vì sao LTR-v32/v3 hoặc 60-trial fail không bác bỏ?** v3 đã chứng minh local
hierarchy counts hữu ích; v32 same-instrument vintage heuristic và 60-trial
hyperparameter search không dựng typed content graph. Hướng này giữ nguyên
booster, chỉ thêm block có provenance, vì vậy không lặp tuning.

**Budget/cost.** Parser + feature table gần như 0 model parameter; total vẫn
~1.14B. Ước 0.5–2 CPU-hours để parse/cache corpus, <15 phút cho five-fold LTR,
và inference overhead dưới vài chục ms/query nếu graph cache sẵn; bất định chủ
yếu ở quality/coverage, không phải compute.

**Module/artifact impact.** Offline legal-relation extractor + versioned graph
manifest; feature builder trong LTR; OOF orders/model riêng. Không mutate corpus.

**Risks/KILL.** URL/title inference sai; relation phrase phủ định; thiếu effective
dates; feature leakage nếu xây aggregate từ labels; small-dev overfit. KILL trước
full nếu stratified audit 100 edges có precision <0.98 cho document number hoặc
<0.95 cho typed relation, coverage <20% top-40 groups, hay missingness tương quan
fold/source bất thường. Expected numeric gain: **không đủ bằng chứng**; DRiLL và
BSARD numbers không chuyển trực tiếp được.

**Verdict:** **ADOPT FOR DIAGNOSTIC; ADOPT FOR EXPERIMENT chỉ khi parser pass**.

## 12. Experiment cards

### 12.1 Card D1 — self-mined incumbent blockers

| Field | Contract |
|---|---|
| Falsifiable hypothesis | Chỉ thay pair generator sang incumbent blockers làm pre-LTR R@5 tăng ≥0.005, lost queries ≤2 |
| Paired baseline | clean production run từ `index-lexical`, cùng commit/working-tree fingerprint và manifests; không dùng 0.9343 |
| Independent variable | negative-example generator/policy |
| Frozen controls | BGE-v2-m3, LoRA r16 targets, positives, BCE/weights, 1:5, 2351 steps, maxlen 2048, candidates 40, chunks 5, MaxP, blend .25, LTR folds/params |
| Data pin | `data/` SHA `96d6…cc4f`; LegalIR `e76a…3f5e`; corpus `cb5f…d283`; record clean candidate/pair manifest SHA |
| Population | same baseline-eligible non-dev queries; all non-gold hybrid top40 × exact sparse-selected top5 chunks scored by frozen clean incumbent; ranks 1–5 and 31–40 remain eligible |
| Locked principal policy | provenance guard → deterministic hardest safe doc + four without-replacement samples from top-10 safe by `softmax(raw_logit)`, family cap 2; deterministic safe top40 backfill; rank6–30 is comparator only; no sigmoid margin 0.02 |
| dev_500 | set subtraction **before retrieval/scoring/mining**; assert zero scorer calls and zero manifest overlap |
| Seed | 2026 for sampling, trainer, folds and bootstrap |
| Model/parameters | unchanged BGE-v2-m3; pipeline ~1.14B |
| Checkpoint policy | fresh base + LoRA, stop exactly global_step 2351; no resume; retain best/final plus trainer state manifest |
| Cheapest checks | selector/unit fixture → deterministic train-only calibration bucket; report ranks 1–5/6–10/11–20/21–30/31–40, raw logit/sigmoid, ambiguity, old-pair overlap and manual false-negative audit; then 400-step mini-train on fixed non-dev subset with disjoint shadow slice |
| Diagnostic gate | exact serving provenance and 1:5 coverage; zero hard-guard violations; manual confirmed+likely FN ≤5% and Wilson upper ≤10%; ambiguous selected ≤15%; no fallback outside safe top40 |
| Full experiment | lock exactly one policy before full-dev; mine all eligible train queries, fresh 2351-step baseline/challenger, paired pre-LTR eval, regenerate fresh OOF LTR dumps |
| Metrics | primary honest full-dev paired pre-LTR R@5; secondary pre-LTR P@5, full-dev five-fold OOF R@5/P@5, rank transitions and gold-minus-top-blocker raw-logit margin |
| Paired analysis | rescued/lost/unchanged; rank6–20 and rank21–40; outside-candidate zeros; previously-correct lost; fallback/ambiguous; old-pair seen/unseen; legal failure taxonomy |
| Uncertainty | 10,000 paired bootstrap resamples of per-query recall, RNG 2026; report 95% percentile CI |
| Gate/lost budget | pre-LTR ΔR@5 ≥+0.005; post-LTR OOF ΔR@5 ≥+0.003; P@5 no worse >0.002; lost ≤2 and rescued>lost |
| Budget/stop | 8–12 incremental GPU-h planning cap after a valid clean baseline; stop on contaminated/mismatched manifest, scorer fallback, trainer reselection, >2351 steps, dev overlap or audit/gate failure |
| Challenger artifacts | `artifacts/challengers/d1-selfmine-20260917-<policy>-<manifest12>/`; isolated candidate/pairs/model/rankings slugs specified in the D1 report (names only; không push) |
| Rollback | production untouched; discard challenger pointers, keep manifest/log for negative-result registry |
| Verdict rule | ADOPT only if all gates/provenance pass and paired CI excludes zero; PARK if directional but CI/evidence inconclusive; KILL on regression, label-noise or invariant failure |

### 12.2 Card D2 — document-group LCE

| Field | Contract |
|---|---|
| Falsifiable hypothesis | Trên exact D1 pairs, group LCE làm R@5 tăng ≥0.005 và median positive–max-negative margin tăng, lost ≤2 |
| Paired baseline | D1 BCE model trained from same initialization order/pair manifest; if D1 fails, use same clean incumbent-mined manifest but do not call D1 adopted |
| Independent variable | loss: weighted pointwise BCE → per-query group softmax LCE, `tau=1.0` |
| Frozen controls | every pair, order, positive, model, LoRA, steps, LR/scheduler, chunks, inference, blend, candidates and LTR folds/params |
| Data pin | same three hashes + exact D1 pair-manifest SHA and tokenizer/model revisions |
| Population | one gold + five unique-doc blockers per train-only query; multi-gold handled as separate group and masked from negatives |
| dev_500 | inherited zero-overlap assertion; loader fails loud on any dev qid |
| Seed | 2026 |
| Model/parameters | unchanged; pipeline ~1.14B |
| Checkpoint policy | fresh identical init; exactly 2351 optimizer steps; no best-on-dev selection, no 2nd epoch |
| Cheapest smoke | 32 groups forward/backward; verify loss against hand calculation, permutation behavior, masks, no NaN; 100-query non-dev mini-train |
| Full experiment | paired BCE vs LCE from identical manifests; fresh pre-LTR rankings and fresh five-fold OOF LTR for each |
| Metrics | R@5/P@5 pre-LTR and OOF; mean/median gold–top-blocker margin; group loss only diagnostic |
| Paired analysis | rescued/lost and transitions rank6–20→≤5; separately report outside-top40 fixed zeros |
| Uncertainty | paired bootstrap 10,000, seed 2026; CI on ΔR@5, ΔP@5 and net rescued-lost |
| Gate/lost budget | same as D1; additionally margin must improve without calibration-only R@5 regression |
| Budget/stop | 2–4 GPU-h; stop on group coverage <95%, overflow, >2351 steps or smoke regression |
| Challenger artifacts | `artifacts/challengers/d2-lce-aaf5834-data96d6/`; slug `legalir-chal-d2-lce-20260916` (name only) |
| Rollback | retain D1/BCE incumbent; remove no shared artifacts |
| Verdict rule | ADOPT if both pre-LTR and OOF gates pass; PARK if margin rises but CI crosses zero/gate missed; KILL if lost budget or precision breached |

### 12.3 Card D3 — typed legal-relation LTR block

| Field | Contract |
|---|---|
| Falsifiable hypothesis | Chỉ thêm fixed typed-relation feature block vào same LTR dump làm honest OOF R@5 tăng ≥0.003, lost ≤2 |
| Paired baseline | best clean scoring dump available after D1/D2 decision, same five fold IDs and current LTR-v3 parameters |
| Independent variable | presence/absence of the complete pre-registered feature block |
| Frozen controls | ranking dump, labels, folds, LightGBM objective/rounds/params, top40, seed, current features |
| Data pin | same corpus/data hashes; extractor version + graph manifest SHA; no remote metadata silently added |
| Population | feature extraction can read corpus; LTR labels only in training folds; no label-derived graph/statistics |
| dev_500 | excluded from all reranker mining/training; for LTR it appears only as fold-held-out labels, never feature construction from labels |
| Seed | 2026 |
| Model/parameters | cached parser + LightGBM; negligible added params; pipeline ~1.14B |
| Checkpoint policy | one pre-registered feature schema; no iterative feature pruning on full dev; five OOF models + final train model only after gate |
| Cheapest smoke | parse 100 stratified docs/100 edges; manual precision + coverage audit; test negation, abbreviations, số hiệu, Điều/Khoản/Điểm |
| Full experiment | generate immutable graph; A/B current features vs current+block with identical folds; train once per fold |
| Metrics | primary honest full-dev OOF R@5; secondary P@5; pre-LTR is identical by design and must be reported; feature coverage/precision |
| Paired analysis | rescued/lost by relation type, authority mismatch, vintage and missingness; inspect every changed query because N is small |
| Uncertainty | paired bootstrap 10,000, seed 2026; fold-wise deltas also reported |
| Gate/lost budget | parser precision ≥.98 number / ≥.95 relation, coverage ≥20%; OOF ΔR@5 ≥+.003; P@5 no worse >.002; lost ≤2 |
| Budget/stop | 0 GPU; 0.5–2 CPU-h parse + <15 min LTR; stop on parser/coverage gate or any label leakage |
| Challenger artifacts | `artifacts/challengers/d3-legalgraph-aaf5834-data96d6/`; slug `legalir-chal-d3-legalgraph-20260916` (name only) |
| Rollback | current LTR-v3 remains default; graph cache is optional/versioned and deletable |
| Verdict rule | ADOPT only on extraction + OOF gates; PARK if coverage low but precision high; KILL on precision/leakage/regression |

## 13. Recommended execution sequence

1. **Diagnostic/smoke:** hoàn tất clean baseline provenance; freeze train/dev IDs,
   candidates, fold map và evaluator. Chạy D1 100-query mining audit; song song ở
   CPU chạy D3 100-edge extraction audit. Không nhìn public leaderboard.
2. **Low-cost ablation:** D1 mini-train trên non-dev slice; D2 32-group unit
   smoke rồi mini-train exact same pairs; D3 fixed-schema A/B trên một fold chỉ
   là pipeline smoke, không dùng để chọn features.
3. **Full experiment:** chạy D1 paired full. Nếu D1 đạt gate, freeze its pairs;
   chạy D2 BCE-vs-LCE. Nếu D1 fail vì label noise, D2 không dùng pairs đó và được
   PARK thay vì tự đổi mining.
4. **Integration with LTR:** với winner pre-LTR duy nhất, regenerate toàn bộ
   fold-safe score dump; refit current LTR-v3. Sau đó chạy D3 A/B trên cùng dump.
   Không compose hai challenger chưa qua gate.
5. **Final honest evaluation:** full-dev OOF gồm outside-candidate zeros; paired
   bootstrap; rescued/lost + failure taxonomy; validate 3–5 unique IDs/query.
   Chỉ sau khi khóa verdict nội bộ mới được tạo một submission; public score là
   xác nhận sau quyết định, không phải hyperparameter oracle.

Mốc dừng tổng: nếu D1 và D2 cùng không tăng ordering trong rank6–20, update
failure map trước khi chi GPU cho model swap. Nếu D3 parser không đạt precision,
không “vá” bằng heuristics năm/type; cần nguồn metadata có thẩm quyền mới.

## 14. Rejected or parked alternatives

| Alternative | Verdict | Lý do / điều kiện mở lại |
|---|---|---|
| Qwen3-Reranker-0.6B fine-tune | PARK | 0.6B, 32K, general MMTEB/MLDR mạnh và replacement total ~1.17B; nhưng no Vietnamese legal rerank evidence, causal-LM path mới, model card authors' runs dùng Qwen candidates. Mở lại sau D1/D2 hoặc khi có paired VN-legal result |
| ViLegalBERT cross-encoder | PARK | domain/language evidence trực tiếp nhưng paper chỉ dense IR 256 tokens; 135M có thể tiết kiệm chứ chưa chứng minh nâng ceiling. Mở lại bằng 100-query frozen-candidate probe |
| Domain-adaptive pretraining BGE | PARK | ViLegalLM/G-DSR ủng hộ domain adaptation, nhưng cần corpus/version/licensing và GPU lớn; khó cô lập hơn D1/D2 |
| PARADE/attention over five chunks | PARK | ablation against MaxP mạnh ở Robust04, nhưng chưa có on-task aggregation bucket; mở lại khi audit trigger ở §8 đạt |
| ListT5/Set-Encoder end-to-end | PARK | listwise mechanism tốt nhưng rewrite lớn, candidate interactions tốn inference; Set-Encoder cho thấy gains tập trung novelty, không generic |
| Teacher distillation / Rank-DistiLLM | PARK | general evidence rằng hard/deep sampling + listwise distillation có thể đạt teacher với cost thấp; project không có teacher legal đáng tin, LLM scorers hiện đã fail ([paper](https://arxiv.org/abs/2405.07920)) |
| Full GNN over corpus | PARK | legal graph evidence tốt nhưng raw corpus thiếu authoritative topology/status; feature block D3 là probe rẻ trước |
| Calibration/temperature/blend sweep | KILL hiện tại | ordering gap lớn; LTR đã hấp thụ score channels; dễ lặp selection bias |
| Candidate 80, weighted fusion, dense chunk-only, more pairs v4/v5, 2/3 epochs, generic expansion, dynamic top-k, rank-only LTR, more LTR trials, zero-shot swaps/LLM | KILL | negative-result map của repository; không có cơ chế mới trong các biến thể này |
| Models làm total ≥4B | KILL | vi phạm hard constraint |

## 15. Risks, validity threats and open evidence gaps

- **Baseline provenance:** chưa có clean-chain artifact mới trong nhiệm vụ này;
  mọi card là contract, không phải claim kết quả. 0.9307 chỉ là reference gần
  nhất, không phải baseline paired đã materialize.
- **Small dev / multiple testing:** 500 queries làm CI rộng. Thực hiện đúng ba
  hypotheses theo thứ tự, pre-register gates, không sweep variants rồi chọn best.
- **Incomplete labels:** self-mined top results có thể là unlabeled relevant.
  Guard chỉ giảm rủi ro, không loại bỏ; phải log/inspect ambiguous negatives.
- **Artifact dependence:** hai 2351-step adapters lịch sử có checksum khác nhau;
  cùng step không đảm bảo cùng run. Pin pairs, environment, tokenizer/model
  revision, trainer state và manifests.
- **Competition transfer:** DRiLL gần language/domain nhưng khác corpus,
  granularity, F2 và output; COLIEE/BSARD khác language/jurisdiction; BEIR/MS
  MARCO khác domain. Reported gains không phải expected project gains.
- **Legal metadata quality:** `id/link/passage` không đủ xác định hiệu lực pháp
  lý. Hướng 3 chỉ dùng relation quan sát được và missing flags; muốn status chuẩn
  cần nguồn/version có thẩm quyền ngoài phạm vi hiện tại.
- **Temporal ambiguity:** query thường không có “as-of date”; không mặc định văn
  bản mới nhất luôn đúng. Query có thể hỏi văn bản gốc hoặc lịch sử sửa đổi.
- **LTR leakage:** global graph topology từ corpus là hợp lệ; mọi statistic dùng
  labels hoặc dev outcomes là leakage. OOF fold separation áp dụng cho learned
  combiner và any label-derived transforms.
- **MaxP blind spot:** hướng 2 giữ MaxP để cô lập loss, nên fail không bác bỏ
  learned aggregation. Cần bucket annotation trước khi mở PARADE-like direction.
- **Parameter accounting:** các hướng chọn không thêm model đáng kể. Nếu sau này
  ensemble model resident, phải tính tổng đồng thời, không chỉ checkpoint được
  gọi lần lượt.
- **Open gaps:** chưa có paired Vietnamese legal ablation so sánh BCE với LCE
  trên cùng BGE; chưa có authoritative corpus graph; chưa có throughput clean
  manifest; chưa có significance test cho historical 0.9343; Qwen3/ViLegalBERT
  chưa được fine-tune cross-encoder on-task.

Decision rationale có thể audit: R/on-task failure map được ưu tiên hơn
leaderboard tổng quát; direct Vietnamese systems đứng sau R nếu thiếu ablation;
adjacent legal và general IR chỉ nâng/hạ prior. Thứ hạng sẽ đổi nếu (i) D1 audit
cho thấy label noise cao, (ii) D2 group coverage không đủ, hoặc (iii) D3 parser
không đạt precision/coverage.

## 16. Bibliography with direct links and access dates

Tất cả nguồn web dưới đây được truy cập ngày **2026-09-16**.

1. Gao, Dai & Callan (2021), [Rethink Training of BERT Rerankers in Multi-stage Retrieval Pipeline](https://arxiv.org/abs/2101.08751); [author-hosted PDF with tables](https://www.cs.cmu.edu/~callan/Papers/ecir21-Luyu-Gao-b.pdf).
2. Lu et al. (2024), [HYRR: Hybrid Infused Reranking for Passage Retrieval](https://aclanthology.org/2024.lrec-main.748/).
3. Zhou et al. (2023), [Towards Robust Ranker for Text Retrieval](https://aclanthology.org/2023.findings-acl.332/).
4. Vuong et al. (2025), [DRILL Shared Task 2025 official overview](https://aclanthology.org/2025.vlsp-1.16/).
5. Duong Hieu & Do (2025), [DRiLL: A Simple Two-Stage Retrieval Framework](https://aclanthology.org/2025.vlsp-1.20/).
6. ViDRILL team (2025), [ViDRILL: A Multi-Stage Retrieval Framework for Vietnamese Legal Document Search](https://aclanthology.org/2025.vlsp-1.17/).
7. EDM team (2025), [A Multi-Stage Legal Information Retrieval System with LTR and LLMs](https://aclanthology.org/2025.vlsp-1.19/).
8. Li et al. (2023), [PARADE: Passage Representation Aggregation for Document Reranking — official code/results](https://github.com/canjiali/PARADE); DOI [10.1145/3600088](https://doi.org/10.1145/3600088).
9. Zhuang et al. (2023), [RankT5: Fine-Tuning T5 for Text Ranking with Ranking Losses](https://arxiv.org/abs/2210.10634).
10. Yoon et al. (2024), [ListT5: Listwise Reranking with Fusion-in-Decoder](https://aclanthology.org/2024.acl-long.125/).
11. Schlatt et al. (2025), [Set-Encoder: Permutation-Invariant Inter-Passage Attention](https://arxiv.org/abs/2404.06912).
12. Schlatt et al. (2025), [Rank-DistiLLM](https://arxiv.org/abs/2405.07920).
13. Reddi et al. (2021), [RankDistil: Knowledge Distillation for Ranking](https://proceedings.mlr.press/v130/reddi21a.html).
14. Louis et al. (2023), [Finding the Law: Enhancing Statutory Article Retrieval via Graph Neural Networks](https://aclanthology.org/2023.eacl-main.203/).
15. COLIEE (2023), [official tasks and winners](https://coliee.org/archive/coliee-2023); Shao et al. (2023), [THUIR system paper](https://arxiv.org/abs/2305.06812).
16. COLIEE (2025), [official overview](https://coliee.org/COLIEE2025/overview); [official proceedings and results](https://coliee.org/documents/Proceedings/2025-Proceedings.pdf).
17. Nguyen et al. (2026), [ViLegalLM: Language Models for Vietnamese Legal Text](https://aclanthology.org/2026.findings-acl.1801/).
18. Qwen Team (2025), [Qwen3-Reranker-0.6B official model card](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B); [technical report](https://arxiv.org/abs/2506.05176).
19. Kien et al. (2020), [Answering Legal Questions by Learning Neural Attentive Text Representation](https://aclanthology.org/2020.coling-main.86/).

### Final decision table

| Rank / direction | Evidence strength | Failure-bucket fit | Expected upside | Implementation complexity | GPU cost | Inference cost | Parameter headroom | Vietnamese legal risk | Reproducibility risk | Recommended priority |
|---|---|---|---|---|---|---|---|---|---|---|
| 1. Incumbent-aware self-mining | High mechanism; direct VN system but weak ablation; strong repo fit | **Very high**: 22 rank6–20 blockers | Numeric: insufficient evidence; qualitative high | Medium | Medium, 6–12 GPU-h planning | None | unchanged ~2.86B free | Medium: false negatives | Medium: score-source/pairs provenance | **Run first** |
| 2. Document-group LCE | Strong paired general-IR evidence + direct VN group-loss precedent | **Very high**: relative ordering within top20 | Numeric: insufficient evidence; qualitative medium-high | Medium | Low-medium, 2–4 GPU-h | None | unchanged ~2.86B free | Medium: incomplete labels/positive chunk | Low-medium once D1 pairs frozen | **Run second** |
| 3. Typed legal-relation LTR block | Direct VN LTR/ref evidence + adjacent statutory graph; exact block untested | High only for authority/vintage subset | Numeric: insufficient evidence; qualitative medium | Medium parser, low model work | None | Negligible with cache | unchanged ~2.86B free | **High** until metadata audit passes | Medium-high: extraction/version drift | **Diagnostic now; full third** |
