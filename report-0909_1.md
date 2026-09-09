# Báo cáo điều tra chênh lệch LegalIR và hướng cải thiện Recall

Ngày: 2026-09-09  
Phạm vi: Task 1 LegalIR, tối đa 5 `document_id` cho mỗi câu hỏi.

## 1. Kết luận ngắn

Chênh lệch giữa kết quả hiện tại và mốc của các bạn là:

| Run | Recall | Precision |
|---|---:|---:|
| Run hiện tại | 0.9228 | 0.1980 |
| Mốc bạn bè báo cáo | 0.9343 | 0.2014 |
| Chênh lệch cần bù | **+0.0115** | **+0.0034** |

Kết luận có cơ sở mạnh nhất từ các artifact hiện có là:

1. **Không phải tầng candidate retrieval đang là nguyên nhân chính.** Artifact dev hiện tại vẫn đạt candidate Recall@40 = **0.9723**, đúng với benchmark trong repo.
2. **Reranker hiện tại yếu hơn adapter champion.** Từ `artifacts/rankings_dev_full.json`, Recall@5 pre-LTR hiện đo được **0.8723**, trong khi mốc chuẩn của chain full-v3-sạch là **0.9177**. Khoảng hụt khoảng **4.55 điểm phần trăm trên dev** xuất hiện trước LTR.
3. **Có rủi ro lớn về artifact lineage và tái lập.** Submission hiện tại khác bản đang nằm ở `HEAD` ở 960/1000 câu; trung bình chỉ giao khoảng 3.716/5 ID mỗi câu. Đây là thay đổi thực về các document được chọn, không phải chỉ khác thứ tự JSON.
4. **Ưu tiên số một hiện nay là khôi phục và cố định đúng champion chain**, trước khi chạy thêm thuật toán. Nếu chạy lại với adapter/LTR khác, mọi thử nghiệm mới sẽ bị trộn với nhiễu từ quy trình.
5. Sau khi chain ổn định, hướng có tiềm năng nhất cho Recall là: **reranker training ổn định hơn và chọn checkpoint tốt**, **hard negative theo quan hệ văn bản mẹ/con và vintage**, rồi mới benchmark **BM25 thật**, **dense encoder fine-tune bằng synthetic legal queries**, và **late-interaction/ColBERT**.

Precision 0.2014 của mốc bạn bè và 0.2010 trong benchmark repo chỉ lệch 0.0004. Sai khác nhỏ này có thể đến từ snapshot nhãn, validator hoặc cách làm tròn; nó không đủ để giải thích khoảng hụt recall 0.0115. Vì vậy báo cáo này dùng Recall làm tiêu chí quyết định chính, còn Precision chỉ là guardrail.

## 2. Bằng chứng từ repo và artifact hiện tại

### 2.1. Tầng lấy ứng viên chưa phải nút thắt chính

`docs/benchmark.md` ghi nhận trên dev 500:

- sparse @40: 0.9517;
- hybrid RRF @40: 0.9723;
- hybrid raw @5: 0.9037;
- candidate_k 40 → 80 chỉ tăng khoảng 0.5 điểm.

Artifact hiện có khớp điều này:

- `artifacts/rankings_dev_full.json` có đúng 500 câu, mỗi câu 40 candidate;
- candidate Recall@40 tự kiểm tra được là **0.9723**;
- trong đó chỉ có 9 câu không có gold trong 40 candidate.

Vì vậy, nâng `candidate_k` hoặc đổi cách fusion một cách mù quáng khó bù được +1.15 điểm public. Phần lớn dư địa nằm ở việc đưa gold đang ở hạng 6–40 vào top 5.

### 2.2. Reranker hiện tại thấp hơn mốc champion

Tính trực tiếp từ 500 câu dev và 5 dòng đầu của `rankings_dev_full.json`:

| Đo trên artifact hiện tại | Giá trị |
|---|---:|
| Candidate Recall@40 | 0.9723 |
| Pre-LTR Recall@5 | 0.8723 |
| Pre-LTR số câu không hit top 5 | 55/500 |
| Số câu gold nằm ngoài top 40 | 9/500 |

Mốc benchmark chuẩn của repo cho full-v3-sạch là pre-LTR **0.9177**, OOF LTR **0.9518**, public **0.9343 / 0.2010**. Do tầng candidate gần như giữ nguyên nhưng pre-LTR giảm mạnh, giả thuyết hợp lý nhất là **adapter reranker hiện tại khác về trọng số, dữ liệu/đơn hàng training, môi trường hoặc checkpoint so với adapter tạo ra mốc 0.9343**.

### 2.3. Rủi ro artifact bị trộn giữa nhiều lần chạy

Thời điểm ghi hiện tại cho thấy các thành phần không được tạo trong cùng một manifest:

| Thành phần | Quan sát |
|---|---|
| `data/legalir/dev_500.json`, `train_rest.json` | ghi lại ngày 08/09 |
| `artifacts/training_pairs_v3.jsonl` | ghi ngày 08/09, 178,236 dòng raw, 6,272 câu |
| `artifacts/rankings_dev_full.json` | ghi ngày 09/09, 500 × 40 dòng |
| `artifacts/ltr_rerank_cross_fullv3.txt` | ghi ngày 09/09 |
| `artifacts/models/reranker-lora` | ghi ngày 09/09, checkpoint cuối 2,351 steps |
| `submissions/ir/submission.json` | đang là file modified trong working tree |

Một số kiểm tra tốt đã pass:

- train có 7,000 câu, dev 500, train_rest 6,500;
- dev và train_rest không giao nhau;
- raw training pairs hiện không chứa question_id của dev;
- submission có đủ 1,000 câu, mỗi câu 5 ID, không trùng ID trong một câu.

Tuy nhiên, việc không leak dev **không chứng minh các artifact thuộc cùng một run**. Đặc biệt, `training_pairs_v3.jsonl` được tạo trước lần ghi lại split hiện tại. Nếu split dùng cùng seed và cùng input thì nội dung có thể vẫn giống, nhưng hiện chưa có manifest/hash để chứng minh điều đó.

### 2.4. Những khác biệt kỹ thuật có thể làm run 0.9228

#### A. Adapter được train lại, không dùng đúng adapter champion

Artifact model hiện tại được ghi mới ngày 09/09. Mốc 0.9343 của repo đến từ adapter sau run full-v3-sạch ngày 02/09. Hai adapter có cùng tên thư mục nhưng không có checksum/manifest để chứng minh là cùng trọng số.

Training dùng FP16, LoRA, dynamic padding, `group_by_length` và DDP nhiều GPU. `seed=2026` đã được truyền cho Hugging Face Trainer, nhưng code chưa khóa toàn bộ nguồn nondeterminism của CUDA/DDP và chưa ghi `data_seed`, phiên bản package, số GPU hiệu dụng vào artifact. Cùng seed vì vậy chưa đảm bảo cùng checkpoint bit-by-bit.

#### B. Sai effective batch hoặc sai số step

`max_steps=2351` chỉ tương đương khoảng một epoch khi chạy đúng **2 GPU × batch 8 = global batch 16** trên dataset đã cap khoảng 37.6K pair. Nếu chạy một GPU với cùng 2,351 steps, đó chỉ khoảng nửa epoch. Nếu chạy DDP khác số GPU, epoch và thứ tự cập nhật cũng thay đổi.

Trainer state hiện tại báo epoch xấp xỉ 1.0, nên artifact này có vẻ đã chạy với global batch đúng; dù vậy, đây vẫn là điểm phải ghi log và assert, không được suy ra bằng trí nhớ.

#### C. LTR không cùng phân phối với dump dùng để train

LTR v3 dùng 6 score, 11 pair features và 6 cross-candidate features. LTR chỉ hợp lệ khi dump dev và predict test có cùng:

- adapter reranker;
- `candidate_k=40`, `chunk_k=5`;
- dense RRF bật;
- `retrieval_blend=0.25`;
- max length 2048;
- feature version/guard v3 đúng.

Nếu LTR được train từ dump của micro adapter nhưng predict bằng full adapter, hoặc dump dense-chunk nhưng predict sparse-chunk, đây là distribution shift. LTR có thể làm public giảm dù candidate retrieval không đổi.

Local hiện không có `artifacts/ltr_oof_orders.json`, dù config production khai báo file này. Điều đó không đủ để kết luận LTR sai, nhưng cho thấy quá trình kiểm định OOF chưa được đóng gói đầy đủ.

#### D. Nhầm config/step sau refactor

Chain đúng phải dùng một file `configs/production.yaml`:

```text
split_dev
→ mine-negatives
→ index-dense
→ train-transformer
→ evaluate pre-LTR + dump
→ train_ltr.py
→ predict
→ validate
```

Các config `legacy_sparse.yaml` và `legacy_hybrid.yaml` là biên bản thí nghiệm cũ. Dùng nhầm chúng có thể lấy micro adapter, tắt dense, bỏ LTR hoặc đổi source questions. Đặc biệt, mining cố ý tắt dense nhưng predict production phải bật dense RRF; đây là chủ ý của protocol, không được dùng một config tắt/bật tùy tiện cho cả hai bước.

#### E. Khác môi trường runtime/cache

Dense và lexical cache được fingerprint theo nội dung chunk, nhưng adapter và LTR hiện chưa có một manifest chung liên kết với fingerprint đó. Cần loại trừ các khác biệt sau:

- corpus 8,532 document có đúng cùng file và cùng nội dung;
- chunking 3,500 chars / overlap 250;
- embedding `AITeamVN/Vietnamese_Embedding_v2`, max length 512;
- BGE reranker đúng `BAAI/bge-reranker-v2-m3`, `num_labels=1`;
- PEFT/Transformers/Torch/LightGBM cùng phiên bản;
- checkpoint là final 2,351 steps, không phải checkpoint cũ hoặc run bị resume.

## 3. Những kết luận không nên lặp lại

Các audit trong repo đã loại hoặc hạ ưu tiên nhiều giả thuyết:

- **Dense RRF/weighted fusion đơn thuần:** không tạo gain end-to-end đáng tin; bottleneck là reranker chấm thấp các doc chỉ được dense đưa vào.
- **Dense chunk selection đơn độc:** pre-LTR có gain nhưng LTR OOF tổng lại thấp hơn champion, 0.9396 < 0.9406 trong phép thử cũ.
- **V4/v5 thêm random/dense hard negatives:** lần lượt khoảng 0.8957/0.8967 trong cấu hình đó, chưa chứng minh được gain.
- **LLM judge pointwise zero-shot:** thất bại mạnh; không được lặp lại dưới dạng thay toàn bộ thứ tự LTR.
- **Candidate_k 40 → 80:** chi phí rerank tăng mạnh nhưng gain candidate nhỏ.
- **Query expansion:** candidate ngoài top-40 chỉ còn 9/500 trong audit OOF; đây không phải đòn bẩy đầu tiên.
- **Pyvi word segmentation:** kết quả không tái lập giữa các kernel, nên chưa đủ cơ sở dùng trong production.

Các kết luận này không phủ định mọi biến thể tương ứng. Chúng chỉ nói rằng biến thể cũ, với gate cũ, không hiệu quả; mọi đề xuất mới phải chạy paired dev và OOF.

## 4. Dẫn chứng từ nghiên cứu liên quan

Các kết quả sau không thể so sánh điểm số trực tiếp với UIT DSC 2026 vì dataset/metric khác nhau; chúng được dùng để chọn giả thuyết thí nghiệm.

### 4.1. SoICT 2024: synthetic queries + hard negatives + dense retriever được fine-tune

Bài **Improving Vietnamese Legal Document Retrieval using Synthetic Data** của Son Pham Tien và cộng sự được xuất bản trong proceedings SOICT 2024, Springer CCIS, chapter 378–393. Bản arXiv mô tả pipeline:

- sinh hơn 500K truy vấn pháp lý từ passage bằng LLM;
- lọc truy vấn bằng BGE-M3, yêu cầu passage đích xuất hiện trong top 40;
- query-as-context pre-training;
- fine-tune bi-encoder/ColBERT bằng contrastive loss với hard negatives;
- dùng 1 positive và nhiều hard negatives.

Đây là bằng chứng trực tiếp cho hai khoảng trống của pipeline hiện tại: dense encoder mới chỉ zero-shot, và training data chưa được mở rộng theo các cách hỏi pháp lý đa dạng. Nó cũng khớp với audit nội bộ: dense pool tốt nhưng reranker/fusion chưa tận dụng được vì mô hình được train trên phân phối khác.

Nguồn: [arXiv 2412.00657](https://arxiv.org/abs/2412.00657), [chapter trên Springer SOICT 2024](https://link.springer.com/book/10.1007/978-981-96-4291-5?page=2).

### 4.2. EACL Findings 2026: BM25 là baseline đáng thử trước khi thay mô hình lớn

Bài **Which Works Best for Vietnamese? A Practical Study of Information Retrieval Methods across Domains** đánh giá lexical, dense, late-interaction và hybrid trên nhiều domain tiếng Việt, trong đó có ALQAC và ZaloLegalQA. Bảng kết quả legal báo cáo BM25 tốt hơn TF-IDF ở một số chỉ số quan trọng; với `AITeamVN/Vietnamese_Embedding_v2`, dense + BM25 cũng là một cấu hình mạnh. Kết luận tổng quát của bài là lexical–semantic hybrid, đặc biệt linear fusion với BM25, có tính ổn định cao hơn việc chỉ dựa vào một paradigm.

Pipeline hiện tại dùng word/char TF-IDF max-pool, không phải BM25 chuẩn. Đây là một thí nghiệm rẻ, có thể paired trực tiếp trên 500 dev trước khi đụng vào model.

Nguồn: [ACL Anthology, Findings of EACL 2026](https://aclanthology.org/2026.findings-eacl.110/), [PDF bảng legal](https://aclanthology.org/2026.findings-eacl.110.pdf).

### 4.3. ALQAC 2021: hybrid lexical–semantic và hard negative là pattern lặp lại

Tổng kết ALQAC 2021 ghi nhận các đội dùng BM25 kết hợp BERT/domain models, lexical + semantic search, hoặc classifier có feature lexical. Một số đội tạo negative bằng cách lấy ứng viên gần gold. Kết quả Task 1 cho thấy mô hình pretrained/hybrid có ưu thế rõ so với TF-IDF baseline.

Điều này ủng hộ việc giữ sparse làm kênh recall, nhưng huấn luyện reranker bằng các negative thật sự cạnh tranh, đặc biệt negative cùng “họ” văn bản thay vì random negative.

Nguồn: [A Summary of the ALQAC 2021 Competition](https://arxiv.org/abs/2204.10717).

### 4.4. Neural attentive representation: passage selection phải nhìn vào phần trả lời

Bài COLING 2020 **Answering Legal Questions by Learning Neural Attentive Text Representation** cho thấy với văn bản pháp luật dài, việc học representation có attention để chọn thông tin phù hợp giúp cải thiện recall và NDCG. Đây là cơ sở cho hướng learned passage selector hoặc late interaction, nhưng không đồng nghĩa với việc tăng `chunk_k` vô hạn. Audit hiện tại đã cho thấy MaxP cứu được nhiều miss; bước tiếp theo là chọn passage theo query tốt hơn và giữ phân phối train–test nhất quán.

Nguồn: [ACL Anthology COLING 2020](https://aclanthology.org/2020.coling-main.86/).

## 5. Kế hoạch cải thiện ưu tiên Recall

### P0 — Khôi phục tính tái lập trước khi đổi thuật toán

1. **Giữ nguyên adapter/LTR đạt 0.9343 nếu còn ở account/dataset của bạn.** Không train lại để “tái tạo gần giống” khi có thể tải đúng artifact champion.
2. Tạo `run_manifest.json` cho mỗi chain, gồm:
   - git commit và hash source bundle;
   - hash của train/dev/train_rest/test và danh sách corpus;
   - hash chunk/lexical/dense cache;
   - hash adapter, LTR và raw/capped pairs;
   - config canonical sau override;
   - số GPU, global batch, steps/epoch, package versions;
   - command đầy đủ và timestamp.
3. Thêm assert trước predict:
   - adapter hash phải khớp dump dùng train LTR;
   - dump đúng 500 câu × 40 candidate;
   - feature version v3 đúng;
   - `candidate_k=40`, `chunk_k=5`, RRF, max length 2048;
   - submission đúng 1,000 câu × 5 ID.
4. Chạy lại cùng một tập 20–50 câu hai lần trên cùng GPU. Nếu top-5 khác nhau, chưa được benchmark thuật toán mới.
5. Không dùng `max_steps=2351` cho một GPU nếu mục tiêu là một epoch. Hãy tính `steps_per_epoch = ceil(n_pairs / (batch_per_gpu × n_gpu × grad_accumulation))` rồi log và kiểm tra bằng `trainer_state`.
6. Đánh giá riêng `checkpoint-2000` và `checkpoint-2351` trên dev; không mặc định checkpoint cuối là tốt nhất.

Mục tiêu P0: khôi phục pre-LTR dev gần **0.9177** và public gần **0.9343**. Nếu không đạt, không nên kết luận các phương pháp mới thất bại vì đang so với adapter lỗi.

### P1 — Reranker ổn định và tối ưu đúng metric

Sau khi P0 pass:

- chạy 2–3 seed hoặc 2–3 checkpoint với cùng pairs;
- chấm OOF theo câu hỏi, không chấm in-sample;
- thử average normalized score hoặc rank fusion trên cùng 40 candidate;
- chỉ giữ ensemble nếu paired Recall@5 tăng và số câu bị mất không vượt ngưỡng.

Tiếp theo, thử **pairwise/listwise ranking loss** thay cho BCE pointwise. Mục tiêu là đẩy gold qua biên top-5, không chỉ học xác suất relevance độc lập. Giữ nguyên 1 positive + 5 hard negatives trước; chưa thêm v4/v5. Chọn checkpoint bằng split câu hỏi riêng hoặc 5-fold OOF.

### P2 — Hard negatives theo taxonomy lỗi

Audit OOF đã chỉ ra các nhóm còn lại: sibling, văn bản mẹ/con, vintage/sửa đổi, near-topic và một phần label-noise. Mining mới nên:

- lấy blocker thật từ train, không lấy blocker từ dev;
- ghép positive với negative cùng `doc_type`, cùng số hiệu/họ văn bản nhưng khác văn bản đích;
- tạo các cặp cũ/mới, luật/nghị định/thông tư hướng dẫn;
- giữ negative random ở tỷ lệ nhỏ để tránh mô hình chỉ học metadata;
- đo riêng từng bucket, đặc biệt rank 6–20.

Đây là hướng phù hợp hơn random negative vì bệnh chính hiện tại là phân biệt văn bản gần nhau, không phải phân biệt văn bản hoàn toàn không liên quan.

### P3 — Benchmark BM25 thật

Triển khai BM25 trên cùng chunk 3,500/250, trước hết chỉ thay score word channel. Chạy 4 phép đo paired:

1. candidate Recall@40;
2. gold outside-40;
3. pre-LTR Recall@5;
4. end-to-end OOF Recall@5 sau reranker/LTR được train cùng distribution.

Gate đề xuất: candidate @40 tăng ≥0.5 điểm hoặc end-to-end OOF tăng ≥0.3 điểm mà precision không giảm đáng kể. Nếu BM25 chỉ cứu outside-40 nhưng mất gold trong top-40, không tích hợp.

### P4 — Fine-tune dense bằng synthetic legal queries

Đây là hướng có tiềm năng cao nhưng tốn GPU. Quy trình đề xuất:

1. sinh câu hỏi theo “aspect” từ passage, tránh câu hỏi tự trỏ như “văn bản này quy định gì”;
2. lọc bằng dense top-40 và lexical sanity checks;
3. trộn synthetic queries với train thật;
4. pretrain/query-as-context rồi fine-tune contrastive với hard negatives;
5. benchmark dense-only và candidate pool trước;
6. nếu dense candidate tăng, **train lại reranker trên phân phối mới** trước khi fusion.

Không nên chỉ thay dense model rồi giữ nguyên LTR cũ: audit đã chứng minh distribution shift làm fusion không chuyển thành gain end-to-end.

### P5 — Learned passage selector / late interaction

Thử union top-5 sparse và top-5 dense thành pool passage, sau đó rerank/MaxP trong pool 10; so với sparse MaxP và dense MaxP trên cùng adapter. Nếu chi phí quá cao, dùng selector nhẹ để chọn 5 passage trước cross-encoder. Đây là cách nhắm vào bucket chunk-selection mà không lặp lại nguyên xi thí nghiệm dense-chunk đã bị LTR nuốt gain.

ColBERT/late interaction là hướng nghiên cứu dài hạn, phù hợp khi muốn tăng Recall ở các văn bản dài và sibling; nhưng cần index multi-vector, benchmark latency và train distribution mới nên không phải bước đầu tiên.

## 6. Checklist gate cho mọi thí nghiệm tiếp theo

Mỗi thí nghiệm chỉ được ghi là “tăng Recall” khi có đủ:

- [ ] cùng 500 dev, cùng gold và không leak vào training;
- [ ] candidate Recall@40 được báo cáo riêng;
- [ ] pre-LTR top-5 và OOF post-LTR top-5;
- [ ] rescued/lost theo question_id;
- [ ] phân rã outside / rank 6–20 / rank 21–40;
- [ ] precision@5 và số ID trung bình;
- [ ] adapter, dump, LTR, config và environment có hash;
- [ ] ít nhất hai lần chạy hoặc một lý do rõ ràng vì sao không thể lặp;
- [ ] không so sánh một model mới với artifact champion nếu hai artifact chưa được kiểm tra lineage.

## 7. Quyết định đề xuất

**Ngay lúc này:** ưu tiên khôi phục đúng adapter/LTR champion và khóa manifest. Dữ liệu hiện tại cho thấy run 0.9228 bị hụt chủ yếu ở reranking, không phải candidate retrieval.

**Thí nghiệm kế tiếp sau P0:** đánh giá `checkpoint-2000`/`2351`, sau đó pairwise/listwise hoặc ensemble checkpoint trên cùng top-40. Đây là đường rẻ, nhắm trực tiếp vào Recall@5 và không mâu thuẫn với audit trước.

**Đường nghiên cứu có triển vọng lớn nhất:** synthetic legal query + fine-tune dense/late-interaction, lấy SoICT làm blueprint; song song benchmark BM25 thật vì đây là thay đổi rẻ và được ủng hộ bởi các benchmark tiếng Việt gần đây.

**Không ưu tiên:** query rewrite, tăng candidate_k, LLM judge pointwise, hoặc thêm random negatives trước khi giải quyết artifact stability và reranker distribution.
