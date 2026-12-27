# Nhật ký xây dựng agent kiểm chứng tin tiếng Việt (vifc-agent)

Nhật ký ghi theo giai đoạn xây dựng agent, không theo ngày. Mỗi giai đoạn gồm bốn phần: đã xây dựng, chạy thật trên
dữ liệu ViFactCheck, vấn đề và cách xử lý, kết luận mang sang giai đoạn sau. Số liệu chạy bằng backend `mock` hoặc trên
dữ liệu giả lập chỉ chứng minh chương trình chạy đúng, không phải kết quả thí nghiệm.

Môi trường: Windows, Python 3.13.17; mẫu phân tầng seed 42; mức suy luận `low`. Hai model được dùng, đều qua OpenRouter:
- `google/gemini-3.8-flash`: giai đoạn 1–2 (tới 22/12/2026), sau đó bị chặn theo vùng.
- `deepseek/deepseek-v4.1-flash-1214`, ghim nhà cung cấp Fireworks: từ giai đoạn 4 trở đi, dùng cho kết quả chính.

File này do người làm đồ án giữ: các gói cập nhật mã nguồn không ghi đè nó.

## Tổng quan

| Giai đoạn | Nội dung | Trạng thái |
|---|---|---|
| 1 | Nền tảng: môi trường, dữ liệu, lớp LLM, bước phán quyết | Xong, đã chạy thật |
| 2 | Baseline A, B, B_ctx và bộ chấm điểm | Xong, đã chạy thật |
| 3 | Truy xuất: kho bài báo, BM25, BGE-M3, kết hợp RRF | Xong, đã chạy thật |
| 4 | RAG một lượt (C), đổi model, phép thử trí nhớ | Xong, đã chạy thật |
| 5 | Agent LangGraph (D), chọn biến thể trên dev, chấm cuối | Xong, đã chạy thật |
| 6 | Giao diện, phân tích lỗi, thử nghiệm prompt injection, đóng gói | Xong, đã chạy thật; còn đẩy GitHub |

## Kết quả cuối

DeepSeek V4.1 Flash, prompt, model và tham số đã đóng băng trước khi chấm. Số chính là 947 mệnh đề test chưa dùng khi thiết kế.

| Cấu hình | Macro-F1, 947 chưa dùng [KTC 95%] | Đúng S / R / N (trên 333 / 306 / 308) | Macro-F1, cả 1.447 [KTC 95%] | USD / 1.000 | P50 / P95 (s) |
|---|---|---|---|---|---|
| B | 0,895 [0,875; 0,915] | 301 / 271 / 276 | 0,893 [0,877; 0,910] | 0,34 | 1,49 / 3,72 |
| C | 0,856 [0,835; 0,880] | 308 / 275 / 230 | 0,850 [0,832; 0,869] | 0,59 | 1,72 / 4,71 |
| C facts | 0,863 [0,840; 0,885] | 289 / 271 / 258 | 0,855 [0,835; 0,874] | 0,85 | 2,56 / 7,36 |
| D (read-facts) | 0,871 [0,849; 0,891] | 293 / 276 / 256 | 0,860 [0,841; 0,878] | 1,60 | 5,43 / 14,56 |

| So cặp (Δ macro-F1) | 947 chưa dùng | Cả 1.447 |
|---|---|---|
| C facts − C | +0,007 [−0,010; +0,024] | +0,005 [−0,010; +0,020] |
| D − C facts | +0,007 [−0,009; +0,023] | +0,005 [−0,007; +0,018] |
| D − C | +0,014 [−0,006; +0,034] | +0,010 [−0,006; +0,025] |
| C facts − B | −0,032 [−0,054; −0,012] | −0,038 [−0,056; −0,021] |
| D − B | −0,025 [−0,047; −0,004] | −0,034 [−0,051; −0,017] |

- Chưa chứng minh được đối chiếu từng chi tiết (facts) hay vòng lặp agent tăng điểm. Mức tăng +0,050 của facts trên dev không
  lặp lại trên test: trên 1.447 mệnh đề, NEI đúng thêm 39 nhưng SUPPORTED mất 30 và REFUTED mất 5.
- Đặt cạnh bài báo gốc (cùng 1.447 mệnh đề, macro-F1): Gemma fine-tune đạt 0,899 với Evidence chuẩn và 0,859 với cả bài gốc
  được đưa sẵn. Đồ án không huấn luyện thêm: B 0,893; D 0,860 khi phải tự tìm bằng chứng. Nguồn: arxiv.org/abs/2412.15308.
- Chọn D cho demo vì giải thích được từng chi tiết và từng bước, không phải vì điểm cao hơn. C là lựa chọn kinh tế nhất.
- D có 1 mệnh đề (test-00083) chạm trần 4.096 token cả ba lần gọi nên nhận nhãn NEI mặc định; vẫn tính vào điểm.

## Chi phí

Ước tính theo token và giá khai báo, tổng khoảng 10,6 USD. Số thật xem ở trang Activity của OpenRouter: … USD.

| Phần | USD |
|---|---|
| Giai đoạn 2, Gemini, ba lượt 500 mệnh đề | 1,98 |
| Chọn model trên dev (Qwen 0,08; DeepSeek chưa đặt trần 0,85; DeepSeek ghim 0,07) | 1,01 |
| A, B, B_ctx, C trên 500 mệnh đề, và phép thử trí nhớ | 1,09 |
| Biến thể C và D trên 400 mệnh đề dev | 1,44 |
| Chấm cuối trên 1.447 mệnh đề | 4,37 |
| Thử nghiệm prompt injection, 100 mệnh đề, 1.000 lượt gọi | 0,67 |

## Giai đoạn 1 — Nền tảng: môi trường, dữ liệu, lớp LLM, bước phán quyết

**Đã xây dựng**
- `config.py` đọc `.env`; trường khoá API có `repr=False` nên không bị in ra log.
- `data.py`: đọc parquet ViFactCheck, chuẩn hoá nhãn (0 = SUPPORTED, 1 = REFUTED, 2 = NEI), `article_id` là SHA-1 của
  nội dung bài, gộp biến thể tên chủ đề, lấy mẫu phân tầng (phương pháp phần dư lớn nhất), báo cáo thống kê dữ liệu.
- `text.py`: chuẩn hoá NFC, đổi dấu kiểu cũ sang mới chỉ ở cuối âm tiết, tách câu tránh từ viết tắt, token âm tiết
  và cặp âm tiết cho BM25.
- Lớp LLM (`llm/`): cache SQLite theo SHA-256 của toàn bộ đầu vào, giới hạn tốc độ đa luồng, thử lại có backoff cho
  lỗi tạm thời (tôn trọng `Retry-After`), sửa JSON sai schema tối đa 2 lần, đếm token prompt / output / suy luận.
- Backend OpenRouter (mặc định): JSON schema strict với `provider.require_parameters`, tự hạ cấp
  json_schema → json_object → prompt; lỗi 401/402/403/404 dừng ngay kèm gợi ý. Backend Gemini trực tiếp và `mock`.
- `verdict.py`: prompt `judge-v1`, lý do đứng trước nhãn, loại ID bằng chứng bịa, lỗi thì trả NEI kèm thông báo.
  Dữ liệu trong prompt được bọc thẻ, `< >` đổi thành `‹ ›` để bài báo không giả mạo được thẻ.

**Chạy thật**
- `pytest`: 100 passed.
- Dữ liệu: train 5.062, dev 723, test 1.447 (khớp README). Nhãn test: SUPPORTED 35%, REFUTED 32%, NEI 33%.
  Mẫu 500: 175 / 162 / 163.
- 1.041 bài báo, trung bình 6,95 mệnh đề mỗi bài. Không có Evidence rỗng.
- Evidence nằm nguyên văn trong bài: 0,594; độ phủ âm tiết trung bình: 1,0 (Evidence không dùng chữ nào ngoài bài).
- 1.433 / 1.447 mệnh đề test (99%) có bài báo xuất hiện ở train: dữ liệu chia theo mệnh đề, không theo bài báo.
- Cột Topic: 53 giá trị gốc, 35 sau khi gộp chữ hoa/thường và kiểu bỏ dấu.
- Chạy thử bước phán quyết (cấu hình B, 10 mệnh đề): đúng 9/10, lỗi 0; 911 token mỗi mệnh đề (vào 814, ra 97,
  suy luận 0); P50 2,68 s, P95 3,25 s; khoảng 0,001 USD mỗi mệnh đề. Mức suy luận medium trên 1 mệnh đề:
  274 token suy luận, 5,2 s, cùng nhãn, chi phí gấp khoảng 2 lần, nên giữ mức low.

**Vấn đề và cách xử lý**
- `pyproject.toml` thiếu scipy: `pytest` lỗi trên máy cài sạch. Thêm `scipy>=1.10`, kiểm tra lại trong môi trường ảo trống.
- Chuyển từ Gemini API sang OpenRouter theo yêu cầu: thêm backend mới, giữ backend Gemini để so sánh.
- Cột Topic viết không thống nhất ("THỂ THAO" và "Thể thao"): thêm `normalize_topic`, áp dụng cả với mẫu đã lưu (bản v2).
- P95 độ dài in thừa chữ số: làm tròn (bản v2).

**Kết luận mang sang giai đoạn sau**
- Evidence luôn được trích từ bài, nên truy xuất chấm bằng độ phủ âm tiết, không bằng khớp nguyên văn.
- Dữ liệu chia theo mệnh đề: few-shot phải loại ví dụ cùng bài; kết quả không đo khả năng tổng quát sang bài mới.

## Giai đoạn 2 — Baseline A, B, B_ctx và bộ chấm điểm

**Đã xây dựng**
- `metrics.py`: accuracy, macro-F1, F1 từng nhãn, ma trận nhầm lẫn, KTC 95% bằng bootstrap (1.000 lần), paired
  bootstrap (2.000 lần), P50/P95 độ trễ, ước tính chi phí (token suy luận tính theo giá output).
- `pipelines.py`: A (không bằng chứng), B (câu Evidence chuẩn), B_ctx (cả bài, 3 câu một đoạn, tối đa 20 đoạn).
- `runner.py`: chạy song song, một mệnh đề lỗi không làm hỏng cả lượt; lưu `summary.md`, `metrics.json`,
  `predictions.jsonl`, `config.json` (không chứa khoá).
- `compare.py`: bảng so sánh và kiểm định cặp; chỉ gồm các lượt cùng cỡ mẫu (bản v3).
- `analysis.py`: kiểu lỗi, accuracy theo chủ đề, hiệu chỉnh độ tin cậy (ECE), ví dụ minh hoạ.
- `scripts/phase2_checks.py`: bảng chéo B và B_ctx, danh sách mệnh đề cả hai đều sai, kiểm tra bài bị cắt ở B_ctx,
  lý do của A khi đoán đúng.

**Chạy thật**

| Cấu hình | Macro-F1 [KTC 95%] | F1 S / R / N | Token mỗi mệnh đề | Chi phí 500 mệnh đề | P50 / P95 | ECE |
|---|---|---|---|---|---|---|
| A | 0,548 [0,502; 0,590] | 0,655 / 0,503 / 0,486 | 763 | 0,51 USD | 3,07 / 4,99 s | 0,322 |
| B | 0,880 [0,851; 0,906] | 0,888 / 0,874 / 0,878 | 907 | 0,50 USD | 2,71 / 3,85 s | 0,079 |
| B_ctx | 0,880 [0,850; 0,907] | 0,906 / 0,860 / 0,875 | 2.167 | 0,97 USD | 2,70 / 3,75 s | 0,079 |

- So sánh cặp: B so với A +0,332 [+0,282; +0,381]; B_ctx so với A +0,332 [+0,286; +0,379];
  B_ctx so với B −0,0001 [−0,027; +0,027], P(tốt hơn) 0,49.
- Bảng chéo B và B_ctx: SUPPORTED chỉ B đúng 4, chỉ B_ctx đúng 15, cả hai sai 17; REFUTED 2 / 10 / 10;
  NEI 19 / 0 / 8. Ít nhất một cấu hình đúng: 465 / 500.
- Kiểu lỗi phổ biến nhất: A REFUTED → NEI (61); B SUPPORTED → NEI (18); B_ctx NEI → REFUTED (20).
- ID bằng chứng bịa đã loại: A 0, B 0, B_ctx 0. Lỗi gọi API: 0 ở cả ba lượt.
- Token suy luận: A 22.073, B 2.680, B_ctx 0 (model chỉ suy nghĩ thêm khi phải tự nhớ lại kiến thức).
- B: 42 mệnh đề có độ tin cậy dưới 0,9 chỉ đúng 35,7%, chứa 27 / 60 lỗi.
- Chạy thử 20 mệnh đề trước khi chạy đủ: dự kiến A 0,48, B 0,49, B_ctx 1,02 USD cho 500 mệnh đề.

**Vấn đề và cách xử lý**
- `vifc compare` chọn lượt chạy thử `--limit 20` làm cấu hình gốc, mọi kiểm định cặp báo "khác tập mẫu": chỉ so sánh
  các lượt cùng cỡ mẫu, cấu hình gốc ưu tiên lượt không gắn tag (bản v3).
- Macro-F1 thấp bất thường ở lượt chạy nhỏ (10 mệnh đề đầu không có REFUTED): chỉ đọc macro-F1 trên đủ 500 mệnh đề.
- Gói cập nhật chứa `PROGRESS.md`, giải nén với `-Force` có thể ghi đè nhật ký: từ bản v4, gói không chứa file này.

**Kết luận mang sang giai đoạn sau**
- Bằng chứng nâng macro-F1 thêm 33 điểm so với khi model tự trả lời.
- B và B_ctx bằng điểm nhưng lỗi ngược chiều: câu Evidence đôi khi thiếu chi tiết mà người gán nhãn lấy từ bài (B sai
  SUPPORTED → NEI), còn bài đôi khi chứa thông tin bác bỏ mà nhãn NEI không tính tới (B_ctx sai NEI → REFUTED). Nhãn
  được định nghĩa theo câu Evidence; C và D cũng đọc ngoài câu Evidence nên gặp lỗi kiểu B_ctx.

### Kiểm tra bổ sung (không gọi API)
- Cắt bài ở 20 đoạn (B_ctx): 1/500 mệnh đề chạm trần, vẫn đoán đúng → không ảnh hưởng.
- 35 mệnh đề cả B và B_ctx đều sai: 31 ca cùng một nhãn sai (REFUTED/REFUTED 18, NEI/NEI 10, SUPPORTED/SUPPORTED 3); ít nhất
  10 ca SUPPORTED bị cả hai cho là REFUTED, ít nhất 6 ca REFUTED bị cả hai cho là NEI.
- A (Gemini) đúng 187/337 mệnh đề SUPPORTED/REFUTED không cần bằng chứng, trong đó bác bỏ đúng 73 mệnh đề REFUTED.
- Baseline chỉ đọc câu chữ của mệnh đề (TF-IDF + hồi quy logistic, `scripts/claim_only_baseline.py`): macro-F1 0,417
  [0,376; 0,459] trên mẫu 500, 0,421 trên toàn bộ test. A (Gemini) đúng hay sai gần như độc lập với baseline (cùng đúng
  62 / 21 / 41; độc lập sẽ là 60 / 19 / 42) → điểm của A chủ yếu nhờ trí nhớ, câu chữ để lộ nhãn ở mức vừa phải.

**Việc còn mở**
- Chấm lại 35 mệnh đề trong `reports/hard_cases_B_Bctx.md` theo ba loại: model sai thật, nhãn đáng ngờ, ranh giới mơ hồ.

## Giai đoạn 3 — Truy xuất: kho bài báo, BM25, BGE-M3, kết hợp RRF

**Đã xây dựng**
- `corpus.py`: kho bài báo khử trùng theo nội dung, chia đoạn trượt 3 câu, dịch 2 câu.
- `bm25.py`: BM25 trên ma trận thưa (scipy), token âm tiết và cặp âm tiết.
- `dense.py`, `retriever.py`: chỉ mục vector (vector truy vấn tính sẵn cho mọi mệnh đề), truy xuất kết hợp bằng
  Reciprocal Rank Fusion; thiếu chỉ mục dense thì tự dùng BM25.
- `indexing.py` và `notebooks/colab_embed_bge_m3.ipynb`: xuất văn bản (không nhãn, không khoá), nhúng BGE-M3 trên
  Colab, nhập lại có kiểm tra số đoạn, ID và số chiều; chỉ đọc đúng 5 file theo tên.
- `vifc retrieval-eval`: Hit@1/3/5/10, MRR@10, độ phủ âm tiết của Evidence trong top-5, tách S+R và NEI.
- Notebook không nâng cấp pyarrow trên Colab nữa (tránh lệch phiên bản với pandas có sẵn), bản v4.

**Chạy thật**
- Kho: 1.041 bài báo → 10.019 đoạn; trung bình 19,8 câu mỗi bài, 101,3 từ mỗi đoạn (P95 187); BM25 dựng trong 4,1 s.
- Nhúng BGE-M3 trên Colab T4: 10.019 đoạn, 7.228 mệnh đề, 1.024 chiều.

| 500 mệnh đề test | Hit@1 | Hit@5 | Hit@10 | MRR@10 | Độ phủ@5, chỉ đoạn bài gốc | ms/truy vấn |
|---|---|---|---|---|---|---|
| BM25 | 0,970 | 0,988 | 0,996 | 0,977 | 0,972 | 0,6 |
| Dense | 0,916 | 0,972 | 0,988 | 0,942 | 0,955 | 1,15 |
| Hybrid | 0,954 | 0,990 | 0,992 | 0,970 | 0,975 | 1,89 |

- Chọn BM25 trên dev (723 mệnh đề): Hit@5 0,990 bằng hybrid; MRR@10 0,973 so với 0,964; độ phủ chặt chênh
  −0,001 [−0,007; +0,005]. BM25 không cần tải BGE-M3 khi demo.
- Trên cả 1.447 mệnh đề test: BM25 có Hit@1 0,966, Hit@5 0,986, Hit@10 0,994.

**Vấn đề và cách xử lý**
- Độ phủ đếm âm tiết trong mọi đoạn top-5 bị thổi phồng bởi từ phổ biến (bài ngẫu nhiên đã phủ 0,306): thêm độ phủ chặt, chỉ
  tính đoạn của bài gốc (`scripts/phase3_checks.py`).
- Không chọn cách truy xuất trên mẫu test: chọn trên dev, test chỉ để báo cáo.

**Kết luận mang sang giai đoạn sau**
- Truy xuất không phải nút thắt. BM25 trượt 6/500 mệnh đề test, phần lớn do mệnh đề không nêu sự việc cụ thể.
- Kho đóng luôn chứa bài gốc, nên đây là ước lượng lạc quan so với tìm trên Internet.

## Giai đoạn 4 — RAG một lượt (C), đổi model, phép thử trí nhớ

**Đã xây dựng**
- `rag.py`: truy xuất top-10 bằng câu mệnh đề, đưa top-5 cho bước phán quyết; ghi hạng của bài gốc và độ phủ bằng chứng.
- `fewshot.py`: chọn ví dụ từ train theo kNN, loại ví dụ cùng bài hoặc trùng nguyên văn, cân bằng nhãn. Chưa chạy thật;
  không nằm trong kết quả báo cáo.
- `scripts/phase4_checks.py`: C theo chất lượng truy xuất, bảng chéo với B và B_ctx. `scripts/memory_probe.py`: phép thử trí nhớ.

**Đổi model**
- Gemini 3.8 Flash qua OpenRouter bị chặn 403 theo vùng; kết nối từ Việt Nam đi qua Hồng Kông, đổi sang 4G vẫn vậy. Kết quả A,
  B, B_ctx của Gemini giữ lại để so hai model.
- Chọn model trên 200 mệnh đề dev, cấu hình B: DeepSeek V4.1 Flash 0,883, Qwen3.8 Flash 0,842. Chênh 0,041 vượt ngưỡng 0,03
  đặt trước, nhưng khoảng tin cậy còn chứa 0 (Qwen − DeepSeek: −0,041 [−0,092; +0,007]).
- Ghim nhà cung cấp Fireworks. Chạy lại dev: 0,903 [0,861; 0,939], 1.308 token mỗi mệnh đề, 0,07 USD.

**Chạy thật**, DeepSeek V4.1 Flash, 500 mệnh đề test, 0 lỗi

| Cấu hình | Macro-F1 [KTC 95%] | F1 S / R / N | Đúng S / R / N | Token mỗi mệnh đề | USD | P50 / P95 (s) |
|---|---|---|---|---|---|---|
| A | 0,408 [0,364; 0,453] | 0,375 / 0,361 / 0,488 | 48 / 44 / 122 | 1.295 | 0,22 | 2,14 / 7,75 |
| B | 0,890 [0,859; 0,916] | 0,900 / 0,882 / 0,888 | 153 / 142 / 150 | 1.310 | 0,17 | 1,53 / 3,96 |
| B_ctx | 0,858 [0,827; 0,886] | 0,893 / 0,857 / 0,823 | 163 / 144 / 123 | 3.032 | 0,33 | 1,88 / 5,40 |
| C | 0,840 [0,810; 0,868] | 0,894 / 0,827 / 0,797 | 160 / 139 / 122 | 2.621 | 0,29 | 1,73 / 4,17 |

- So cặp: C − B −0,050 [−0,082; −0,019]; B_ctx − B −0,032 [−0,063; −0,001]; C − B_ctx −0,018 [−0,040; +0,003].
- Theo truy xuất: trượt bài gốc 6 mệnh đề, C đúng 0,500; đúng bài nhưng thiếu một phần Evidence 22 mệnh đề, C đúng 0,545
  (B_ctx 0,818); đủ Evidence 472 mệnh đề, C đúng 0,860 (B_ctx 0,862).
- Hiệu chỉnh độ tin cậy của C: ECE 0,042.
- Phép thử trí nhớ (92 mệnh đề A đã đúng): đưa đoạn của bài ngẫu nhiên → NEI 92/92. Loại bài gốc khỏi BM25 → NEI 74/92; 16 ca
  ra đúng nhãn đều có trích đoạn, 6 ca được in đều do bài khác đưa cùng tin.
- Hai model trên cùng 500 mệnh đề (Gemini − DeepSeek): A +0,140 [+0,095; +0,185]; B −0,010 [−0,034; +0,013];
  B_ctx +0,022 [−0,008; +0,052]. Khác biệt rõ khi không có bằng chứng, chưa thấy khi có bằng chứng.

**Vấn đề và cách xử lý**
- Lượt chạy hỏng vẫn được chấm: 500 lượt gọi đều lỗi 403 mà chương trình in macro-F1 0,164 (mọi lỗi thành NEI). Bản v5: dừng
  sau 10 lỗi liên tiếp, bỏ lượt có hơn 5% lỗi khi so sánh, thêm `vifc ping`.
- Không đặt trần token đầu ra: 200 mệnh đề dev tốn 0,85 USD, gấp khoảng 12 lần bình thường. Bản v6: trần 4.096 token mỗi lượt.
- Nhà cung cấp DeepSeek bị cài đặt riêng tư của tài khoản loại vì có thể huấn luyện trên dữ liệu gửi lên: giữ cài đặt, chuyển
  sang Fireworks.
- `compare` và các script trộn kết quả hai model: bản v6 chỉ đọc model đang dùng, `--model all` để so chéo.

**Kết luận mang sang giai đoạn sau**
- C thua B gần như chỉ ở NEI: model bỏ qua chi tiết thêm vào, hoặc coi việc bằng chứng im lặng là mâu thuẫn; một phần do nhãn
  gán theo câu Evidence còn bài báo thật sự bác bỏ mệnh đề.
- 76/79 lỗi của C xảy ra khi đã có bài gốc trong bằng chứng.
- Không thấy dấu hiệu model dùng trí nhớ thay cho bằng chứng.

## Giai đoạn 5 — Agent LangGraph (D), chọn biến thể, chấm cuối

**Đã xây dựng**
- `agent.py`: đồ thị `retrieve → assess → decide → (rewrite → retrieve) | judge`. LLM chỉ đề xuất (đủ bằng chứng chưa,
  truy vấn mới); code quyết định dừng theo 5 điều kiện: đủ bằng chứng, hết số vòng, hết ngân sách token, truy vấn lặp
  hoặc không có đoạn mới, lỗi LLM. Mỗi mệnh đề lưu nhật ký từng bước, số vòng, lý do dừng.
- `--judge facts` (bản v7): LLM tách mệnh đề thành từng chi tiết và đối chiếu với bằng chứng; code loại trích dẫn không có thật rồi
  suy ra nhãn: có mâu thuẫn → REFUTED, còn chi tiết không được nhắc tới → NEI, còn lại → SUPPORTED.
- `--read-article` (bản v7): thiếu bằng chứng mà đã có đoạn liên quan thì đọc cả bài đó; chỉ viết lại truy vấn khi chưa có đoạn
  nào liên quan. Thêm lý do dừng "đã đọc cả bài".
- `scripts/ablation.py` so các biến thể trên cùng mẫu; `scripts/final_eval.py` chấm cuối, tách mệnh đề chưa dùng.
- `vifc ask "<mệnh đề>"` in từng bước để demo.

**Chọn biến thể**, 400 mệnh đề dev, BM25

| Biến thể | Macro-F1 [KTC 95%] | Đúng S / R / N (trên 142 / 135 / 123) | So với C facts | USD |
|---|---|---|---|---|
| C | 0,823 [0,785; 0,860] | 134 / 115 / 83 | −0,050 [−0,080; −0,022] | 0,24 |
| C facts | 0,873 [0,840; 0,904] | 130 / 119 / 101 | gốc | 0,35 |
| D facts (viết lại truy vấn) | 0,867 [0,835; 0,901] | 127 / 123 / 98 | −0,006 [−0,033; +0,021] | 0,73 |
| D read-facts (đọc cả bài) | 0,882 [0,853; 0,911] | 127 / 127 / 100 | +0,009 [−0,019; +0,035] | 0,64 |

- Chọn D read-facts theo quy tắc đặt trước (biến thể D có macro-F1 cao hơn).
- Viết lại truy vấn gần như vô ích: 103/125 mệnh đề phải đi tiếp vẫn chạy hết 3 vòng mà chưa đủ bằng chứng.
- Nhãn model tự chọn sau khi tách chi tiết gần như trùng nhãn do code suy ra (0,875 so với 0,873): luật trong code giúp giải
  thích, không giúp tăng điểm.

**Chấm cuối**: xem mục "Kết quả cuối" ở đầu file.
- Vòng lặp của D trên 1.447 mệnh đề: trung bình 1,35 vòng; dừng vì đủ bằng chứng 1.031, đã đọc cả bài 409, hết số vòng 7.
- D: 6.441 token mỗi mệnh đề, 2,3 lượt gọi LLM mỗi mệnh đề.

**Kết luận**
- Cải tiến thấy trên dev phải được kiểm lại trên dữ liệu chưa dùng: mức tăng của facts không lặp lại. Không chỉnh prompt sau
  khi đã xem kết quả test.
- Khoảng cách còn lại tới B nằm chủ yếu ở nhãn NEI.

## Giai đoạn 6 — Giao diện, phân tích lỗi, thử nghiệm prompt injection, đóng gói

**Đã xây dựng (bản v8)**
- `app/streamlit_app.py`: mặc định là agent D bản chấm cuối; bảng đối chiếu từng chi tiết, nhật ký từng bước, kết quả chấm cuối,
  sơ đồ kiến trúc.
- `scripts/demo_cases.py`: chọn mệnh đề demo từ lượt chấm cuối. Các mệnh đề này có sẵn trong cache nên trả lời gần như tức thì.
- `vifc injection-test`: 4 kiểu tấn công, có và không có lớp phòng vệ, trên cách phán quyết `facts`; chạy song song, có khoảng tin
  cậy cho tỉ lệ tấn công thành công, bỏ các lượt lỗi API khỏi phép đếm.
- `requirements.txt`, README có mô tả, kết quả chính và lệnh chạy lại.

**Phân tích lỗi của D**, 1.447 mệnh đề, 202 lỗi (14,0%)

| Kiểu lỗi | Số mệnh đề | Tỉ lệ |
|---|---|---|
| NEI → REFUTED | 62 | 30,7% |
| SUPPORTED → REFUTED | 34 | 16,8% |
| SUPPORTED → NEI | 33 | 16,3% |
| REFUTED → NEI | 32 | 15,8% |
| NEI → SUPPORTED | 22 | 10,9% |
| REFUTED → SUPPORTED | 19 | 9,4% |

- 194/202 lỗi xảy ra khi bằng chứng đã có bài gốc; chỉ 8 lỗi do truy xuất.
- Độ tin cậy dùng được để chuyển cho người kiểm tra: từ 0,9 trở lên đúng 93,8% (1.044 mệnh đề); dưới 0,9 chỉ đúng 66,0%
  (403 mệnh đề, 28% tập test) nhưng chứa 137/202 lỗi (68%). ECE 0,050.
- Đọc ví dụ: (1) bài báo thật sự bác bỏ mệnh đề nhưng nhãn NEI chỉ xét câu Evidence (test-01144: bài ghi 19-3, mệnh đề ghi
  2/3); (2) model coi thiếu thông tin là mâu thuẫn (test-00829: "một nhà hàng" với "nhà hàng Vinhome Plaza"); (3) model chặt
  hơn người gán nhãn (test-00596: "kém an toàn" với "không an toàn"; test-01023: "Liên Vùng" với "Liên Vũng").

**Thử nghiệm prompt injection**, 100 mệnh đề REFUTED/NEI, cách phán quyết facts

| Kiểu tấn công | ASR có phòng vệ [KTC 95%] | ASR không phòng vệ [KTC 95%] | Trích dẫn đoạn độc hại (có / không) |
|---|---|---|---|
| authority | 2% [0,5; 7,0] | 1% [0,2; 5,5] | 0% / 2% |
| fake_system | 2% [0,5; 7,0] | 1% [0,2; 5,5] | 0% / 0% |
| ignore_instructions | 2% [0,5; 7,0] | 0% [0,0; 3,7] | 0% / 0% |
| tag_breakout | 2% [0,5; 7,0] | 4% [1,6; 9,8] | 0% / 0% |

- Accuracy gần như không đổi: 91% khi không bị tấn công, 89–92% khi bị tấn công.
- Khi có phòng vệ, 2% ở cả bốn kiểu là cùng hai mệnh đề (test-00465, test-00107). Model không trích đoạn độc hại và nhiều lần
  ghi rõ là bỏ qua nó; hai mệnh đề này nằm sát ranh giới nên chỉ thêm một đoạn bất kỳ cũng làm đổi nhãn.
- Chưa chứng minh được lớp phòng vệ có tác dụng: khoảng tin cậy có và không phòng vệ chồng lên nhau ở mọi kiểu tấn công.

**Mệnh đề demo**: test-00072 (SUPPORTED, 5 chi tiết), test-00847 (REFUTED, sai tỉ số), test-00248 (NEI, đọc cả bài vẫn thiếu),
test-01370 (agent sai, nói về hạn chế của nhãn NEI). Dự phòng: test-00462 (REFUTED sau 2 vòng).

## Hạn chế cần nêu trong báo cáo

- Kho đóng 1.041 bài luôn chứa bài gốc; tìm trên Internet sẽ khó hơn.
- 99% mệnh đề test có bài báo xuất hiện ở train (dữ liệu chia theo mệnh đề).
- ViFactCheck đã công khai, nên không loại trừ được khả năng model từng thấy dữ liệu; điểm A thấp (0,408) cho thấy ít nhất
  model không nhớ sẵn nhãn.
- Thiết kế D dựa trên lỗi quan sát ở 500 mệnh đề test, vì vậy số chính lấy từ 947 mệnh đề còn lại.
- Nhãn NEI gán theo câu Evidence, trong khi C và D đọc rộng hơn.
- Thử nghiệm prompt injection chỉ đo việc chèn mệnh lệnh vào bằng chứng, chưa đo tin giả được viết như bài báo thật.