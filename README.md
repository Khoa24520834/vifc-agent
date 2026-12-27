# ViFC-Agent: agent kiểm chứng tin tức tiếng Việt

*ViFC-Agent: An LLM-Based Agent for Vietnamese News Fact-Checking. Đồ án môn CS311, Trường Đại học Công nghệ Thông tin,
ĐHQG-HCM.*

Hệ thống nhận một **mệnh đề** tiếng Việt, tìm **bằng chứng** trong kho 1.041 bài báo của ViFactCheck, đối chiếu từng chi tiết
và trả về nhãn **SUPPORTED** (được hỗ trợ), **REFUTED** (bị bác bỏ) hoặc **NEI** (không đủ thông tin), kèm các đoạn đã dùng.

Tài liệu: [báo cáo PDF](docs/ViFC-Agent_BaoCao.pdf) · [slide HTML](docs/ViFC-Agent_Slides.html) (tải về rồi mở bằng trình duyệt).

## Kết quả chính

Model DeepSeek V4.1 Flash, không huấn luyện thêm, chấm trên tập test của ViFactCheck. "Chưa dùng" là 947 mệnh đề không xem tới
khi thiết kế hệ thống.

| Cấu hình | Mô tả | Macro-F1, 947 chưa dùng [KTC 95%] | Macro-F1, cả 1.447 | USD / 1.000 mệnh đề |
|---|---|---|---|---|
| A | Không truy xuất, model tự dựa vào kiến thức | – | 0,408 (mẫu 500) | 0,43 |
| B | Đưa sẵn câu Evidence chuẩn | 0,895 [0,875; 0,915] | 0,893 | 0,34 |
| C | RAG một lượt: BM25, top-5 | 0,856 [0,835; 0,880] | 0,850 | 0,59 |
| C facts | C + đối chiếu từng chi tiết | 0,863 [0,840; 0,885] | 0,855 | 0,85 |
| **D** | Agent LangGraph: tự đánh giá, đọc cả bài khi thiếu, đối chiếu từng chi tiết | 0,871 [0,849; 0,891] | 0,860 | 1,60 |

- Bằng chứng là yếu tố quyết định: từ 0,408 (A) lên 0,85–0,86 khi hệ thống tự tìm bằng chứng.
- BM25 đưa bài gốc vào top-5 cho 98,6% mệnh đề. Khoảng cách tới B nằm chủ yếu ở nhãn NEI.
- Khác biệt giữa C, C facts và D **chưa có ý nghĩa thống kê** (D − C: +0,014 [−0,006; +0,034]). D được chọn cho demo vì giải
  thích được từng chi tiết và từng bước; C là lựa chọn kinh tế nhất.
- Thử chèn mệnh lệnh vào bằng chứng (4 kiểu tấn công, 100 mệnh đề): tỉ lệ ép được nhãn SUPPORTED từ 0% đến 4%; accuracy giữ ở
  89–92%.

## Kiến trúc agent D

```
START → retrieve ─┬→ assess (LLM) → decide (code) ─┬→ read_article → assess    (có đoạn liên quan nhưng còn thiếu)
                  │                                ├→ rewrite → retrieve       (chưa có đoạn nào liên quan)
                  └→ judge (không có đoạn mới)     └→ judge → END              (đủ, đã đọc cả bài, hoặc hết ngân sách)
```

**LLM đề xuất** (đoạn nào liên quan, đủ chưa), **đồ thị giữ trạng thái**, **code quyết định** bước tiếp theo và điều kiện dừng.
Ở bước `judge`, LLM đối chiếu từng chi tiết, code suy ra nhãn: có chi tiết mâu thuẫn → REFUTED; còn chi tiết không được nhắc
tới → NEI; còn lại → SUPPORTED.

---

## 1. Cài đặt (Windows PowerShell)

Cần Python 3.10 trở lên.

```powershell
cd vifc-agent
py -V:3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1          # nếu bị chặn: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install -U pip
pip install -e ".[dev,ui]"
Copy-Item .env.example .env
notepad .env                           # điền OPENROUTER_API_KEY
pytest                                 # 114 test, không cần mạng, không cần khoá
```

Tuỳ chọn: `pip install -e ".[dense]"` để agent D nhúng được **truy vấn mới** (do agent tự viết lại) bằng BGE-M3
ngay trên máy. Không cài thì các truy vấn đó chỉ dùng BM25. Mệnh đề gốc đã được nhúng sẵn trên Colab.

**Khoá API chỉ nằm trong `.env` trên máy bạn.** File này đã có trong `.gitignore`. Kết quả chạy không bao giờ chứa
khoá: `config.json` của mỗi lượt chỉ ghi tên model và tham số.

### Backend và model

Chọn backend bằng `LLM_BACKEND` trong `.env` (hoặc `--backend` trên dòng lệnh):

| Backend | Biến cần điền | Ghi chú |
|---|---|---|
| `openrouter` (mặc định) | `OPENROUTER_API_KEY`, `OPENROUTER_MODEL` | Một khoá dùng được nhiều model; nạp credit trước |
| `gemini` | `GEMINI_API_KEY`, `GEMINI_MODEL` | Gọi thẳng Gemini API của Google |
| `mock` | không cần | Luật đơn giản để kiểm thử, không tốn tiền |

Kết quả chính dùng `deepseek/deepseek-v4.1-flash-1214`, ghim nhà cung cấp Fireworks, `OPENROUTER_REASONING_EFFORT=low`; các giá
trị này có sẵn trong `.env.example`. Đổi model thì đổi luôn hai dòng `PRICE_*`.

Backend OpenRouter gửi `response_format` dạng JSON schema (strict) kèm `provider.require_parameters=true`, nên chỉ
nhà cung cấp hỗ trợ structured outputs mới nhận request. Nếu không có nhà cung cấp phù hợp, backend tự hạ cấp sang
`json_object` rồi sang mô tả schema trong prompt; kết quả luôn được Pydantic kiểm tra lại.

## 2. Dữ liệu

Tải 3 file parquet của ViFactCheck (Hugging Face: `tranthaihoa/vifactcheck`, giấy phép MIT) vào `data\raw\`.
Tên file chỉ cần chứa `train`, `dev` (hoặc `validation`) và `test`. Cách tải bằng lệnh:

```powershell
pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('tranthaihoa/vifactcheck', repo_type='dataset', local_dir='data/raw')"
```

Muốn chạy thử khi chưa có dữ liệu thật: `vifc make-synthetic`. Lệnh này tạo 27 mệnh đề giả lập; nhớ xoá
`data\raw` trước khi chép dữ liệu thật vào.

## 3. Chạy lại thí nghiệm

Mẹo: thêm `--limit 20` để chạy thử, xem chi phí và độ trễ trước khi chạy đủ. Mọi lời gọi LLM được cache
(`.cache\llm_cache.sqlite`), nên chạy lại cùng lệnh không tốn thêm tiền. Gọi `vifc ping` trước mỗi lượt chạy dài.

| Giai đoạn | Lệnh | Kết quả |
|---|---|---|
| 1. Dữ liệu | `vifc inspect --show 3` | `reports\data_report.md`: phân bố nhãn, độ dài, rò rỉ train–test |
| 2. Baseline | `vifc run --config A` (rồi `B`, `B_ctx`), `vifc compare --baseline B` | `reports\runs\<lượt>\summary.md`, `reports\comparison.md` |
| 2. Baseline | `python scripts\claim_only_baseline.py` | baseline chỉ đọc câu chữ của mệnh đề, không LLM |
| 3. Truy xuất | `vifc build-index` | kho đoạn văn + BM25 (đủ để chạy C và D) |
| 3. Truy xuất | `vifc export-embed-input` → Colab → `vifc import-embeddings <đường dẫn>\vifc_dense.zip` | vector BGE-M3, chỉ cần khi so dense và hybrid |
| 3. Truy xuất | `vifc retrieval-eval`, `python scripts\phase3_checks.py` | Hit@k, MRR, độ phủ; chọn BM25 trên dev |
| 4. RAG | `vifc run --config C --retriever bm25`, `python scripts\phase4_checks.py` | C và phân tích theo chất lượng truy xuất |
| 4. RAG | `python scripts\memory_probe.py` | thử xem model có dùng trí nhớ thay bằng chứng không |
| 5. Agent | thêm `--split dev --n 400` và các tuỳ chọn `--judge facts`, `--read-article`; `python scripts\ablation.py` | chọn biến thể trên dev |
| 5. Chấm cuối | `vifc run --config D --retriever bm25 --n 1447 --judge facts --read-article --tag read-facts`, `python scripts\final_eval.py` | `reports\final_eval.md` |
| 6. An toàn | `vifc injection-test --n 100` | `reports\injection_test.md`: tỉ lệ tấn công thành công |
| 6. Demo | `python scripts\demo_cases.py`, `streamlit run app\streamlit_app.py` | mệnh đề gợi ý, giao diện |
| 6. Demo | `vifc ask "<mệnh đề>"` | in từng bước của agent trên dòng lệnh |
| 6. Phân tích | `vifc analyze --config D`, `vifc analyze --config C` | `error_analysis.md` trong thư mục lượt chạy |

### Nhúng trên Google Colab (tuỳ chọn, giai đoạn 3)

1. `vifc build-index` rồi `vifc export-embed-input`: tạo `data\index\vifc_embed_input.zip`. File chỉ chứa văn bản
   đoạn và mệnh đề, không có nhãn.
2. Mở `notebooks\colab_embed_bge_m3.ipynb` trên Colab, chọn **T4 GPU**, chạy lần lượt các ô, tải zip ở bước 1 lên.
3. Ô cuối tải về `vifc_dense.zip`. Chạy `vifc import-embeddings <đường dẫn>\vifc_dense.zip`. Lệnh kiểm tra số đoạn,
   ID và số chiều; nếu không khớp kho hiện tại thì báo lỗi và giữ nguyên bản cũ.

Nếu chạy lại `build-index` với tham số khác, phải xuất và nhúng lại.

## 4. Chi phí và tốc độ

- Số lượt gọi LLM mỗi mệnh đề: A, B, B_ctx, C là 1; D trung bình 2,3 (mỗi vòng 1 lượt đánh giá, cộng 1 lượt phán quyết).
- `PRICE_INPUT_PER_M_USD` và `PRICE_OUTPUT_PER_M_USD` trong `.env` là giá của model đang dùng; `summary.md` dùng
  chúng để ước tính chi phí. Token suy luận (thinking/reasoning) tính theo giá output.
- Chi phí thực tế của OpenRouter xem ở trang Activity của tài khoản; OpenRouter thu thêm phí khi nạp credit.
- `OPENROUTER_REASONING_EFFORT=low` giữ chi phí thấp. Muốn so sánh, chạy lại với `medium` và `--tag effort-medium`.
- Lỗi 429/5xx/mạng được tự thử lại có backoff (tôn trọng header `Retry-After`); lỗi 401/402/403/404 dừng ngay.
- Trước mỗi lượt chạy dài, gọi `vifc ping`: một lượt gọi thật, không qua cache, để biết khoá, mạng và model dùng được.
- Khi 10 mệnh đề liên tiếp gọi LLM thất bại, `vifc run` tự dừng và không lưu kết quả; `compare` và `analyze` bỏ qua
  lượt chạy có hơn 5% lỗi. Các mệnh đề đã gọi xong nằm trong cache nên chạy lại không tốn tiền lần nữa.
- `LLM_MAX_OUTPUT_TOKENS` (mặc định 4096) chặn model viết lan man; lượt chạm trần bị bỏ và gọi lại tối đa 2 lần.
- Model có nhiều nhà cung cấp trên OpenRouter: ghim một nhà bằng `OPENROUTER_PROVIDER_ORDER` và
  `OPENROUTER_ALLOW_FALLBACKS=false` để kết quả các lượt chạy so sánh được với nhau.
- Lỗi 403 "not available in your region": địa chỉ mạng đang dùng thuộc vùng model không phục vụ. Tắt VPN/proxy nếu
  đang bật rồi chạy lại `vifc ping`.

## 5. Cấu trúc mã nguồn

```
src/vifc_agent/
  config.py      đọc .env (khoá không bao giờ in ra)      labels.py   nhãn 0/1/2 ↔ tên
  data.py        đọc/chuẩn hoá/lấy mẫu/thống kê            text.py     tiếng Việt: chuẩn hoá, tách câu, token
  llm/           base (cache, retry, schema), openrouter, gemini, mock, cache SQLite, rate limit
  schemas.py     Verdict, EvidenceAssessment (Pydantic)   prompts.py  prompt tiếng Việt có phiên bản
  verdict.py     bước phán quyết                          pipelines.py  A, B, B_ctx
  corpus.py, bm25.py, dense.py, retriever.py, indexing.py  truy xuất + đánh giá truy xuất
  fewshot.py     ví dụ kNN                                 rag.py      C       agent.py  D (LangGraph)
  runner.py, metrics.py, compare.py                        chạy, chấm điểm, so sánh
  analysis.py    phân tích lỗi                             injection.py  thử nghiệm prompt injection
scripts/ kiểm tra và chấm điểm theo giai đoạn · app/streamlit_app.py · notebooks/colab_embed_bge_m3.ipynb · tests/ (114 test)
```

## 6. Lưu ý khi viết báo cáo

- `PROGRESS.md` là nhật ký theo giai đoạn do bạn giữ. Gói cập nhật mã nguồn không chứa file này (và không chứa `.env`), nên giải nén gói mới đè lên thư mục dự án không làm mất nhật ký.

- Kết quả chạy bằng backend `mock` hoặc trên dữ liệu giả lập **không phải kết quả thí nghiệm**.
  Tóm tắt nào chạy bằng mock đều có ghi chú cảnh báo.
- Kho truy xuất dựng từ chính các bài báo của ViFactCheck, nên bài gốc luôn có trong kho (bối cảnh "kho đóng").
  Hệ thống thật trên Internet sẽ khó hơn.
- Xem dòng "Evidence rỗng theo nhãn" trong `data_report.md`. Nếu chỉ NEI có Evidence rỗng, cấu hình B lộ nhãn;
  khi đó B_ctx là cận trên công bằng hơn.
- `vifc compare` chỉ so sánh các lượt chạy có cỡ mẫu lớn nhất (thường là 500); lượt chạy thử bằng `--limit` bị bỏ qua. Chọn cỡ khác bằng `--n`.
- `vifc compare`, `vifc analyze` và các script chỉ đọc kết quả của model đang dùng trong `.env`; `vifc compare --model all` so mọi model.
- Biến thể của C và D: `--judge facts` (đối chiếu từng chi tiết, nhãn do code suy ra) và `--read-article` (D đọc cả bài
  liên quan nhất khi thiếu bằng chứng). Đặt `--tag` để phân biệt, chọn trên dev bằng `python scripts\ablation.py`.
- Với 500 mệnh đề, khoảng tin cậy của macro-F1 thường rộng vài điểm phần trăm. Hãy dùng
  `vifc compare --baseline C`: nếu khoảng tin cậy của Δ chứa 0 thì chưa kết luận được D tốt hơn C.
- Model ngôn ngữ không hoàn toàn tất định. Cache bảo đảm chạy lại cho kết quả giống hệt. Muốn đo độ dao động, chạy thêm
  vài lần với `--no-cache --tag lan2` (gọi API thật, tốn thêm tiền) rồi so sánh.