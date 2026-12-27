# So sánh các cấu hình

| Cấu hình | Model | n | Accuracy | Macro-F1 [KTC 95%] | F1 S / R / N | Hit@5 | Token/mệnh đề | Chi phí (USD) | P50 / P95 (s) | Lỗi |
|---|---|---|---|---|---|---|---|---|---|---|
| A | google/gemini-3.8-flash | 500 | 0.550 | **0.548** [0.502, 0.590] | 0.655 / 0.503 / 0.486 | - | 762.7 | 0.5085 | 3.066 / 4.988 | 0 |
| B | google/gemini-3.8-flash | 500 | 0.880 | **0.880** [0.851, 0.906] | 0.888 / 0.874 / 0.878 | - | 907.4 | 0.4971 | 2.705 / 3.848 | 0 |
| B_ctx | google/gemini-3.8-flash | 500 | 0.880 | **0.880** [0.850, 0.907] | 0.906 / 0.860 / 0.875 | - | 2,166.9 | 0.9748 | 2.704 / 3.745 | 0 |

Chi phí tính như khi không có cache (để so sánh công bằng giữa các cấu hình).
Chỉ gồm các lượt chạy có n = 500; bỏ qua 4 lượt chạy có cỡ mẫu khác (thường là lượt chạy thử bằng --limit). Chọn cỡ khác bằng --n.

## So sánh cặp với cấu hình A (paired bootstrap, 2000 lần)

| Cấu hình | Δ Macro-F1 | KTC 95% | P(tốt hơn) |
|---|---|---|---|
| B | +0.3318 | [+0.2817, +0.3808] | 1.000 |
| B_ctx | +0.3318 | [+0.2861, +0.3792] | 1.000 |

KTC không chứa 0 thì chênh lệch có ý nghĩa ở mức 5%.
