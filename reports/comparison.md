# So sánh các cấu hình

| Cấu hình | Model | n | Accuracy | Macro-F1 [KTC 95%] | F1 S / R / N | Hit@5 | Token/mệnh đề | Chi phí (USD) | P50 / P95 (s) | Lỗi |
|---|---|---|---|---|---|---|---|---|---|---|
| A | deepseek/deepseek-v4.1-flash-1214 | 500 | 0.428 | **0.408** [0.364, 0.453] | 0.375 / 0.361 / 0.488 | - | 1,294.8 | 0.217 | 2.141 / 7.752 | 0 |
| A | google/gemini-3.8-flash | 500 | 0.550 | **0.548** [0.502, 0.590] | 0.655 / 0.503 / 0.486 | - | 762.7 | 0.5085 | 3.066 / 4.988 | 0 |
| B | deepseek/deepseek-v4.1-flash-1214 | 500 | 0.890 | **0.890** [0.859, 0.916] | 0.900 / 0.882 / 0.888 | - | 1,310.0 | 0.1713 | 1.525 / 3.961 | 0 |
| B | google/gemini-3.8-flash | 500 | 0.880 | **0.880** [0.851, 0.906] | 0.888 / 0.874 / 0.878 | - | 907.4 | 0.4971 | 2.705 / 3.848 | 0 |
| B_ctx | deepseek/deepseek-v4.1-flash-1214 | 500 | 0.860 | **0.858** [0.827, 0.886] | 0.893 / 0.857 / 0.823 | - | 3,032.4 | 0.3271 | 1.88 / 5.4 | 0 |
| B_ctx | google/gemini-3.8-flash | 500 | 0.880 | **0.880** [0.850, 0.907] | 0.906 / 0.860 / 0.875 | - | 2,166.9 | 0.9748 | 2.704 / 3.745 | 0 |
| C | deepseek/deepseek-v4.1-flash-1214 | 500 | 0.842 | **0.840** [0.810, 0.868] | 0.894 / 0.827 / 0.797 | 0.988 | 2,621.2 | 0.2869 | 1.727 / 4.171 | 0 |

Chi phí tính như khi không có cache (để so sánh công bằng giữa các cấu hình).
Chỉ gồm các lượt chạy có n = 500; bỏ qua 4 lượt chạy có cỡ mẫu khác (thường là lượt chạy thử bằng --limit). Chọn cỡ khác bằng --n.

## Cùng cấu hình, khác model (paired bootstrap, 2000 lần)

| Cấu hình | Δ Macro-F1 | KTC 95% | P(tốt hơn) |
|---|---|---|---|
| A · google/gemini-3.8-flash so với deepseek/deepseek-v4.1-flash-1214 | +0.1404 | [+0.0947, +0.1845] | 1.000 |
| B · google/gemini-3.8-flash so với deepseek/deepseek-v4.1-flash-1214 | -0.0098 | [-0.0343, +0.0130] | 0.220 |
| B_ctx · google/gemini-3.8-flash so với deepseek/deepseek-v4.1-flash-1214 | +0.0223 | [-0.0081, +0.0524] | 0.929 |

KTC không chứa 0 thì chênh lệch có ý nghĩa ở mức 5%.
