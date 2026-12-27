# Biến thể trên dev, 400 mệnh đề, model deepseek/deepseek-v4.1-flash-1214

| Biến thể | Macro-F1 [KTC 95%] | Đúng S / R / N | N→S | N→R | S→N | R→N | Token/mệnh đề | USD | Lỗi |
|---|---|---|---|---|---|---|---|---|---|
| C | 0.823 [0.785; 0.860] | 134 / 115 / 83 | 18 | 22 | 6 | 11 | 2,663 | 0.2366 | 0 |
| C facts | 0.873 [0.840; 0.904] | 130 / 119 / 101 | 7 | 15 | 8 | 10 | 3,367 | 0.345 | 0 |
| C facts · nhãn model tự chọn | 0.875 [0.844; 0.905] | 131 / 119 / 101 | 7 | 15 | 8 | 10 | 3,367 | 0.345 | 0 |
| D facts | 0.867 [0.835; 0.901] | 127 / 123 / 98 | 7 | 18 | 13 | 8 | 7,290 | 0.7268 | 0 |
| D facts · nhãn model tự chọn | 0.867 [0.835; 0.901] | 127 / 123 / 98 | 7 | 18 | 13 | 8 | 7,290 | 0.7268 | 0 |
| D read-facts | 0.882 [0.853; 0.911] | 127 / 127 / 100 | 7 | 16 | 13 | 5 | 6,429 | 0.6368 | 0 |
| D read-facts · nhãn model tự chọn | 0.882 [0.853; 0.911] | 127 / 127 / 100 | 7 | 16 | 13 | 5 | 6,429 | 0.6368 | 0 |

So cặp với C facts (paired bootstrap, 2000 lần):
- C: Δ macro-F1 -0.050 [-0.080; -0.022]
- C facts · nhãn model tự chọn: Δ macro-F1 +0.002 [+0.000; +0.007]
- D facts: Δ macro-F1 -0.006 [-0.033; +0.021]
- D facts · nhãn model tự chọn: Δ macro-F1 -0.006 [-0.033; +0.021]
- D read-facts: Δ macro-F1 +0.009 [-0.019; +0.035]
- D read-facts · nhãn model tự chọn: Δ macro-F1 +0.009 [-0.019; +0.035]

Vòng lặp agent:
- D facts: trung bình 1.58 vòng, phân bố {'1': 275, '2': 18, '3': 107}, lý do dừng {'sufficient': 297, 'max_rounds': 103}
- D read-facts: trung bình 1.327 vòng, phân bố {'1': 275, '2': 119, '3': 6}, lý do dừng {'sufficient': 292, 'article_read': 104, 'max_rounds': 4}
