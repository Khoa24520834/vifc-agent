# Thống kê dữ liệu ViFactCheck

## Số mẫu và phân bố nhãn

| Split | Số mẫu | SUPPORTED | REFUTED | NEI |
|---|---|---|---|---|
| train | 5062 | 1751 (35%) | 1658 (33%) | 1653 (33%) |
| dev | 723 | 256 (35%) | 244 (34%) | 223 (31%) |
| test | 1447 | 508 (35%) | 468 (32%) | 471 (33%) |

## Độ dài (số từ)

| Trường | TB | Trung vị | P95 | Max |
|---|---|---|---|---|
| claim | 35.8 | 34.0 | 62.0 | 165 |
| evidence | 43.3 | 39.0 | 84.0 | 259 |
| context | 690.3 | 608.0 | 1311.1 | 3602 |

## Bài báo và bằng chứng

- Số bài báo khác nhau (theo nội dung Context): **1041**
- Số mệnh đề mỗi bài: TB 6.95, tối đa 47
- Tỉ lệ Evidence nằm nguyên văn trong Context: **0.594**
- Độ phủ âm tiết của Evidence trong Context: TB **1.0**; 100% số Evidence có ít nhất 90% âm tiết nằm trong bài
- Số URL ứng với nhiều nội dung Context khác nhau: 0
- Giá trị rỗng: {"claim": 0, "evidence": 0, "context": 0, "url": 0}
- Evidence rỗng theo nhãn: {"SUPPORTED": 0, "REFUTED": 0, "NEI": 0}

## Kiểm tra rò rỉ giữa train và test

- Mệnh đề test có bài báo cũng xuất hiện ở train: **1433 / 1447 (99%)**
- Mệnh đề test trùng nguyên văn với train: 1

Few-shot luôn loại ví dụ cùng bài báo với mệnh đề đang kiểm tra để tránh lộ đáp án.
Phần lớn mệnh đề test dùng chung bài báo với train, tức dữ liệu được chia theo mệnh đề, không theo bài báo: kết quả đo khả năng kiểm chứng với bài báo đã biết, không đo khả năng tổng quát hoá sang bài báo mới.

## Chủ đề (top 15)

Cột Topic là tên chuyên mục của từng báo: 53 giá trị gốc, còn 35 sau khi gộp chữ hoa/thường và kiểu bỏ dấu (THỂ THAO = Thể thao). Bài báo ViFactCheck nhóm các chuyên mục này thành 12 chủ đề.

| Chủ đề | Số mẫu |
|---|---|
| Giáo dục | 755 |
| Thể thao | 572 |
| Văn hóa | 549 |
| Xã hội | 510 |
| Thời sự | 491 |
| Kinh tế | 487 |
| Pháp luật | 484 |
| Thế giới | 463 |
| Quốc tế | 435 |
| Sức khỏe | 378 |
| Giải trí | 301 |
| Chính trị | 270 |
| Công nghệ | 224 |
| Kinh doanh | 195 |
| Giới trẻ | 147 |
