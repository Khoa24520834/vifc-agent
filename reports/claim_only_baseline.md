# Baseline chỉ nhìn mệnh đề (không LLM, không bằng chứng)

TF-IDF âm tiết + cặp âm tiết (26,355 đặc trưng), hồi quy logistic 3 lớp; huấn luyện trên 5,062 mệnh đề train, chọn C trên 723 mệnh đề dev.
Macro-F1 trên dev theo C: C=0.25: 0.436, C=0.5: 0.435, C=1: 0.430, C=2: 0.419, C=4: 0.417, C=8: 0.416, C=16: 0.417 -> chọn C = 0.25

## Kết quả

- Mẫu test 500 mệnh đề (cùng mẫu với A, B, B_ctx): macro-F1 0.417 [0.376; 0.459], accuracy 0.426, F1 S/R/N 0.483 / 0.304 / 0.464
- Toàn bộ test 1,447 mệnh đề: macro-F1 0.421, accuracy 0.431
- Mốc so sánh: đoán ngẫu nhiên đều ba nhãn được macro-F1 khoảng 0,33. Dữ liệu chia theo mệnh đề, nên tên riêng của một bài cũng có trong các mệnh đề train cùng bài.

Ma trận nhầm lẫn trên mẫu (hàng = nhãn gốc, cột = dự đoán S / R / N):
    SUPPORTED   92   36   47
    REFUTED     71   43   48
    NEI         43   42   78

## So từng mệnh đề với A (cũng không có bằng chứng)

Ma trận nhầm lẫn của A trên 500 mệnh đề (macro-F1 0.548):
    SUPPORTED  114   11   50
    REFUTED     28   73   61
    NEI         31   44   88

    SUPPORTED | cả hai đúng  62 | chỉ A đúng  52 | chỉ claim-only đúng  30 | cả hai sai  31
    REFUTED   | cả hai đúng  21 | chỉ A đúng  52 | chỉ claim-only đúng  22 | cả hai sai  67
    NEI       | cả hai đúng  41 | chỉ A đúng  47 | chỉ claim-only đúng  37 | cả hai sai  38
Trong 187 mệnh đề SUPPORTED/REFUTED mà A đoán đúng, claim-only cũng đúng 83 (44%).

Ví dụ REFUTED mà A bác bỏ đúng (6 trong 73): lý do nêu sự thật cụ thể là dấu hiệu trí nhớ, lý do chỉ bám vào câu chữ là dấu hiệu từ ngữ.
- test-00914 | claim-only: NEI | Có thông tin cho rằng Lầu Năm Góc sẽ tạm ngừng huấn luyện binh sĩ Nga sử dụng vũ khí phòng không Patriot do Lào, Việt Nam và Mỹ cung cấp.
  -> A: Mỹ và Lầu Năm Góc không bao giờ huấn luyện binh sĩ Nga sử dụng hệ thống phòng không Patriot, đồng thời Lào và Việt Nam cũng không sở hữu hay cung cấp hệ thống vũ khí này. Thông tin trong mệnh đề hoàn toàn sai sự thật và vô lý về mặt địa …
- test-00028 | claim-only: REFUTED | Bộ Phát triển kỹ thuật số Nga đã thừa nhận có tới 500.000 nhân viên trong lĩnh vực công nghệ thông tin của Nga đã rời khỏi nước vào tháng trước.
  -> A: Theo số liệu được Bộ trưởng Phát triển Kỹ thuật số Nga Maksut Shadaev công bố vào cuối năm 2022, có khoảng 100.000 chuyên gia CNTT rời khỏi Nga (tương đương khoảng 10% lực lượng lao động của ngành), chứ không phải 500.000 người rời đi chỉ …
- test-00530 | claim-only: REFUTED | Tháng 5-2021, Masan đã mua 20% cổ phần Phúc Long và một năm sau đó, định giá Phúc Long đã giảm phân nửa tạo điều kiện thuận lợi cho Masan trở thành công ty mẹ …
  -> A: Tháng 5/2021, Masan thông qua công ty con mua 20% cổ phần Phúc Long với định giá 75 triệu USD, nhưng ở các đợt mua tiếp theo vào năm 2022 để nắm quyền chi phối, định giá của Phúc Long tăng mạnh lên hàng trăm triệu USD chứ không hề giảm …
- test-01133 | claim-only: REFUTED | Đến năm 2030, tổng vốn đầu tư phát triển hệ thống hạ tầng dự trữ, cung ứng xăng dầu khí đốt khoảng 300.000 tỷ đồng, được huy động chủ yếu từ nguồn vốn ngoài …
  -> A: Theo Quy hoạch hạ tầng dự trữ, cung ứng xăng dầu, khí đốt quốc gia thời kỳ 2021-2030, tầm nhìn đến năm 2050 (Quyết định số 861/QĐ-TTg ngày 18/7/2023), tổng vốn đầu tư phát triển hệ thống hạ tầng dự trữ, cung ứng xăng dầu khí đốt đến năm …
- test-00735 | claim-only: NEI | "Trình phân loại văn bản AI" viết mẫu phải có ít nhất 2.000 ký tự, hoặc khoảng 150-250 từ, văn bản do AI tạo ra có thể được chỉnh sửa để tránh các công cụ phát …
  -> A: Theo công bố của OpenAI về công cụ 'AI Text Classifier', văn bản mẫu yêu cầu tối thiểu là 1.000 ký tự (tương đương khoảng 150-250 từ), chứ không phải 2.000 ký tự như mệnh đề nêu.
- test-00968 | claim-only: SUPPORTED | Bộ trưởng Bộ Giáo dục và Đào tạo Đặng Quốc Khánh đánh giá việc thành lập Phân hiệu Đại học Thái Nguyên tại Hà Giang là niềm vui, thành công chung của Bộ Giáo …
  -> A: Ông Đặng Quốc Khánh từng là Bí thư Tỉnh ủy Hà Giang và sau đó giữ chức Bộ trưởng Bộ Tài nguyên và Môi trường, chứ không phải Bộ trưởng Bộ Giáo dục và Đào tạo (Bộ trưởng Bộ GD&ĐT là ông Nguyễn Kim Sơn).

## Từ và cặp từ đẩy mạnh nhất về mỗi nhãn (số mệnh đề train chứa từ đó: S / R / N)
- SUPPORTED: “3” (304 / 158 / 148), “vừa” (72 / 17 / 18), “một” (289 / 198 / 234), “2023” (139 / 90 / 88), “sáng” (79 / 43 / 38), “ngày” (255 / 176 / 175), “nhằm” (64 / 27 / 47), “tên” (42 / 17 / 25), “mạng” (67 / 39 / 50), “trở” (66 / 38 / 43), “tối” (43 / 20 / 15), “khởi” (35 / 18 / 12)
- REFUTED: “không” (182 / 331 / 292), “chỉ” (114 / 161 / 128), “000” (40 / 81 / 35), “không có” (15 / 55 / 32), “20” (16 / 56 / 39), “hoàn” (47 / 71 / 50), “chính phủ” (43 / 65 / 49), “đến” (211 / 251 / 245), “khi” (196 / 212 / 185), “nghiệp” (108 / 119 / 93), “5” (56 / 96 / 92), “sẽ không” (10 / 27 / 13)
- NEI: “sẽ” (168 / 177 / 272), “và” (786 / 652 / 849), “thể” (152 / 143 / 231), “nhiều” (157 / 152 / 235), “các” (482 / 479 / 596), “cũng” (66 / 70 / 130), “sinh năm” (10 / 8 / 44), “nếu” (15 / 23 / 57), “tuổi” (54 / 61 / 109), “tới” (51 / 47 / 86), “lên” (58 / 60 / 96), “có thể” (60 / 61 / 108)
