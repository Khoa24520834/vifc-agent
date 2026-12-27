# Kiểm tra bổ sung giai đoạn 3 (truy xuất)

## dev: 723 mệnh đề (dùng để chọn cách truy xuất)

| Phương pháp | Hit@1 | Hit@5 | MRR@10 | Phủ@5, mọi đoạn | Phủ@5, chỉ đoạn bài gốc | Phủ ≥ 0,95 bằng đoạn bài gốc | Số bài khác nhau trong top-5 |
|---|---|---|---|---|---|---|---|
| bm25 | 0.963 | 0.990 (716/723) | 0.973 | 0.988 | 0.979 | 0.954 | 2.38 |
| dense | 0.914 | 0.974 (704/723) | 0.938 | 0.981 | 0.959 | 0.925 | 2.19 |
| hybrid | 0.945 | 0.990 (716/723) | 0.964 | 0.990 | 0.980 | 0.959 | 2.17 |

Mức nền: 5 đoạn đầu của một bài ngẫu nhiên khác đã phủ 0.306 số âm tiết của Evidence.

So cặp trên cùng mệnh đề (chênh lệch, khoảng tin cậy 95%):
- bm25 − hybrid: Hit@5 +0.000 [-0.006; +0.006], MRR@10 +0.009 [+0.000; +0.019], phủ chặt -0.001 [-0.007; +0.005]
- bm25 − dense: Hit@5 +0.017 [+0.006; +0.029], MRR@10 +0.035 [+0.021; +0.051], phủ chặt +0.019 [+0.008; +0.032]
- hybrid − dense: Hit@5 +0.017 [+0.006; +0.029], MRR@10 +0.026 [+0.016; +0.037], phủ chặt +0.021 [+0.010; +0.032]

## test: 500 mệnh đề (chỉ để báo cáo)

| Phương pháp | Hit@1 | Hit@5 | MRR@10 | Phủ@5, mọi đoạn | Phủ@5, chỉ đoạn bài gốc | Phủ ≥ 0,95 bằng đoạn bài gốc | Số bài khác nhau trong top-5 |
|---|---|---|---|---|---|---|---|
| bm25 | 0.970 | 0.988 (494/500) | 0.977 | 0.985 | 0.972 | 0.944 | 2.26 |
| dense | 0.916 | 0.972 (486/500) | 0.942 | 0.977 | 0.955 | 0.914 | 2.10 |
| hybrid | 0.954 | 0.990 (495/500) | 0.970 | 0.986 | 0.975 | 0.946 | 2.06 |

Mức nền: 5 đoạn đầu của một bài ngẫu nhiên khác đã phủ 0.306 số âm tiết của Evidence.

So cặp trên cùng mệnh đề (chênh lệch, khoảng tin cậy 95%):
- bm25 − hybrid: Hit@5 -0.002 [-0.012; +0.006], MRR@10 +0.007 [-0.006; +0.021], phủ chặt -0.003 [-0.013; +0.006]
- bm25 − dense: Hit@5 +0.016 [+0.000; +0.032], MRR@10 +0.035 [+0.018; +0.053], phủ chặt +0.017 [+0.001; +0.034]
- hybrid − dense: Hit@5 +0.018 [+0.006; +0.032], MRR@10 +0.028 [+0.016; +0.041], phủ chặt +0.020 [+0.008; +0.035]

## Mệnh đề test trượt bài gốc khỏi top-5

Số ca trượt: bm25 6, dense 14, hybrid 5; BM25 và dense cùng trượt 2; cả ba cùng trượt 2
- test-01256 NEI | trượt ở: dense, hybrid
  Mệnh đề: Các cán bộ nhà nước đang có xu hướng qua làm cho các công ty tư nhân do mức độ đãi ngộ và mức lương cao gấp 5 lần so với các công ty Nhà nước.
  Evidence: Về công tác cán bộ, hiện đang có sự chuyển dịch lớn từ khu vực nhà nước sang tư nhân và các doanh nghiệp FDI, nơi có chế độ đãi ngộ cao hơn, cơ chế tuyển chọn lại đơn giản hơn, do …
  Đoạn hạng 1 (dense): Tốc độ tăng trưởng của kinh tế tư nhân cao hơn tốc độ tăng trưởng chung của nền kinh tế. Phấn đấu tăng tỷ trọng đóng góp của khu vực kinh tế tư nhân vào GDP để đến năm 2025 đạt …
- test-01298 NEI | trượt ở: dense, hybrid
  Mệnh đề: Chương trình có sự chung tay của các cấp, ngành và doanh nghiệp, cá nhân giành cho Giáo dục Việt Nam và dự định sẽ mở rộng thực hiện với quy mô lớn hơn trong 5 năm tới.
  Evidence: sự chung tay của các cấp, ngành và doanh nghiệp, cá nhân giành cho Giáo dục Việt Nam
  Đoạn hạng 1 (dense): Đây là một chương trình lớn với sự chung tay của mọi ngành, cấp và doanh nghiệp, cá nhân dành cho giáo dục, tiếp sức cho học sinh, sinh viên. Giá trị của chương trình lên tới hàng …
- test-01360 NEI | trượt ở: bm25
  Mệnh đề: Ông Kim bị mệt do mang bệnh ung thư nên đã quyết định từ chức.
  Evidence: Trong khi đó, ngay trước cuộc gặp giữa Tổng thống Yoon và Thủ tướng Nhật Bản Kishida Fumio ngày 12-3, ông Kim đã từ chức với lý do mệt mỏi.
  Đoạn hạng 1 (bm25): Bệnh thường diễn tiến âm thầm trong giai đoạn sớm và tiến triển nhanh so với các bệnh ung thư khác nên người bệnh thường bỏ lỡ cơ hội điều trị triệt để. “Sự nguy hiểm của ung thư …
- test-00712 REFUTED | trượt ở: bm25, hybrid
  Mệnh đề: Sinh viên các trường sẽ thực hiện đồ án theo nhu cầu đặt hàng trên 1 lĩnh vực duy nhất.
  Evidence: Trong đó tập trung đề xuất đặt hàng các đề tài nghiên cứu, nhiệm vụ khoa học công nghệ liên ngành, liên lĩnh vực, liên trường;
  Đoạn hạng 1 (bm25): Trước ý kiến cho rằng, trong tuyển sinh đại học 2023, mỗi lĩnh vực nên có một kỳ thi riêng, Thứ trưởng Bộ Giáo dục và Đào tạo (GD&ĐT) Hoàng Minh Sơn đã có những trao đổi cụ thể. …
- test-01147 NEI | trượt ở: bm25, dense, hybrid
  Mệnh đề: Tác động môi trường của dự án xây dựng đường đối với khu vực xung quanh, bao gồm ô nhiễm tiếng ồn và lưu lượng giao thông gia tăng, không được đề cập trong bài báo.
  Evidence: thực hiện dự án xây dựng đường nối Trần Quốc Hoàn - Cộng Hòa kết nối với Nhà ga hành khách T3, Cảng Hàng không Quốc tế Tân Sơn Nhất.
  Đoạn hạng 1 (bm25): Dự án xây dựng đường Hoàng Hữu Nam (đoạn từ bến xe Miền Đông mới đến nút giao với xa lộ Hà Nội) được khởi công vào tháng 6-2015 đã thi công đạt khoảng 40% khối lượng, nhưng tạm …
- test-00236 REFUTED | trượt ở: bm25
  Mệnh đề: Chính phủ Ukraine phủ nhận có liên quan đến vụ việc UAV ở Nga và chưa đưa ra bất kỳ bình luận chính thức nào về vấn đề này.
  Evidence: Kiev chưa bình luận về vụ việc.
  Đoạn hạng 1 (bm25): Tuy nhiên, phía Deutsche Bank chưa đưa ra bình luận gì về vấn đề này. Trong những tuần gần đây, giới chức ngân hàng và các chính phủ đã hành động để ngăn chặn rủi ro lây lan trong …
- test-01123 REFUTED | trượt ở: bm25, dense, hybrid
  Mệnh đề: Dự án Đại lộ Bắc - Nam phía Đông dự kiến sẽ hoàn thành vào thời hạn ban đầu là ngày 30 tháng 6 năm 2023, bất chấp những chậm trễ và thách thức phải đối mặt.
  Evidence: Bộ GTVT cũng yêu phải hoàn thành trong tháng 3-2023 để các nhà thầu tổ chức thi công theo đúng kế hoạch
  Đoạn hạng 1 (bm25): Tiến độ thực hiện các công việc đến nay cơ bản đều đạt so với Nghị quyết 91/2022 của Chính phủ. Chủ đầu tư cam kết khởi công dự án trước ngày 30-6" - ông Dương Tấn Hiển, Phó Chủ …
- test-00845 REFUTED | trượt ở: bm25
  Mệnh đề: Lực lượng công an đã để đối tượng phạm tội chạy thoát.
  Evidence: Lực lượng công an sau đó đã đón chặn, vây bắt được Thành.
  Đoạn hạng 1 (bm25): Sau một ngày phát hiện vụ án, lực lượng công an đã bắt giữ Lê Minh Long. Hiện Cơ quan Cảnh sát điều tra Công an Đồng Nai đang di lý đối tượng từ tỉnh Gia Lai về Đồng Nai để tiếp …
