# Kiểm tra bổ sung giai đoạn 4 (cấu hình C)

Model deepseek/deepseek-v4.1-flash-1214. Tuỳ chọn của C: {'k': 5, 'retriever': 'bm25', 'fewshot': 0, 'retriever_effective': 'bm25'}; 500 mệnh đề. Các ô là accuracy.

## 1. Theo việc A (không bằng chứng) đúng hay sai

| Nhóm | Số mệnh đề | A | B | B_ctx | C |
|---|---|---|---|---|---|
| A đúng | 214 | 1.000 | 0.916 | 0.860 | 0.841 |
| A sai | 286 | 0.000 | 0.871 | 0.860 | 0.843 |

## 2. Theo chất lượng truy xuất của C

| Nhóm | Số mệnh đề | A | B | B_ctx | C |
|---|---|---|---|---|---|
| Trượt bài gốc | 6 | 0.333 | 0.667 | 0.833 | 0.500 |
| Đúng bài, thiếu một phần Evidence | 22 | 0.364 | 0.773 | 0.818 | 0.545 |
| Phủ ≥ 0,95 Evidence | 472 | 0.432 | 0.898 | 0.862 | 0.860 |

## 3. Bảng chéo theo nhãn

    SUPPORTED | cả hai đúng 147 | chỉ B đúng   6 | chỉ C đúng  13 | cả hai sai   9
    REFUTED   | cả hai đúng 133 | chỉ B đúng   9 | chỉ C đúng   6 | cả hai sai  14
    NEI       | cả hai đúng 120 | chỉ B đúng  30 | chỉ C đúng   2 | cả hai sai  11

    SUPPORTED | cả hai đúng 157 | chỉ B_ctx đúng   6 | chỉ C đúng   3 | cả hai sai   9
    REFUTED   | cả hai đúng 136 | chỉ B_ctx đúng   8 | chỉ C đúng   3 | cả hai sai  15
    NEI       | cả hai đúng 117 | chỉ B_ctx đúng   6 | chỉ C đúng   5 | cả hai sai  35

## 4. 53 mệnh đề C sai mà B hoặc B_ctx đúng
Kiểu lỗi: NEI -> REFUTED: 19, NEI -> SUPPORTED: 12, REFUTED -> NEI: 11, SUPPORTED -> REFUTED: 5, SUPPORTED -> NEI: 4, REFUTED -> SUPPORTED: 2
- test-00697 NEI -> SUPPORTED | đủ Evidence | Nguyễn Thanh Tiền (Tý chợ) phạm tội "Giết người" đã bỏ trốn khỏi địa phương nên cơ quan điều tra đã tách vụ án để điều tra xử lý sau.
  Evidence: Đối với Nguyễn Thanh Tiền (Tý chợ) đã bỏ trốn khỏi địa phương nên cơ quan điều tra đã tách vụ án để điều tra xử lý sau.
  Lý do của C: E1 nêu rõ Nguyễn Thanh Tiền (Tý chợ) đã bỏ trốn khỏi địa phương nên cơ quan điều tra đã tách vụ án để điều tra xử lý sau, trong bối cảnh vụ án truy tố các bị cáo về tội "Giết người". Các chi tiết về tên riêng, biệt danh, hành vi bỏ trốn và việc tách vụ án đều …
- test-00797 SUPPORTED -> NEI | thiếu Evidence | Đường bay thẳng Cần Thơ - Vân Đồn được bí thư đưa ra viễn cảnh đầy tiềm năng xuất khẩu hàng thủy sản, đồng thời là ước muốn của người Việt Nam.
  Evidence: Bí thư đã đưa ra viễn cảnh đầy tiềm năng xuất khẩu hàng thủy sản qua đường bay thẳng Cần Thơ - Vân Đồn là ước mong của Việt Nam chúng ta
  Lý do của C: Bằng chứng E1 và E2 xác nhận Bí thư Tỉnh ủy Quảng Ninh Nguyễn Xuân Ký đưa ra viễn cảnh tiềm năng xuất khẩu hàng thủy sản qua đường bay thẳng Cần Thơ - Vân Đồn. Tuy nhiên, không có đoạn bằng chứng nào đề cập đường bay này là ước muốn của người Việt Nam.
- test-00070 SUPPORTED -> NEI | thiếu Evidence | Áp lực thi tuyển sinh, nhiều học sinh ăn uống, ngủ nghỉ không điều độ, căng thẳng quá mức.
  Evidence: Từ đầu năm đến giờ hầu như tối nào em cũng học tới 12 giờ đêm mà vẫn cảm thấy chưa an tâm. em càng cảm thấy áp lực hơn Con áp lực đến trầm cảm, phụ huynh lo rối bời Chị Trần Thanh Thúy - một phụ …
  Lý do của C: Bằng chứng E1, E2 chỉ nêu áp lực và sự căng thẳng trong kỳ thi tuyển sinh, không đề cập việc học sinh ăn uống, ngủ nghỉ không điều độ. E4 nhắc đến "ăn uống, ngủ nghỉ" nhưng trong ngữ cảnh sức khỏe người già, không liên quan và thậm chí nói là tự ăn uống, ngủ …
- test-00118 NEI -> REFUTED | đủ Evidence | Khi học sinh không trúng tuyển NV1 được xét tuyển NV2 nhưng phải có điểm xét tuyển cao hơn điểm chuẩn trúng tuyển NV1 của trường ít nhất 1 điểm và nếu vẫn không trúng tuyển NV2 thì thí sinh đó đã bị …
  Evidence: Học sinh không trúng tuyển NV1 được xét tuyển NV2 nhưng phải có điểm xét tuyển cao hơn điểm chuẩn trúng tuyển NV1 của trường ít nhất 1 điểm.
  Lý do của C: Mệnh đề phù hợp với bằng chứng ở phần đầu: không trúng NV1 được xét NV2 nhưng phải có điểm cao hơn điểm chuẩn NV1 của trường ít nhất 1 điểm. Tuy nhiên, bằng chứng nêu rõ học sinh không trúng NV1, NV2 vẫn được xét tuyển NV3 (với điều kiện cao hơn ít nhất 2 …
- test-01370 NEI -> REFUTED | đủ Evidence | Trong các phương thức xét tuyển thì chỉ tiêu cho đánh giá năng lực là nhiều nhất, hơn 40% tổng chỉ tiêu tuyển sinh của trường.
  Evidence: Các phương thức tuyển sinh của Đại học Quốc gia Hà Nội cơ bản ổn định, gồm xét theo điểm thi tốt nghiệp THPT; xét bằng điểm thi đánh giá năng lực; bằng các kỳ thi, chứng chỉ quốc tế kết hợp với học …
  Lý do của C: Bằng chứng E1 cho thấy tại Đại học Quốc gia Hà Nội, chỉ tiêu xét từ điểm thi đánh giá năng lực chỉ 20%, trong khi 56% chỉ tiêu tuyển từ điểm thi tốt nghiệp THPT. Như vậy phương thức đánh giá năng lực không phải nhiều nhất và không vượt 40% tổng chỉ tiêu.
- test-00639 NEI -> SUPPORTED | đủ Evidence | Thời gian qua, rất nhiều vụ việc liên quan đến sử dụng vũ lực, bạo hành, lợi dụng, cưỡng ép đối với trẻ em đã gây ra sự phẫn nộ rất lớn cho xã hội.
  Evidence: thời gian qua, rất nhiều vụ việc liên quan đến sử dụng vũ lực, bạo hành đối với trẻ em đã gây sự phẫn nộ rất lớn cho xã hội.
  Lý do của C: E1 và E2 dẫn lời Luật sư Thơm khẳng định thời gian qua rất nhiều vụ việc sử dụng vũ lực, bạo hành đối với trẻ em đã gây sự phẫn nộ rất lớn cho xã hội, gần như trùng khớp mệnh đề. E3, E4 xác nhận thêm khía cạnh cưỡng ép (bé 3 tuổi nghi bị ép hút ma túy đá) …
- test-00438 NEI -> REFUTED | đủ Evidence | Thời gian tới, các bệnh truyền nhiễm nguy hiểm, mới nổi sẽ tiếp tục xuất hiện và lây lan nên bên cạnh việc xây dựng và ban hành kế hoạch phòng chống dịch bệnh năm 2023, Bộ y tế đề nghị mỗi hộ gia …
  Evidence: Thời gian tới, các bệnh truyền nhiễm nguy hiểm xuất hiện và lây lan Bộ Y tế đã xây dựng và ban hành kế hoạch phòng chống dịch bệnh năm 2023
  Lý do của C: Bằng chứng E1, E3, E4 xác nhận thời gian tới các bệnh truyền nhiễm nguy hiểm, mới nổi sẽ tiếp tục xuất hiện và lây lan, và Bộ Y tế đã xây dựng, ban hành kế hoạch phòng chống dịch bệnh năm 2023. Tuy nhiên, bằng chứng cho thấy Bộ Y tế đề nghị các địa phương xây …
- test-00682 REFUTED -> NEI | thiếu Evidence | Độ cao của Nepal không ảnh hưởng gì đến tuyển nữ Việt Nam trong suốt trận đấu.
  Evidence: Bên cạnh đó, do Nepal có độ cao so với mực nước biển cao hơn Việt Nam (độ cao trung bình hơn 3.000 m; Nepal sở hữu 8/14 ngọn núi cao nhất thế giới từ 8.000 m trở lên, đều thuộc dãy Himalaya, trong đó …
  Lý do của C: Bằng chứng chỉ đề cập địa điểm thi đấu tại Kathmandu, Nepal, tỉ số 5-1 và diễn biến trận đấu, không có thông tin nào về độ cao hay ảnh hưởng của độ cao đến tuyển nữ Việt Nam. Vì không có dữ liệu về yếu tố độ cao, không thể kết luận mệnh đề đúng hay sai.
- test-00260 NEI -> REFUTED | đủ Evidence | Bing đã tăng 8 lần trên toàn cầu sau khi tích hợp AI, trong khi lượt tải Google giảm 2% và đã vượt qua Google về thị phần kể từ khi tích hợp AI.
  Evidence: lượt tải Bing đã tăng 8 lần trên toàn cầu sau khi tích hợp AI, trong khi lượt tải Google giảm 2%.
  Lý do của C: Hai chi tiết đầu khớp với E1 (lượt tải Bing tăng 8 lần toàn cầu, lượt tải Google giảm 2%). Tuy nhiên chi tiết "đã vượt qua Google về thị phần" bị bác bỏ: E4 nêu Google chiếm thị phần trên 80% và E2 chỉ nói kỳ vọng Bing sẽ giành thị phần trong vài tháng tới, …
- test-01382 REFUTED -> NEI | đủ Evidence | Tổ chức cho các đoàn phóng viên trong nước khảo sát du lịch để viết bài và quay phim theo đề tài tự do để quảng bá du lịch Việt Nam, du lịch Bình Thuận và Năm Du lịch quốc gia 2023 ra nước ngoài …
  Evidence: Truyền thông, quảng bá du lịch Việt Nam, du lịch Bình Thuận và Năm Du lịch quốc gia 2023 trên các kênh truyền thông quốc tế và nền tảng mạng xã hội quốc tế; Tổ chức các đoàn phóng viên, báo chí quốc …
  Lý do của C: Bằng chứng E1/E4 xác nhận việc tổ chức đoàn phóng viên, báo chí trong nước khảo sát du lịch Bình Thuận để viết bài, phóng sự, quay phim. Tuy nhiên không có chi tiết nào nói các đoàn này hoạt động "theo đề tài tự do", cũng không nêu việc quảng bá ra nước ngoài …
