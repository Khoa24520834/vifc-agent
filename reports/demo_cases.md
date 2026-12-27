# Mệnh đề gợi ý cho demo (agent D, 1447 mệnh đề test)

Trên giao diện, gõ mã (vd test-00123) vào ô chọn mệnh đề mẫu. Đọc lại nội dung trước khi demo.

## Đúng, SUPPORTED: mọi chi tiết đều có bằng chứng
- **test-01082** (1 vòng, tự tin 1.00) Ở lượt hai giải giao hữu U23 Doha Cup 2023, Thầy trò HLV Philippe Troussier nhận thất bại 0-4 trước UAE.
  - SUPPORTED: Diễn ra ở lượt hai ['E1']
  - SUPPORTED: Giải giao hữu U23 Doha Cup 2023 ['E1']
  - SUPPORTED: Thầy trò HLV Philippe Troussier ['E1']
  - SUPPORTED: Nhận thất bại 0-4 trước UAE ['E1']
- **test-00671** (1 vòng, tự tin 1.00) Tường Anh đã quyết định chọn Wesleyan University trong số 9 trường đại học Mỹ chấp nhận trao học bổng để du học.
  - SUPPORTED: Tường Anh quyết định chọn Wesleyan University để du học ['E1']
  - SUPPORTED: Có 9 trường đại học Mỹ chấp nhận trao học bổng cho Tường Anh ['E1']
  - SUPPORTED: Wesleyan University nằm trong số 9 trường đại học Mỹ đó ['E1']
- **test-00072** (1 vòng, tự tin 1.00) Công trình cầu Nam Lý trên đường Đỗ Xuân Hợp, TP Thủ Đức dài 750 m, trong đó phần cầu dài 450 m, rộng 20 m; còn lại là đường dẫn rộng 30-37 m.
  - SUPPORTED: Cầu Nam Lý ['E1']
  - SUPPORTED: Trên đường Đỗ Xuân Hợp, TP Thủ Đức ['E1']
  - SUPPORTED: Công trình dài 750 m ['E1']
  - SUPPORTED: Phần cầu dài 450 m, rộng 20 m ['E1']
  - SUPPORTED: Phần còn lại là đường dẫn rộng 30-37 m ['E1']

## Đúng, REFUTED: chỉ ra chi tiết bị sửa
- **test-01135** (1 vòng, tự tin 0.99) TGG tăng tới 27,55% giá trị chỉ trong gần 4 phiên giao dịch trong đó có 3 phiên tăng trần.
  - CONTRADICTED: TGG tăng tới 27,55% giá trị ['E1', 'E2']
  - SUPPORTED: Trong gần 4 phiên giao dịch ['E1', 'E2']
  - SUPPORTED: Trong đó có 3 phiên tăng trần ['E1']
- **test-00847** (1 vòng, tự tin 0.99) Với pha lập công của Ahmed Fawzi Abdulla, U23 UAE đã vượt qua U23 Qatar 2 - 0 ở trận ra quân.
  - SUPPORTED: Ahmed Fawzi Abdulla có pha lập công ['E1', 'E2']
  - SUPPORTED: U23 UAE vượt qua U23 Qatar ['E1', 'E2', 'E3']
  - SUPPORTED: Ở trận ra quân ['E1', 'E2', 'E3']
  - CONTRADICTED: Tỷ số là 2 - 0 ['E1', 'E2', 'E3']
- **test-01031** (1 vòng, tự tin 0.99) Hàng thủ U23 Việt Nam một lần nữa bị U23 UAE xé toang ở phút 70 nhưng số 16 Fawzi sút ra ngoài trước khung thành trống.
  - SUPPORTED: Hàng thủ U23 Việt Nam một lần nữa bị U23 UAE xé toang ['E1']
  - CONTRADICTED: Tình huống diễn ra ở phút 70 ['E1']
  - SUPPORTED: Số 16 Fawzi sút ra ngoài trước khung thành trống ['E1']

## Đúng, NEI: agent đọc cả bài mà vẫn thiếu
- **test-01132** (2 vòng, tự tin 0.97) Giá xăng RON 95-III tăng 490 đồng/lít, lên mức 23.810 đồng/lít, kém khoảng 6.000 đồng/lít so với lúc đỉnh điểm của giá xăng.
  - SUPPORTED: Giá xăng RON 95-III tăng 490 đồng/lít ['E1', 'E2', 'E3']
  - SUPPORTED: Giá xăng RON 95-III lên mức 23.810 đồng/lít ['E1', 'E2', 'E3']
  - NOT_MENTIONED: Giá xăng RON 95-III kém khoảng 6.000 đồng/lít so với lúc đỉnh điểm của giá xăng
- **test-00330** (2 vòng, tự tin 0.97) Rất nhiều fan đã hét vào các tuyển thủ lẫn huấn luyện viên Jankovic ngay sau trận đấu đồng thời yêu cầu ông Jankovic 70 tuổi từ chức.
  - SUPPORTED: Rất nhiều fan đã hét vào các tuyển thủ và huấn luyện viên Jankovic ['E1']
  - SUPPORTED: Việc hét diễn ra ngay sau trận đấu ['E1']
  - SUPPORTED: Các fan đồng thời yêu cầu ông Jankovic từ chức ['E1', 'E2']
  - NOT_MENTIONED: Ông Jankovic 70 tuổi
- **test-00248** (2 vòng, tự tin 0.97) Giải vô địch các Câu lạc bộ Muay Quốc gia năm 2023 có sự tham dự của 340 vận động viên, trong đó số vận động viên nam nhiều hơn số vận động viên nữ.
  - SUPPORTED: Giải vô địch các Câu lạc bộ Muay Quốc gia năm 2023 được tổ chức/khai mạc ['E1']
  - SUPPORTED: Có 340 vận động viên tham dự giải ['E1']
  - NOT_MENTIONED: Số vận động viên nam nhiều hơn số vận động viên nữ

## Đúng, REFUTED nhờ đi thêm một vòng
- **test-00462** (2 vòng, tự tin 0.98) Đã có vắc-xin và thuốc chữa vi-rút Marburg.
  - CONTRADICTED: Đã có vắc-xin phòng vi-rút Marburg ['E1', 'E2']
  - CONTRADICTED: Đã có thuốc chữa/điều trị đặc hiệu vi-rút Marburg ['E1', 'E2']
- **test-00079** (2 vòng, tự tin 0.98) NASA đã công bố bức hình tuyệt đẹp của WR 124 vào ngày 15/3, với hình ảnh ngôi sao này được bao quanh bởi mây khí bụi, là vật chất thoát ra từ ngôi sao già cỗi trong các vụ phóng hỗn loạn và ngẫu nhiên.
  - SUPPORTED: NASA đã công bố bức hình tuyệt đẹp của WR 124 ['E1']
  - CONTRADICTED: Thời điểm công bố là ngày 15/3 ['E1']
  - SUPPORTED: WR 124 trong hình được bao quanh bởi mây khí bụi ['E1']
  - SUPPORTED: Mây khí bụi là vật chất thoát ra từ ngôi sao già cỗi ['E1', 'E2']
  - SUPPORTED: Vật chất thoát ra trong các vụ phóng hỗn loạn và ngẫu nhiên ['E1', 'E2']
- **test-00408** (2 vòng, tự tin 0.97) Em đang học lớp 10 và bị hạ một bậc hạnh kiểm.
  - CONTRADICTED: Em đang học lớp 10 ['E1']
  - SUPPORTED: Em bị hạ một bậc hạnh kiểm ['E1', 'E2']

## SAI, NEI → REFUTED: dùng để nói về hạn chế
- **test-01370** (2 vòng, tự tin 0.97) Trong các phương thức xét tuyển thì chỉ tiêu cho đánh giá năng lực là nhiều nhất, hơn 40% tổng chỉ tiêu tuyển sinh của trường.
  - CONTRADICTED: Chỉ tiêu cho phương thức đánh giá năng lực là nhiều nhất trong các phương thức xét tuyển ['E1', 'E3']
  - CONTRADICTED: Chỉ tiêu đánh giá năng lực chiếm hơn 40% tổng chỉ tiêu tuyển sinh ['E1', 'E3']
- **test-01372** (2 vòng, tự tin 0.95) UBND TP Cà Mau đã xử phạt ông Tập 22,5 triệu đồng, đồng thời căn biệt thự cũng bị cưỡng chế và cấm xây dựng trong 2 tháng.
  - SUPPORTED: UBND TP Cà Mau xử phạt ông Tập 22,5 triệu đồng ['E1']
  - CONTRADICTED: Căn biệt thự bị cưỡng chế (đã thực hiện) ['E1', 'E2']
  - NOT_MENTIONED: Căn biệt thự bị cấm xây dựng trong 2 tháng
- **test-00819** (1 vòng, tự tin 0.95) Số lượng các cuộc tấn công hàng ngày của Nga vào Bakhmut đã tăng đều đặn trong bốn tuần qua sau khi đã giảm liên tục từ đầu tháng 3.
  - CONTRADICTED: Số vụ tấn công hàng ngày của Nga vào Bakhmut tăng đều đặn trong bốn tuần qua ['E1', 'E2']
  - SUPPORTED: Số vụ tấn công trước đó đã giảm liên tục từ đầu tháng 3 ['E1', 'E2']
  - CONTRADICTED: Việc giảm kéo dài bốn tuần liên tiếp kể từ đầu tháng 3 (thay vì giảm rồi tăng) ['E1', 'E2']
