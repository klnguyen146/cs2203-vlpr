# CS2203-VLPR — Script thuyết trình slide 01–09

**Người nói:** A (slide 01–09), tổng 7:45. Sau slide 09 chuyển người cho B.
**Nguồn:** `CS2203_VLPR_HANDOFF_PRESENTERS_V2.md` và nội dung thực tế của file `Phát hiện Biển số xe Việt Nam với YOLO26.pptx`.
**Cách dùng:**
- Phần **Nói** đã được viết lại theo **văn nói tự nhiên**, chia câu ngắn theo nhịp thở, in đậm các từ khóa để bạn chỉ cần **nhớ ý chính (3 ý/slide)** là nói trôi chảy mà không cần học thuộc lòng từng chữ.
- Phần **Chuyển** là câu nối mượt sang slide kế.
- Phần **Lưu ý** là các ranh giới kỹ thuật để tránh nói hớ khi trình bày hoặc trả lời câu hỏi.

| # | Slide | Thời lượng | Mốc kết thúc |
|---|---|---:|---:|
| 01 | Title | 0:30 | 0:30 |
| 02 | Lý do thực hiện & Thách thức | 0:45 | 1:15 |
| 03 | Phát biểu bài toán & Phạm vi | 1:15 | 2:30 |
| 04 | Nghiên cứu liên quan & Hướng tiếp cận | 1:00 | 3:30 |
| 05 | Quy trình hệ thống End-to-End | 0:45 | 4:15 |
| 06 | Thu thập dữ liệu | 0:45 | 5:00 |
| 07 | Quy trình gán nhãn | 1:15 | 6:15 |
| 08 | Xử lý dữ liệu & Kiểm soát chất lượng | 0:45 | 7:00 |
| 09 | Thống kê bộ dữ liệu V3 | 0:45 | 7:45 |

---

## 01 — Title (0:30)

**Trên slide:** tiêu đề "Phát hiện Biển số xe Việt Nam với YOLO26", tên hai thành viên, GVHD, ngày.

**Nói:**
> Em chào thầy và các bạn. Hôm nay nhóm em — gồm Khánh Linh và Anh Khoa — xin trình bày đề tài **Phát hiện biển số xe Việt Nam với YOLO26**.
> Mục tiêu của nhóm là xây dựng một mô hình phát hiện biển số từ camera giao thông tại Việt Nam, đặc biệt là trong các cảnh **đông xe** và **biển số ở xa, kích thước rất nhỏ**.
> Bài báo cáo hôm nay sẽ đi trọn vẹn từ khâu nhóm tự làm dữ liệu, huấn luyện, đánh giá mô hình, cho đến tích hợp vào ứng dụng thực tế.

**Chuyển:** "Trước tiên, tại sao nhóm lại chọn bài toán này?"

---

## 02 — Lý do thực hiện & Thách thức (0:45)

**Trên slide:** tiêu đề "Thách thức Nhận diện trong Giao thông Đô thị"; ảnh ngã tư đông xe máy/ô tô kèm 3 ảnh crop phóng to; ba thẻ thách thức: *Góc nhìn rộng* (biển số chiếm dưới 1% diện tích khung hình), *Biển số siêu nhỏ & góc xiên* (độ phân giải điểm ảnh thấp ở khoảng cách xa), *Mật độ phương tiện dày* (xe máy và ô tô đan xen gây che khuất); dòng cam "Sai sót ở bước phát hiện sẽ lan truyền trực tiếp sang bước đọc ký tự". Slide **không** có dải ứng dụng -- phần ứng dụng chỉ nói miệng.

**Nói:**
> Phát hiện biển số xe là bài toán **vẫn đang được nghiên cứu và triển khai** cho đến ngày nay, vì nó là đầu vào của rất nhiều ứng dụng như **giám sát đô thị, an ninh, quản lý giao thông**.
> Trong một hệ thống nhận dạng biển số, bước phát hiện quyết định tất cả: bỏ sót biển thì bước sau không có gì để đọc, khoanh sai thì bước đọc chữ bị nhiễu. **Vì vậy nhóm chọn bài toán này.**
> Nhóm đặt bài toán vào **bối cảnh giao thông Việt Nam**, nơi có ba khó khăn:
> - **Camera góc rộng**, bao quát cả mặt đường nên biển số chỉ chiếm một phần cực kỳ nhỏ trên ảnh.
> - Biển ở xa **mờ, ít điểm ảnh, lại bị nghiêng xiên**.
> - **Xe máy, ô tô rất dày**, che khuất lẫn nhau.
> Từ bối cảnh này, nhóm phát biểu chính xác đầu vào và đầu ra của bài toán.

**Chuyển:** "Em xin phát biểu bài toán một cách hình thức ở slide tiếp theo."

**Lưu ý:**
- Mạch nói: bài toán còn đang được làm → ứng dụng → nhóm chọn → bối cảnh Việt Nam → sang phát biểu bài toán.
- Chỉ nói các điều kiện có ảnh thật trong slide; không ngụ ý đã benchmark ban đêm/mưa hoặc OCR.
- Slide ghi "biển số chiếm dưới 1% diện tích khung hình": **chưa có thống kê diện tích** trong tài liệu, khi nói dùng cụm "một phần cực kỳ nhỏ". Không nói "đang được làm nhiều nhất" hay so sánh mức độ phổ biến nếu không có nguồn.

---

## 03 — Phát biểu bài toán & Phạm vi (1:15)

**Trên slide:** tiêu đề "Phạm vi: Phát hiện Vị trí Biển số"; trái -- **một** ảnh ngã tư có các hộp biển số màu xanh lá; phải -- hai khối công thức: **Input** $I \in \mathbb{R}^{H\times W\times 3} \to f_\theta(I) = \{(b_i, c_i)\}_{i=1}^{N}$ và **Output** $b_i = (x_1, y_1, x_2, y_2),\ c_i \in [0,1]$; dòng "1 lớp đối tượng · Hộp bao trục · Số lượng N biến thiên"; dải dưới: Thu thập video/ảnh → **PHÁT HIỆN BIỂN SỐ (PHẠM VI ĐỀ TÀI)** → Nắn thẳng / phát hiện ký tự (Hướng mở rộng).

Slide **không** có dòng ngưỡng $c_i \ge \tau$ -- phần ngưỡng chỉ nói miệng.

**Nói:**
> Từ bối cảnh giao thông Việt Nam, em phát biểu bài toán dưới dạng toán học như sau.
> **Đầu vào** là một ảnh màu I, tức là một tensor kích thước cao H, rộng W, ba kênh màu, chụp từ camera giao thông.
> Nhóm cần tìm một **hàm f tham số theta**, nhận ảnh I và trả về **một tập gồm N cặp (b, c)**. Trong đó b là **hộp chữ nhật thẳng** bao quanh một biển số, xác định bởi bốn tọa độ x1, y1, x2, y2; còn c là **độ tin cậy**, nằm từ 0 đến 1.
> Chỉ có **một lớp đối tượng** là biển số. Số biển N **thay đổi theo từng ảnh**, có thể bằng không hoặc lên đến hàng chục. Khi suy luận, ta chỉ giữ những hộp có độ tin cậy lớn hơn hoặc bằng một **ngưỡng tau**.
> **Mục tiêu** là định vị đầy đủ và chính xác, hạn chế ba loại lỗi: **bỏ sót, khoanh nhầm vật khác, và một biển bị khoanh nhiều hộp**. Mỗi biển thật cần đúng một hộp, và nếu chắc chắn là biển thật thì nhóm vẫn gán nhãn dù biển rất nhỏ.
> Về **phạm vi**, nhóm chỉ làm bước phát hiện vị trí biển; nắn thẳng và đọc ký tự là hướng mở rộng.

**Chuyển:** "Vậy hướng đi này của nhóm có gì khác so với các nghiên cứu trước đây?"

**Lưu ý:**
- Chỉ vào ảnh bên trái khi nói "đầu vào", chỉ vào khối Input/Output khi nói hàm f và hộp b; đừng đọc từng ký hiệu LaTeX, chỉ nói bằng lời như trên.
- Ảnh trái chỉ là **một** ảnh có hộp xanh, không phải cặp Input/Output. Nếu hộp xanh là nhãn GT chứ không phải dự đoán của mô hình, nói rõ "đây là ví dụ hộp nhãn".
- Không nhắc kết quả nhận dạng chuỗi ký tự (OCR).
- Ngưỡng τ ở đây là tham số suy luận; giá trị cụ thể (0,1) sẽ nói ở phần B, không nêu ở slide này.

---

## 04 — Nghiên cứu liên quan & Hướng tiếp cận (1:00)

**Trên slide:** hàng trên -- ba thẻ công trình, mỗi thẻ có dòng xanh nói vai trò với đề tài:
- *SAHI (2022)* -- Akyon et al. -- "Chia ảnh để hỗ trợ phát hiện vật thể nhỏ" → **Cơ sở cho Tiling**.
- *YOLOv8n (2025)* -- Zhu et al. -- "Phát hiện biển số trong môi trường giám sát phức tạp" → **Cơ sở bài toán**.
- *YOLO26 (2026)* -- Jocher et al. -- "STAL, NMS-Free và tối ưu hiệu năng" → **Cơ sở chọn mô hình**.

Hàng dưới -- khối tối *Hướng tiếp cận của nhóm* gồm 4 ô: *Giao thông góc rộng Việt Nam*, *Gán nhãn tự động có kiểm duyệt*, *YOLO26 độ phân giải cao*, *Đánh giá theo kích thước*. Slide **không** có chân trang trích dẫn.

**Nói:**
> Ở phần nghiên cứu liên quan, nhóm chọn ba công trình, mỗi công trình đóng **một vai trò** cho đề tài -- như dòng chữ xanh dưới mỗi thẻ.
> - Đầu tiên là **SAHI** của Akyon và cộng sự năm 2022: ý tưởng **chia ảnh lớn thành nhiều mảnh** rồi phát hiện trên từng mảnh để không bỏ sót vật thể nhỏ. Trong đề tài này nhóm **chưa áp dụng** SAHI, nhưng đây là **cơ sở cho hướng tiling** mà em sẽ nhắc lại ở phần kết luận.
> - Thứ hai là nghiên cứu của **Zhu và cộng sự năm 2025**, dùng **YOLOv8n** để phát hiện biển số trong **môi trường giám sát phức tạp** -- cho thấy bài toán phát hiện biển số từ camera giám sát vẫn đang được nghiên cứu, và đó là **cơ sở bài toán** của nhóm.
> - Thứ ba là **YOLO26** của Ultralytics, với **STAL** hỗ trợ vật thể nhỏ và cơ chế **NMS-free** -- đây là **cơ sở chọn mô hình**, bạn Khoa sẽ nói kỹ ở slide 10.
>
> Từ ba nền tảng đó, nhóm **không tạo ra một kiến trúc mạng mới**, mà tập trung **áp dụng YOLO26 cho giao thông góc rộng tại Việt Nam** -- ô đầu tiên trong khối bên dưới. Ba ô còn lại là 3 yếu tố thực thi:
> - Một là **gán nhãn tự động có con người kiểm duyệt**, để làm dữ liệu nhanh mà vẫn chuẩn.
> - Hai là huấn luyện YOLO26 ở **độ phân giải cao** để giữ lại biển nhỏ.
> - Và ba là **đánh giá theo kích thước** biển số, thay vì chỉ một con số trung bình.

**Chuyển:** "Để hiện thực hóa hướng đi này, nhóm đã thiết kế một quy trình khép kín gồm 9 bước."

**Lưu ý:**
- **SAHI/tiling chưa được thực hiện** -- luôn nói là "cơ sở cho hướng phát triển", không ngụ ý đã thử. Khớp với slide 18 (*kỹ thuật chia mảnh (tiling)* ở phần hướng phát triển).
- **Không so mAP với Zhu et al.** -- khác bộ dữ liệu, khác mô hình (YOLOv8n).
- Không nói các công trình kia "không xử lý biển nhỏ" hay "chưa có human-in-the-loop".
- Đóng góp là triển khai/dữ liệu, không phải novelty kiến trúc; STAL/NMS-free là đặc trưng có sẵn của YOLO26.
- **Nguồn (đã có trong `paper/refs.bib`):**
  - SAHI -- Akyon, Altinuc, Temizel, *Slicing Aided Hyper Inference and Fine-Tuning for Small Object Detection*, **ICIP 2022**, tr. 966–970.
  - Zhu et al. -- Zhu, He, Jin, Han, Jiang, *License Plate Detection Based on Improved YOLOv8n Network*, tạp chí **Electronics** (MDPI) 14(10):2065, **2025**. Họ sửa C2f, SPPF, đầu phát hiện và thay CIoU bằng WIoU; dữ liệu giám sát tự xây dựng (mAP@0.5 90,9% → 94,4% trên dữ liệu **của họ** -- không so với số của nhóm).
  - YOLO26 -- trong paper trích *Sapkota et al., 2025 (arXiv:2509.25164)* và *Ultralytics (Jocher & Qiu)*. Thẻ trên slide ghi "Jocher et al. (2026)" -- nếu bị hỏi, nói YOLO26 do Ultralytics phát hành, không có bài báo chính thức; paper dẫn báo cáo phân tích của Sapkota et al.
- Nếu bị hỏi về Laroca / WPOD-NET / CCPD (có trong paper): Laroca -- chuỗi YOLO xe → biển → ký tự; WPOD-NET -- định vị và nắn phẳng biển nghiêng; CCPD -- bộ dữ liệu lớn, chủ yếu ảnh biển cự ly gần ở bãi đỗ.

---

## 05 — Quy trình hệ thống End-to-End (0:45)

**Trên slide:** sơ đồ 9 bước: 01 Thu thập dữ liệu → 02 Trích xuất khung hình → 03 Gán nhãn tự động sơ bộ → 04 Cải thiện bộ gán nhãn → 05 Duyệt nhãn và gán nhãn thủ công → 06 Chuẩn hóa & Chia tập → 07 Huấn luyện mô hình → 08 Đánh giá định lượng → 09 Tích hợp & Demo. Sơ đồ chạy hình chữ Z (hàng 1 trái → phải, hàng 2 phải → trái, hàng 3 trái → phải). Slide **không** vẽ mũi tên phản hồi từ 07 về 05.

**Nói:**
> Đây là bức tranh tổng thể 9 bước mà nhóm đã thực hiện, có thể chia làm 3 chặng dễ nhớ:
> - **Chặng đầu (từ bước 1 đến bước 5)** là thu thập video, cắt frame, dùng mô hình gán nhãn sơ bộ rồi con người kiểm duyệt lại để ra nhãn chuẩn.
> - **Chặng giữa (bước 6 đến bước 8)** là làm sạch, chia tập dữ liệu, rồi đưa vào huấn luyện và đánh giá. Sơ đồ vẽ thẳng một chiều cho dễ nhìn, nhưng thực tế có một vòng lặp: mô hình sau khi học xong lại được dùng để gợi ý nhãn cho các đợt dữ liệu tiếp theo -- em sẽ nói kỹ ở slide gán nhãn.
> - **Và chặng cuối (bước 9)** là đóng gói mô hình vào ứng dụng demo.
> Bây giờ em xin đi nhanh vào chặng đầu tiên: làm dữ liệu.

**Chuyển:** "Nguồn dữ liệu của nhóm lấy từ đâu?"

**Lưu ý:** không giải thích sâu ROI, ensemble, TTA, pilot CVAT hay benchmark từng phiên bản auto-labeler. Bước 04 là giai đoạn cải tiến công cụ, không phải bước chạy lại sau mỗi ảnh.

---

## 06 — Thu thập dữ liệu (0:45)

**Trên slide:** tiêu đề "Dữ liệu Hình ảnh Giao thông Đa nguồn"; ba thẻ có ảnh minh họa: *Video Camera Giao thông* (Nguồn dữ liệu chính -- ảnh ngã tư ban ngày), *Tập ảnh Công khai (roboflow)*: cph (1.581) · bienso (353) -- ảnh camera ban đêm, *Ảnh Bổ sung*: plate (59 ảnh) -- ảnh đường cao tốc.

**Nói:**
> Nguồn dữ liệu chính của nhóm là **các khung hình trích xuất từ video camera giao thông Việt Nam** ở nhiều góc quay và độ phân giải khác nhau.
> Ngoài ra, để mô hình học được đa dạng hơn, nhóm có bổ sung thêm hai tập ảnh công khai trên Roboflow là `cph` (hơn 1.500 ảnh) và `bienso` (353 ảnh), cộng với 59 ảnh `plate` do nhóm tự chụp.
> Có một nguyên tắc rất quan trọng ở đây: toàn bộ phần ảnh tĩnh bổ sung này **chỉ được đưa vào tập Train**. Còn tập Validation và Test thì hoàn toàn lấy từ các luồng camera giao thông, để đảm bảo kết quả đánh giá phản ánh đúng thực tế.

**Chuyển:** "Sau khi có hàng nghìn bức ảnh với rất nhiều xe, làm sao để gán nhãn hết mà không bị kiệt sức?"

**Lưu ý:**
- Theo paper (`method.tex`): `plate` (59 ảnh) **do nhóm tự chụp**; `cph` và `bienso` lấy từ Roboflow Universe, giấy phép **CC BY 4.0**; `bienso` là 353 ảnh **sau khi lọc trùng**.
- Ảnh minh họa thẻ Roboflow là cảnh ban đêm -- **không** suy ra là nhóm đã đánh giá riêng ban đêm.
- Không khẳng định dữ liệu video camera có giấy phép tái phân phối.

---

## 07 — Quy trình gán nhãn (1:15)

**Trên slide:** tiêu đề "Duyệt nhãn gán nhãn thủ công"; chuỗi (dạng chữ, không phải sơ đồ vòng) *Gán nhãn tự động ban đầu → Rà soát & chỉnh sửa → Gán nhãn thủ công → Nhãn chuẩn (GT) → Huấn luyện*; ba ô thao tác: *Xóa nhãn giả*, *Thêm nhãn sót*, *Chỉnh khung bao*; dòng xanh: quy tắc chuẩn -- một biển số vật lý tương ứng duy nhất một hộp nhãn; bên phải là screenshot Review Tool. Slide **không** vẽ mũi tên quay lại từ Huấn luyện -- vòng lặp chỉ nói miệng.

**Nói:**
> Nếu ngồi vẽ tay từng biển số trên hàng nghìn bức ảnh đông xe thì sẽ cực kỳ tốn thời gian. Vì vậy nhóm áp dụng quy trình **gán nhãn có mô hình hỗ trợ**, kết hợp với một công cụ **Review Tool** do nhóm tự xây dựng.
> Cách làm như sau:
> - Đầu tiên, công cụ tự động chạy để tạo ra các hộp nhãn nháp.
> - Tiếp theo, người gán nhãn mở Review Tool lên để duyệt từng ảnh với 3 thao tác: **xóa hộp báo sai, kéo lại hộp bị lệch, và vẽ bù những biển bị sót**. Bắt buộc phải quét mắt toàn bộ khung hình chứ không chỉ nhìn chỗ máy gợi ý.
> - Sau khi có một lượng nhãn chuẩn, nhóm đem đi huấn luyện mô hình, rồi lấy chính mô hình đó đưa ngược lại vào Review Tool để gợi ý chính xác hơn cho các lô ảnh sau.
> Nhờ vòng lặp này mà người gán nhãn đỡ phải vẽ từ con số 0, nhưng chất lượng cuối cùng vẫn là **nhãn chuẩn đã qua tay người kiểm chứng 100%**.

**Chuyển:** "Dù đã duyệt kỹ bằng tay, trước khi đưa vào huấn luyện, nhóm vẫn chạy thêm một bước kiểm soát chất lượng tự động."

**Lưu ý:**
- Gọi là *gán nhãn có mô hình hỗ trợ (model-assisted annotation)*, **không** gọi là Active Learning (vì không có cơ chế chọn mẫu theo độ bất định).
- Chưa có số liệu định lượng mức tiết kiệm thời gian hay số vòng lặp -- không nêu con số.
- Không khẳng định checkpoint gợi ý trong Review Tool chính là checkpoint YOLO26s cuối.

---

## 08 — Xử lý dữ liệu & Kiểm soát chất lượng (0:45)

**Trên slide:** tiêu đề "Khử Trùng lặp & Chia tập"; khối tối 6.715 → 6.617 ảnh (loại bỏ 98 ảnh trùng lặp và gần trùng lặp); bốn thẻ: 1. Kiểm tra hợp lệ (chuẩn hóa nhãn và tọa độ hộp bao); 2. Khử trùng lặp (kết hợp MD5, dHash và độ trùng IoU); 3. Phân chia tập (theo nhóm nguồn và video gốc); 4. Đóng gói phiên bản (lưu trữ manifest và mã kiểm tra). Phần khử trùng **cấp hộp** (xóa hộp vẽ đè, cảnh báo hộp chồng) không có trên slide -- chỉ nói miệng.

**Nói:**
> Ở khâu kiểm soát chất lượng, nhóm cho dữ liệu chạy qua 4 chốt chặn:
> - **Một là kiểm tra hợp lệ:** đảm bảo file ảnh và file nhãn khớp nhau, tọa độ hộp không bị tràn ra ngoài khung hình.
> - **Hai là khử trùng lặp:** ở cấp độ hộp, những hộp vẽ đè khít lên nhau sẽ bị loại bỏ; còn hai hộp chỉ chạm nhẹ thì hệ thống sẽ cảnh báo để người kiểm tra lại, vì ngoài đường hai xe đi sát nhau là chuyện bình thường. Ở cấp độ ảnh, nhóm kết hợp mã băm `MD5`, `dHash` và đối chiếu vị trí các hộp nhãn — cách này giúp loại được các frame video bị đứng hình, nhưng **không xóa nhầm** những ảnh có cùng góc camera tĩnh mà xe cộ bên trong đã di chuyển.
> - **Ba là chia tập theo nhóm nguồn và video gốc** để hạn chế tối đa rò rỉ dữ liệu giữa tập học và tập thi.
> - **Và bốn là đóng gói phiên bản** kèm mã kiểm tra để đảm bảo tính tái lập.
> Kết quả là từ 6.715 ảnh ban đầu, nhóm lọc bỏ 98 ảnh trùng, giữ lại **6.617 ảnh sạch**.

**Chuyển:** "Vậy bộ dữ liệu sạch cuối cùng của nhóm có quy mô và phân bổ như thế nào?"

**Chi tiết kỹ thuật dự phòng (khi bị hỏi, không cần đọc):** box trùng khít IoU ≥ 0,999 bị loại (46 box); cặp IoU ≥ 0,7 chỉ cảnh báo; frame trùng: trùng MD5, hoặc gần trùng khi thỏa cả ba -- dHash 256-bit Hamming ≤ 6, cùng cảnh quay, và bộ bbox khớp IoU ≥ 0,9. Ảnh nền (không có biển) chỉ gộp khi trùng MD5 vì không có hộp để đối chiếu.

**Lưu ý:**
- Không tuyên bố các scene độc lập tuyệt đối vì nguồn video hỗn hợp.
- IoU ở bước này là IoU khử trùng lặp, không phải IoU khi đánh giá hay NMS.

---

## 09 — Thống kê bộ dữ liệu V3 (0:45)

**Trên slide:** tiêu đề "Phân bổ Tập dữ liệu & Mật độ Biển số"; ba thẻ số lớn: 6.617 tổng số ảnh, 69.594 biển số được gán nhãn, 10,5 biển số/ảnh (tối đa 54); thanh ngang tỷ lệ Train 82,5% / Val 9,2% / Test 8,2%; bảng split bên dưới (không có dòng Tổng); chân trang "Tỷ lệ làm tròn từ 82,53%, 9,23% và 8,24%". Các ý *15,4 biển/ảnh ở Test* và *18 ảnh nền* **không có trên slide** -- chỉ nói miệng.

| Tập | Ảnh | Tỷ lệ | Hộp nhãn |
|---|---:|---:|---:|
| Train | 5.461 | 82,5% | 54.624 |
| Val | 611 | 9,2% | 6.570 |
| Test | 545 | 8,2% | 8.400 |
| Tổng | 6.617 | 100% | 69.594 |

**Nói:**
> Đây là chân dung bộ dữ liệu V3 hoàn chỉnh của nhóm: gồm **6.617 ảnh** với gần **70.000 biển số** được gán nhãn.
> Điểm đặc trưng nhất của bộ dữ liệu này là mật độ rất cao: trung bình một ảnh có **10,5 biển**, cá biệt có ảnh lên tới **54 biển số**. Riêng tập Test của nhóm trung bình hơn 15 biển một ảnh — tức là thử thách mô hình ở những cảnh đường rất đông.
> Dữ liệu được chia theo tỷ lệ khoảng **82% cho Train, 9% cho Val và 8% cho Test**, dùng chung xuyên suốt cho các thử nghiệm so sánh ở phần sau.
> Nhóm cũng xin nêu rõ một hạn chế của bộ dữ liệu hiện tại: đó là mới chỉ có **18 ảnh nền không có xe ở tập Train**, và chưa có ảnh nền ở tập Val và Test, nên chưa đánh giá riêng được tỷ lệ báo giả trên cảnh trống.

**Chuyển người sang B:** "Vậy với bộ dữ liệu đặc thù và đông xe như thế này, nhóm đã chọn mô hình và huấn luyện ra sao? Em xin mời bạn Khoa tiếp tục phần trình bày." *(đổi tên nếu bạn là Khoa chuyển cho Linh)*

**Lưu ý:**
- Tỷ lệ trên slide là làm tròn từ 82,53 / 9,23 / 8,24 %.
- Kiểm tra lại 15,4 biển/ảnh test = 8.400 / 545 ≈ 15,41 ✔; Val = 6.570 / 611 ≈ 10,8 (paper dùng 10,8 cho Val -- đừng nhầm với 10,5 là trung bình toàn bộ).
- Không nói "không có ảnh nền" mà phải nói rõ "18 ảnh nền ở tập Train, chưa có ở Val/Test".

---

## Mẹo tập & Cách nhẩm nhanh trước khi lên thuyết trình

Bạn không cần học thuộc lòng từng chữ, chỉ cần nhớ **công thức 3 ý** cho mỗi slide:
- **Slide 01 (Title):** Chào & Tên đề tài → Mục tiêu (giao thông VN, đông xe, biển nhỏ) → Lộ trình bài nói.
- **Slide 02 (Lý do & Thách thức):** Bài toán còn đang làm, ứng dụng giám sát đô thị/an ninh → Vì vậy nhóm chọn, đặt trong bối cảnh giao thông VN → 3 cái khó (camera góc rộng / biển xa, nhỏ, xiên / xe đông che khuất).
- **Slide 03 (Bài toán):** Input là ảnh I (H×W×3) → Hàm f_θ trả tập N cặp (hộp b, độ tin cậy c), 1 class, giữ nếu c ≥ τ → Mục tiêu tránh 3 lỗi (sót, sai, trùng) + phạm vi chỉ Detection, chưa OCR.
- **Slide 04 (Hướng tiếp cận):** 3 công trình = 3 vai trò (SAHI → cơ sở tiling, chưa làm / Zhu YOLOv8n → cơ sở bài toán / YOLO26 → cơ sở chọn mô hình) → Không đổi kiến trúc, áp dụng YOLO26 cho góc rộng VN → 3 yếu tố (máy gợi ý + người duyệt / độ phân giải cao / đo theo kích thước).
- **Slide 05 (Quy trình 9 bước):** Gom làm 3 chặng: Làm dữ liệu & gán nhãn (1–5) → Làm sạch, train, đánh giá (6–8; có vòng lặp gợi ý ngược về gán nhãn nhưng slide không vẽ) → Đóng gói app demo (9).
- **Slide 06 (Thu thập):** Nguồn chính từ video camera giao thông → Bổ sung ảnh tĩnh Roboflow (`cph`, `bienso`, CC BY 4.0) + `plate` nhóm tự chụp → Nguyên tắc: ảnh tĩnh bổ sung chỉ bỏ vào Train, Val/Test lấy từ camera.
- **Slide 07 (Gán nhãn):** Máy gán nháp trước → Người duyệt trên Review Tool (xóa sai, sửa lệch, vẽ bù sót) → Train xong lấy model gợi ý ngược lại cho lô sau (nhanh mà chuẩn 100%).
- **Slide 08 (Làm sạch):** 4 chốt chặn: Hợp lệ file/tọa độ → Khử trùng hộp & ảnh (kết hợp hash + bbox để không xóa nhầm camera tĩnh có xe chạy) → Chia tập theo nguồn video → Đóng gói (lọc 98 ảnh, còn 6.617 ảnh).
- **Slide 09 (Thống kê V3):** 6.617 ảnh & ~70.000 biển → Mật độ cực dày (TB 10,5 biển/ảnh, max 54, tập Test ~15,4) → Tỷ lệ 82/9/8 & hạn chế thẳng thắn (18 ảnh nền ở Train, 0 ở Val/Test).
