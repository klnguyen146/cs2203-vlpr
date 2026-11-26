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

**Trên slide:** ảnh camera giao thông góc rộng; ba thách thức: *Góc nhìn rộng*, *Biển số siêu nhỏ & góc xiên*, *Mật độ phương tiện dày*; câu "Sai sót ở bước phát hiện sẽ lan truyền sang bước đọc ký tự". (Nếu còn chỗ, thêm một dải nhỏ ứng dụng: giám sát đô thị, an ninh, giao thông, cổng/bãi đỗ.)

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

**Trên slide:** cặp ảnh Input / Output; khối công thức (xem dưới); chuỗi ALPR: Thu thập video/ảnh → **Phát hiện vị trí biển số (phạm vi đề tài)** → Nắn thẳng / phát hiện ký tự (hướng mở rộng).

Công thức cần có trên slide (nếu slide chưa có, thêm vào):
- Đầu vào: $I \in \mathbb{R}^{H\times W\times 3}$ (ảnh RGB từ camera giao thông)
- Mô hình: $f_\theta(I) = \{(b_i, c_i)\}_{i=1}^{N}$, với $b_i = (x_1, y_1, x_2, y_2)$ và $c_i \in [0,1]$
- Giữ lại dự đoán nếu $c_i \ge \tau$; $N$ thay đổi theo ảnh, có thể bằng 0; chỉ một lớp `plate`.

**Nói:**
> Từ bối cảnh giao thông Việt Nam, em phát biểu bài toán dưới dạng toán học như sau.
> **Đầu vào** là một ảnh màu I, tức là một tensor kích thước cao H, rộng W, ba kênh màu, chụp từ camera giao thông.
> Nhóm cần tìm một **hàm f tham số theta**, nhận ảnh I và trả về **một tập gồm N cặp (b, c)**. Trong đó b là **hộp chữ nhật thẳng** bao quanh một biển số, xác định bởi bốn tọa độ x1, y1, x2, y2; còn c là **độ tin cậy**, nằm từ 0 đến 1.
> Chỉ có **một lớp đối tượng** là biển số. Số biển N **thay đổi theo từng ảnh**, có thể bằng không hoặc lên đến hàng chục. Khi suy luận, ta chỉ giữ những hộp có độ tin cậy lớn hơn hoặc bằng một **ngưỡng tau**.
> **Mục tiêu** là định vị đầy đủ và chính xác, hạn chế ba loại lỗi: **bỏ sót, khoanh nhầm vật khác, và một biển bị khoanh nhiều hộp**. Mỗi biển thật cần đúng một hộp, và nếu chắc chắn là biển thật thì nhóm vẫn gán nhãn dù biển rất nhỏ.
> Về **phạm vi**, nhóm chỉ làm bước phát hiện vị trí biển; nắn thẳng và đọc ký tự là hướng mở rộng.

**Chuyển:** "Vậy hướng đi này của nhóm có gì khác so với các nghiên cứu trước đây?"

**Lưu ý:**
- Chỉ tay vào hình Input / Output khi nói "đầu vào", chỉ vào khối công thức khi nói hàm f; đừng đọc từng ký hiệu LaTeX, chỉ nói bằng lời như trên.
- Nếu ảnh output trên slide là GT minh họa chứ không phải dự đoán thật, nói rõ.
- Không nhắc kết quả nhận dạng chuỗi ký tự (OCR).
- Ngưỡng τ ở đây là tham số suy luận; giá trị cụ thể (0,1) sẽ nói ở phần B, không nêu ở slide này.

---

## 04 — Nghiên cứu liên quan & Hướng tiếp cận (1:00)

**Trên slide:** trái — ba công trình: Laroca et al. (IJCNN 2018), WPOD-NET (Silva & Jung, ECCV 2018), CCPD (Xu et al., ECCV 2018). Phải — hướng tiếp cận của nhóm: *Giao thông góc rộng Việt Nam → Gán nhãn tự động có kiểm duyệt → YOLO26 độ phân giải cao → Đánh giá theo kích thước*.

**Nói:**
> Điểm qua các nghiên cứu nổi bật bên phía tay trái: nhóm của Laroca dùng chuỗi YOLO nhiều tầng từ tìm xe, tìm biển đến đọc chữ; WPOD-NET thì mạnh về nắn biển bị nghiêng; còn CCPD là bộ dữ liệu rất lớn nhưng đa số lại là ảnh chụp biển ở cự ly gần.
> Trong đề tài này, nhóm **không tạo ra một kiến trúc mạng mới**, mà tập trung **tối ưu YOLO26 cho đặc thù giao thông góc rộng tại Việt Nam**.
> Điểm khác biệt nằm ở 3 yếu tố thực thi:
> - Một là **tự xây dựng bộ dữ liệu** sát với thực tế đường phố Việt Nam.
> - Hai là kết hợp **mô hình gán nhãn tự động với bước con người kiểm duyệt** để làm dữ liệu nhanh mà vẫn chuẩn.
> - Và ba là huấn luyện ở **độ phân giải cao**, đánh giá chi tiết khả năng bắt biển theo từng nhóm kích thước nhỏ, vừa và lớn.

**Chuyển:** "Để hiện thực hóa hướng đi này, nhóm đã thiết kế một quy trình khép kín gồm 9 bước."

**Lưu ý:**
- Không nói các công trình kia "không xử lý biển nhỏ" hay "chưa có human-in-the-loop".
- Không so mAP giữa các dataset khác nhau.
- Đóng góp là triển khai/dữ liệu, không phải novelty kiến trúc.

---

## 05 — Quy trình hệ thống End-to-End (0:45)

**Trên slide:** sơ đồ 9 bước: 01 Thu thập dữ liệu → 02 Trích xuất khung hình → 03 Gán nhãn tự động sơ bộ → 04 Cải thiện bộ gán nhãn → 05 Duyệt nhãn và gán nhãn thủ công → 06 Chuẩn hóa & Chia tập → 07 Huấn luyện mô hình → 08 Đánh giá định lượng → 09 Tích hợp & Demo; mũi tên phản hồi từ 07 về 05.

**Nói:**
> Đây là bức tranh tổng thể 9 bước mà nhóm đã thực hiện, có thể chia làm 3 chặng dễ nhớ:
> - **Chặng đầu (từ bước 1 đến bước 5)** là thu thập video, cắt frame, dùng mô hình gán nhãn sơ bộ rồi con người kiểm duyệt lại để ra nhãn chuẩn.
> - **Chặng giữa (bước 6 đến bước 8)** là làm sạch, chia tập dữ liệu, rồi đưa vào huấn luyện và đánh giá. Điểm hay ở đây là mũi tên vòng ngược từ bước 7 về bước 5: mô hình sau khi học xong lại được dùng để gợi ý nhãn cho các đợt dữ liệu tiếp theo.
> - **Và chặng cuối (bước 9)** là đóng gói mô hình vào ứng dụng demo.
> Bây giờ em xin đi nhanh vào chặng đầu tiên: làm dữ liệu.

**Chuyển:** "Nguồn dữ liệu của nhóm lấy từ đâu?"

**Lưu ý:** không giải thích sâu ROI, ensemble, TTA, pilot CVAT hay benchmark từng phiên bản auto-labeler. Bước 04 là giai đoạn cải tiến công cụ, không phải bước chạy lại sau mỗi ảnh.

---

## 06 — Thu thập dữ liệu (0:45)

**Trên slide:** *Video camera giao thông* (nguồn dữ liệu chính); *Tập ảnh công khai (Roboflow)*: cph (1.581), bienso (353); *Ảnh bổ sung*: plate (59 ảnh).

**Nói:**
> Nguồn dữ liệu chính của nhóm là **các khung hình trích xuất từ video camera giao thông Việt Nam** ở nhiều góc quay và độ phân giải khác nhau.
> Ngoài ra, để mô hình học được đa dạng hơn, nhóm có bổ sung thêm hai tập ảnh công khai trên Roboflow là `cph` (hơn 1.500 ảnh) và `bienso` (353 ảnh), cộng với 59 ảnh bổ sung.
> Có một nguyên tắc rất quan trọng ở đây: toàn bộ phần ảnh tĩnh bổ sung này **chỉ được đưa vào tập Train**. Còn tập Validation và Test thì hoàn toàn lấy từ các luồng camera giao thông, để đảm bảo kết quả đánh giá phản ánh đúng thực tế.

**Chuyển:** "Sau khi có hàng nghìn bức ảnh với rất nhiều xe, làm sao để gán nhãn hết mà không bị kiệt sức?"

**Lưu ý:**
- Nguồn `plate` (59 ảnh): gọi trung tính là "ảnh bổ sung" như trên slide, **không** tự khẳng định là tự chụp hay công khai.
- Không khẳng định mọi dữ liệu đều công khai hay có giấy phép tái phân phối.

---

## 07 — Quy trình gán nhãn (1:15)

**Trên slide:** vòng lặp *Gán nhãn tự động ban đầu → Rà soát & chỉnh sửa → Gán nhãn thủ công → Nhãn chuẩn (GT) → Huấn luyện*; ba thao tác của Review Tool: *Xóa nhãn giả*, *Thêm nhãn sót*, *Chỉnh khung bao*; quy tắc chuẩn: một biển số vật lý tương ứng duy nhất một hộp nhãn; screenshot công cụ.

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

**Trên slide:** 6.715 → 6.617 ảnh (loại 98 ảnh trùng lặp và gần trùng lặp); bốn bước: 1. Kiểm tra hợp lệ; 2. Khử trùng lặp (MD5, dHash, IoU); 3. Phân chia tập (theo nhóm nguồn và video gốc); 4. Đóng gói phiên bản (manifest, checksum).

**Nói:**
> Ở khâu kiểm soát chất lượng, nhóm cho dữ liệu chạy qua 4 chốt chặn:
> - **Một là kiểm tra hợp lệ:** đảm bảo file ảnh và file nhãn khớp nhau, tọa độ hộp không bị tràn ra ngoài khung hình.
> - **Hai là khử trùng lặp:** ở cấp độ hộp, những hộp vẽ đè khít lên nhau sẽ bị loại bỏ; còn hai hộp chỉ chạm nhẹ thì hệ thống sẽ cảnh báo để người kiểm tra lại, vì ngoài đường hai xe đi sát nhau là chuyện bình thường. Ở cấp độ ảnh, nhóm kết hợp mã băm `MD5`, `dHash` và đối chiếu vị trí các hộp nhãn — cách này giúp loại được các frame video bị đứng hình, nhưng **không xóa nhầm** những ảnh có cùng góc camera tĩnh mà xe cộ bên trong đã di chuyển.
> - **Ba là chia tập theo nhóm nguồn và video gốc** để hạn chế tối đa rò rỉ dữ liệu giữa tập học và tập thi.
> - **Và bốn là đóng gói phiên bản** kèm mã kiểm tra để đảm bảo tính tái lập.
> Kết quả là từ 6.715 ảnh ban đầu, nhóm lọc bỏ 98 ảnh trùng, giữ lại **6.617 ảnh sạch**.

**Chuyển:** "Vậy bộ dữ liệu sạch cuối cùng của nhóm có quy mô và phân bổ như thế nào?"

**Chi tiết kỹ thuật dự phòng (khi bị hỏi, không cần đọc):** box trùng khít IoU ≥ 0,999 bị loại (46 box); cặp IoU ≥ 0,7 chỉ cảnh báo; frame trùng: dHash 256-bit, khoảng cách Hamming ≤ 6, cùng nhóm nguồn và bộ bbox khớp IoU ≥ 0,9.

**Lưu ý:**
- Không tuyên bố các scene độc lập tuyệt đối vì nguồn video hỗn hợp.
- IoU ở bước này là IoU khử trùng lặp, không phải IoU khi đánh giá hay NMS.

---

## 09 — Thống kê bộ dữ liệu V3 (0:45)

**Trên slide:** bảng split; biểu đồ phân bổ; 6.617 ảnh, 69.594 biển số được gán nhãn, 10,5 biển/ảnh (tối đa 54).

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
- Kiểm tra lại 15,4 biển/ảnh test = 8.400 / 545 ≈ 15,41. ✔
- Không nói "không có ảnh nền" mà phải nói rõ "18 ảnh nền ở tập Train, chưa có ở Val/Test".

---

## Mẹo tập & Cách nhẩm nhanh trước khi lên thuyết trình

Bạn không cần học thuộc lòng từng chữ, chỉ cần nhớ **công thức 3 ý** cho mỗi slide:
- **Slide 01 (Title):** Chào & Tên đề tài → Mục tiêu (giao thông VN, đông xe, biển nhỏ) → Lộ trình bài nói.
- **Slide 02 (Lý do & Thách thức):** Bài toán còn đang làm, ứng dụng giám sát đô thị/an ninh → Vì vậy nhóm chọn, đặt trong bối cảnh giao thông VN → 3 cái khó (camera góc rộng / biển xa, nhỏ, xiên / xe đông che khuất).
- **Slide 03 (Bài toán):** Input là ảnh I (H×W×3) → Hàm f_θ trả tập N cặp (hộp b, độ tin cậy c), 1 class, giữ nếu c ≥ τ → Mục tiêu tránh 3 lỗi (sót, sai, trùng) + phạm vi chỉ Detection, chưa OCR.
- **Slide 04 (Hướng tiếp cận):** 3 nghiên cứu cũ (Laroca, WPOD-NET, CCPD cận cảnh) → Không đổi kiến trúc, tối ưu YOLO26 cho góc rộng VN → 3 điểm khác (tự làm data / máy gợi ý + người duyệt / độ phân giải cao + đo theo kích thước).
- **Slide 05 (Quy trình 9 bước):** Gom làm 3 chặng: Làm dữ liệu & gán nhãn (1–5) → Làm sạch, train & vòng lặp gợi ý ngược về gán nhãn (6–8) → Đóng gói app demo (9).
- **Slide 06 (Thu thập):** Nguồn chính từ video camera giao thông → Bổ sung ảnh tĩnh Roboflow (`cph`, `bienso`) + `plate` → Nguyên tắc: ảnh tĩnh bổ sung chỉ bỏ vào Train, Val/Test lấy từ camera.
- **Slide 07 (Gán nhãn):** Máy gán nháp trước → Người duyệt trên Review Tool (xóa sai, sửa lệch, vẽ bù sót) → Train xong lấy model gợi ý ngược lại cho lô sau (nhanh mà chuẩn 100%).
- **Slide 08 (Làm sạch):** 4 chốt chặn: Hợp lệ file/tọa độ → Khử trùng hộp & ảnh (kết hợp hash + bbox để không xóa nhầm camera tĩnh có xe chạy) → Chia tập theo nguồn video → Đóng gói (lọc 98 ảnh, còn 6.617 ảnh).
- **Slide 09 (Thống kê V3):** 6.617 ảnh & ~70.000 biển → Mật độ cực dày (TB 10,5 biển/ảnh, max 54, tập Test ~15,4) → Tỷ lệ 82/9/8 & hạn chế thẳng thắn (18 ảnh nền ở Train, 0 ở Val/Test).
