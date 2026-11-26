# CS2203-VLPR — Handoff nội dung thuyết trình

**Dành cho:** Nguyễn Khánh Linh và Đặng Anh Khoa — duyệt nội dung, phân công và tập thuyết trình.  
**Đề tài:** Vietnamese License Plate Detection with YOLO26  
**Học phần:** CS2203.26.1.CH.02 — Xử lý ảnh và thị giác máy tính, Khoa KHMT, UIT, ĐHQG-TPHCM.  
**GVHD:** TS. Mai Tiến Dũng.  
**Ngày:** 26/11/2026. **Phiên bản:** V2 — theo rubric, bản đề xuất để nhóm duyệt, chưa phải slide cuối.  
**Thời lượng:** 17 phút 30 giây / 18 slide (gồm 1 phút 45 giây demo); còn 2 phút 30 giây dự phòng trong giới hạn 20 phút. Nếu giới hạn bao gồm Q&A, cần rút demo và phần giới thiệu.

## 1. Câu chuyện xuyên suốt

**Real-world Problem → Dataset Construction → Model-assisted Annotation → Model Training → Quantitative Evaluation → Practical Application.**

Thông điệp: nhóm không chỉ tải một dataset về fine-tune YOLO. Nhóm tự xây dựng chuỗi thu thập và chuẩn bị dữ liệu, tạo nhãn tự động, duyệt/sửa bằng công cụ tự phát triển, dùng lại trọng số đã huấn luyện để hỗ trợ gán nhãn những tập tiếp theo, kiểm soát dữ liệu, huấn luyện và đánh giá detector rồi đưa vào ứng dụng. Trọng tâm học thuật là phát hiện biển số nhỏ trong ảnh camera giao thông Việt Nam, kết quả thực nghiệm và các đánh đổi thực tế.

### Phạm vi đã thống nhất

- Chỉ **License Plate Detection**: một class `plate`, AABB, ảnh đầu vào → bbox và confidence. Chưa triển khai nhận dạng ký tự/OCR, OBB hay nắn phối cảnh ở sản phẩm cuối.
- Các bước 2–3–4 (sampling, auto-label, cải tiến auto-labeler) chỉ xuất hiện trong pipeline tổng thể; **không có slide riêng, không đưa bảng benchmark Phat/Morse, pilot CVAT 120 ảnh hoặc lịch sử v4–v6**.
- Pilot 120 ảnh CVAT không dùng trong Dataset V3 theo xác nhận mới nhất của nhóm. Không tuyên bố nó là test cuối.
- Chính sách GT: một biển vật lý đúng một bbox; kiểm tra toàn ảnh, xóa FP, chỉnh bbox, bổ sung FN; không loại nhãn thật chỉ vì nhỏ hoặc không đọc được chữ. Đây là quy tắc gán nhãn, không phải bằng chứng GT tuyệt đối không lỗi.
- Kích thước để phân tích mới: cạnh ngắn nhất `min(w,h)` của bbox GT trên ảnh gốc, không phải chiều rộng hay tensor sau letterbox. Không đổi dữ liệu train hoặc ngưỡng suy luận chỉ vì thay cách thống kê.
- Dùng repo ZIP mới nhất (commit `a7c02fda81a114b5465f6c9bdee6954a5895cb80`) làm nguồn số liệu cuối; dùng main.pdf cũ (YOLO26n) cho cơ sở và nội dung phù hợp. Quyết định mới của nhóm về slide và cạnh ngắn có ưu tiên cao hơn các handoff lịch sử.

## Đối chiếu phiếu đánh giá (trang 1–2)

| Tiêu chí | Điểm | Slide đáp ứng |
|---|---:|---|
| Lý do, cơ sở thực hiện | 5 | 02 |
| Phát biểu bài toán | 15 | 03 |
| Hình minh họa bài toán | 5 | 02–03 |
| Phương pháp dễ hiểu, điểm khác biệt | 30 | 04–08, 10–11 |
| Mô tả dataset | 10 | 06–09 |
| Độ đo đánh giá | 10 | 12–13, 16 |
| Kết quả các phương pháp | 5 | 14–16 |
| Demo và thực nghiệm khác tài liệu | 5 | 13–17 |
| Nhận xét và kết luận | 5 | 18 |
| Slide đầy đủ, dễ hiểu, đánh số trang | 5 | Tất cả 01–18 |
| Hỏi đáp | 5 | Cả hai thành viên chuẩn bị |
| Tổng | 100 | |

Đây là ma trận bao phủ tiêu chí, không dự đoán điểm. Hai trang phiếu giống nhau; điểm có cột riêng cho từng thành viên. Cả hai phải nắm được phương pháp và kết quả, không chỉ phần mình nói.

## Cách sử dụng main.pdf và xử lý xung đột

| Nội dung từ main.pdf (bản 8 trang) | Dùng cho | Xử lý |
|---|---|---|
| I + Hình 1 (tr.1): ứng dụng, bối cảnh và ảnh giao thông | 02 | Giữ lập luận/ảnh minh họa có nguồn |
| II–III (tr.2): Related Work, phát biểu bài toán, matching | 03–04, 10, 12 | Giữ cơ sở học thuật; sửa diễn đạt duplicate cho rõ metric tùy chỉnh |
| IV-A/B (tr.2–3): nguồn, annotation, kiểm tra và dedup | 06–09 | Bổ sung vòng lặp auto-label → review → gán tay → train → AI suggest theo người dùng; không chỉ nói gán tay |
| IV-C/D/E (tr.3–4): letterbox, scale, flip, checkpoint, val/test | 10–13 | Giữ lý do; cấu hình cuối ưu tiên repo; không biến minh họa resize thành ablation |
| V (tr.4–6): dataset, bảng kết quả, phân tích width | 09, 14–16 | Giữ số lượng V3; thay kết quả model bằng số repo; không dùng width thay short side |
| VI–VII (tr.6–7): thảo luận và hạn chế | 16, 18 | Giữ khung lập luận, cập nhật kết luận theo thực nghiệm mới; không khẳng định ngưỡng OCR 28 px |

**Thứ tự ưu tiên:** quyết định mới nhất của nhóm → SPEC/paper LaTeX và notebook repo mới → main.pdf (cơ sở lý thuyết, lập luận, hình ảnh) → handoff lịch sử. Phiếu chấm quy định độ bao phủ và đánh số slide. `main.pdf` là snapshot YOLO26n, conf 0.2, A100; không trộn với YOLO26s conf 0.1, L4. PDF và repo đều thống kê width, chưa có số liệu short side. Nguồn `plate` (paper tự chụp; SPEC gộp vào Roboflow) chưa thống nhất; dùng tên trung tính `Additional images (plate)` cho đến khi xác nhận. Không khẳng định cùng camera độc lập tuyệt đối. Không đưa pilot 120 ảnh vào slide hay dataset cuối.

## 2. Run of show — thứ tự và thời lượng

| # | Slide | Thời lượng | Mốc kết thúc | Người nói |
|---|---|---:|---:|---|
| 01 | Title | 0:30 | 0:30 | A |
| 02 | Motivation & Challenges | 0:45 | 1:15 | A |
| 03 | Problem Formulation & Scope | 1:15 | 2:30 | A |
| 04 | Related Work & Our Approach | 1:00 | 3:30 | A |
| 05 | End-to-End System Pipeline | 0:45 | 4:15 | A |
| 06 | Data Acquisition | 0:45 | 5:00 | A |
| 07 | Iterative Human-in-the-loop Annotation | 1:15 | 6:15 | A |
| 08 | Dataset Engineering & Quality Control | 0:45 | 7:00 | A |
| 09 | Final Dataset Statistics | 0:45 | 7:45 | A |
| 10 | Model Selection & YOLO26 Architecture | 0:45 | 8:30 | B |
| 11 | Training Configuration & Strategy | 1:15 | 9:45 | B |
| 12 | Evaluation Protocol & Metrics | 1:00 | 10:45 | B |
| 13 | Confidence Threshold Selection | 1:00 | 11:45 | B |
| 14 | Model Comparison: YOLO26n vs YOLO26s | 1:00 | 12:45 | B |
| 15 | Final Model Performance | 0:45 | 13:30 | B |
| 16 | Small-object Detection & Error Analysis | 1:30 | 15:00 | B |
| 17 | Model Integration & Live Demo | 1:45 | 16:45 | A/B |
| 18 | Conclusion, Limitations & Future Work | 0:45 | 17:30 | B |

A/B là phân công đề xuất: A 7:45; B 8:00; demo chung 1:45. Chuyển người sau slide 09. Nếu 20 phút gồm Q&A, tập bản rút gọn khoảng 15 phút (rút 15 giây ở 02,04,05,06,08,10,11,14,16,17; không bỏ phát biểu, phương pháp, metric).

## 3. Nội dung và lời thoại từng slide

### 01 — Title (0:30)
**Mục tiêu:** giới thiệu đề tài và phạm vi ngay từ đầu.  
**Hiển thị:** tiêu đề tiếng Anh, hai thành viên, học phần, GVHD, ảnh giao thông/detection thật.

**Nói:** “Nhóm em trình bày đề tài Vietnamese License Plate Detection with YOLO26. Mục tiêu là xây dựng một bộ phát hiện biển số từ ảnh giao thông Việt Nam, đặc biệt trong các cảnh có mật độ phương tiện cao và biển số rất nhỏ. Bài trình bày đi từ việc tự xây dựng dữ liệu, huấn luyện và đánh giá mô hình đến tích hợp ứng dụng.”

**Chuyển:** “Trước hết, vì sao đây là bài toán khó?”

### 02 — Motivation & Challenges (0:45)
**Mục tiêu:** nêu lý do và cơ sở thực hiện đề tài (5 điểm), minh họa bài toán (5 điểm).
**Hiển thị:** ảnh camera giao thông góc rộng, crop biển ở xa; 3 nhãn `Tiny plates`, `Dense traffic`, `Oblique views`. Nếu có thể thêm một strip nhỏ các ứng dụng từ Hình 1 của main.pdf: giám sát vi phạm, cao tốc, cổng/bãi đỗ và lưu lượng. Không cần 4 ảnh ứng dụng nếu làm loãng ảnh bài toán.
**Nói:** “Định vị biển số là bước đầu vào quan trọng cho ALPR: bỏ sót biển thì OCR không có gì để đọc; khoanh sai làm tăng nhiễu cho bước sau. Camera giao thông Việt Nam thường quan sát toàn mặt đường, khác ảnh cận cảnh một xe. Nhiều biển rất nhỏ, xe đi sát nhau và góc nhìn xiên khiến việc định vị khó. Do đó nhóm tập trung vào detector cho ảnh góc rộng và đánh giá theo kích thước.”
**Nguồn:** main.pdf, mục I và Hình 1 (tr.1). Chỉ nói các điều kiện có ảnh thật; không ngụ ý đã benchmark ban đêm/mưa hoặc OCR.

### 03 — Problem Formulation & Scope (1:15)
**Mục tiêu:** phát biểu bài toán chặt chẽ, có hình minh họa (15 + 5 điểm).
**Hiển thị:** cặp ảnh thật input/output cùng một ảnh, bên dưới mô hình toán học:

- Input: $I\in\mathbb{R}^{H\times W\times3}$, ảnh RGB từ camera.
- Output: $f_\theta(I)=\{(b_i,c_i)\}_{i=1}^{N}$, $b_i=(x_1,y_1,x_2,y_2)$, $c_i\in[0,1]$; một lớp `plate`.
- $N$ thay đổi theo ảnh; giữ dự đoán nếu $c_i\ge\tau$. Mục tiêu: định vị đầy đủ, chính xác, hạn chế FP/FN/duplicate.
- ALPR: acquisition → **detection (our scope)** → rectification/character recognition (future work).

**Nói:** “Cho một ảnh màu I kích thước H nhân W, mô hình trả về một tập hữu hạn hộp giới hạn thẳng cùng điểm tin cậy. Số biển không cố định, có thể bằng không. Mỗi biển vật lý cần đúng một hộp; chỉ một lớp plate. Khi suy luận ta lọc các hộp theo ngưỡng confidence; mong muốn giảm bỏ sót, khoanh sai và hộp dư. Bài toán không yêu cầu đọc được ký tự và không bỏ nhãn hợp lệ vì quá nhỏ. Nhóm chỉ làm detection trong chuỗi ALPR, không báo cáo accuracy OCR.”
**Nguồn:** main.pdf mục III (tr.2); chính sách GT do nhóm chốt. Không đưa kết quả nhận dạng chuỗi. Dùng ảnh dự đoán thật, nếu chưa có thì ghi rõ ảnh GT minh họa thay vì giả output.

### 04 — Related Work & Our Approach (1:00)
**Mục tiêu:** trả lời trực tiếp tiêu chí phương pháp và điểm khác biệt (30 điểm cùng các slide phương pháp).

| Công trình | Cách tiếp cận | Liên hệ với đề tài |
|---|---|---|
| Laroca et al. (2018), IJCNN | Pipeline YOLO: xe → biển → ký tự | Nhóm tập trung riêng định vị biển trong ảnh góc rộng |
| Silva & Jung (2018), ECCV / WPOD-NET | Định vị và nắn chỉnh phối cảnh | Nhóm dùng AABB; rectification nằm ngoài phạm vi |
| Xu et al. (2018), ECCV / CCPD | Dataset và baseline detection/recognition, ảnh phần lớn cận cảnh | Nhóm xây dataset camera Việt Nam, nhiều biển nhỏ/ảnh |

**Nói:** “Các nghiên cứu trước giải quyết ALPR bằng chuỗi detector, nắn phối cảnh hoặc dữ liệu quy mô lớn. Nhóm không đề xuất kiến trúc detector mới, mà thích nghi YOLO26 cho bối cảnh giao thông Việt Nam góc rộng. Điểm khác biệt của cách triển khai là xây dựng dataset theo bài toán, gán nhãn lặp có mô hình hỗ trợ, giữ độ phân giải đầu vào cao và phân tích recall theo kích thước. Các kết quả thực nghiệm riêng sẽ được trình bày ở phần sau.”
**Nguồn:** main.pdf mục II (tr.2), tài liệu [3]–[5]; `paper/refs.bib` trong repo. Không nói các nghiên cứu này không xử lý biển nhỏ hay chưa dùng human-in-the-loop; không so mAP khác dataset. Không biến đóng góp triển khai thành tuyên bố novelty kiến trúc.

### 05 — End-to-End System Pipeline (0:45)
**Mục tiêu:** thể hiện khối lượng toàn dự án, không sa vào lịch sử.  
**Hiển thị:** sơ đồ 9 bước, mũi tên phản hồi 7 → 5 cho dữ liệu tiếp theo.

`01 Data Acquisition → 02 Intelligent Frame Sampling → 03 Automatic Annotation → 04 Auto-labeler Improvement → 05 Human-in-the-loop Annotation → 06 Dataset Engineering → 07 Model Training → 08 Evaluation & Analysis → 09 Model Integration & Demo`.

**Nói:** “Đây là tổng quan quy trình nhóm đã phát triển. Từ các nguồn video và ảnh, nhóm lựa chọn frame, tạo nhãn tự động và cải tiến công cụ tạo nhãn. Sau đó con người kiểm tra, sửa và tạo GT; dữ liệu được chuẩn hóa trước khi train và đánh giá. Trọng số từ các vòng train còn được đưa trở lại công cụ gán nhãn để hỗ trợ những tập tiếp theo. Cuối cùng nhóm tích hợp mô hình vào ứng dụng demo.”

**Tránh:** không giải thích ROI, ensemble, TTA, CVAT pilot hoặc benchmark từng phiên bản. Bước 04 là giai đoạn phát triển/cải tiến, không phải một bước bắt buộc chạy lại sau mỗi ảnh.

### 06 — Data Acquisition (0:45)
**Mục tiêu:** cho thấy dữ liệu đến từ nhiều nguồn thực tế.  
**Hiển thị:** video camera, ảnh công khai `cph` (1.581), `bienso` (353), ảnh bổ sung `plate` (59, nguồn cần xác nhận) — số ảnh tĩnh theo paper mới sau xử lý. Ba bộ ảnh tĩnh vào train.

**Nói:** “Nguồn chính là khung hình camera giao thông Việt Nam, với nhiều góc quay và độ phân giải. Nhóm bổ sung hai tập công khai cph, bienso và ảnh bổ sung để làm đa dạng dữ liệu train. Dữ liệu đánh giá dùng các nguồn camera được chỉ định, không trộn các bộ ảnh tĩnh công khai vào val và test.”

**Cần duyệt:** README/SPEC gộp cả `plate` vào nhóm Roboflow, còn paper/method mô tả `plate` là tự chụp. Dùng tên trung tính cho plate cho đến khi nhóm xác nhận nguồn trước xuất bản. Không khẳng định tất cả dữ liệu công khai hay có giấy phép tái phân phối; ghi nguồn từng ảnh nếu dùng ảnh bên ngoài.

### 07 — Iterative Human-in-the-loop Annotation (1:15)
**Mục tiêu:** giải thích đóng góp của Review Tool và vòng lặp dữ liệu–mô hình.  
**Hiển thị:** Auto-labeling → Review & Correction → Manual Annotation → Verified GT → Model Training → trained weights → AI suggestions cho tập kế tiếp → quay lại Review. Bên cạnh là screenshot thực tế của tool.

**Nói:** “Gán nhãn thủ công toàn bộ ảnh rất tốn thời gian. Nhóm dùng công cụ auto-labeling đã cải tiến để tạo pseudo-label, rồi dùng Review Tool tự phát triển để xóa box sai, sửa tọa độ và vẽ thêm những biển bị bỏ sót. Người gán nhãn phải kiểm tra toàn frame, kể cả vùng AI không đề xuất. Một biển vật lý tương ứng đúng một bbox; nếu chắc chắn là biển thật thì vẫn gán dù nhỏ. Sau khi có một phần GT, nhóm train detector rồi đưa trọng số quay lại Review Tool, giúp gợi ý biển thiếu ở các tập tiếp theo. Các gợi ý này vẫn cần người xác minh. Quy trình lặp giúp giảm thao tác vẽ từ đầu, nhưng không đồng nghĩa nhãn tự động là Ground Truth.”

**Bằng chứng:** repo có `models/suggest_plate/best.pt`, `src/lpr/review/suggest.py`, chức năng gợi ý nét đứt; tool có chỉnh bbox, undo, autosave/audit log theo paper. Chưa có số liệu định lượng mức tiết kiệm thời gian hoặc số vòng, không bịa. Không khẳng định checkpoint gợi ý là chính checkpoint YOLO26s cuối nếu chưa xác minh provenance. Gọi là model-assisted annotation, không gọi Active Learning theo nghĩa chọn mẫu uncertainty.

### 08 — Dataset Engineering & Quality Control (0:45)
**Mục tiêu:** chứng minh có quy trình kiểm soát dữ liệu.  
**Hiển thị:** 4 hoặc 5 khối: label validation → duplicate bbox handling → frame dedup → split → versioning. Có thể minh họa 6.715 → 6.617 ảnh và 46 bbox vẽ trùng được loại.

**Nói:** “Trước train, script kiểm tra ảnh–nhãn, class ID, kích thước bbox và biên tọa độ. Box gần như trùng khít (IoU ≥ 0,999) được loại, còn cặp IoU ≥ 0,7 chỉ cảnh báo để người duyệt xem lại, vì hai biển thật có thể chồng lấn. Với frame, nhóm dùng MD5 hoặc kết hợp dHash 256-bit, khoảng cách Hamming ≤ 6, cùng nhóm nguồn và bộ bbox khớp IoU ≥ 0,9. Việc xét bbox giúp tránh bỏ nhầm ảnh có nền tĩnh nhưng xe khác nhau. Sau đó chia tập theo nguồn/video và lưu version, manifest, checksum.”

**Tránh:** không tuyên bố scene independence tuyệt đối vì video hỗn hợp; không gọi IoU ở bước này là NMS hoặc IoU đánh giá. 98 ảnh bị loại; 46 box trùng khít bị loại, không nói đây là toàn bộ chênh lệch số box.

### 09 — Final Dataset Statistics (0:45)
**Mục tiêu:** chốt quy mô Dataset V3.  
**Hiển thị:** 6.617 ảnh, 69.594 bbox; 10,5 biển/ảnh; tối đa 54; bảng split và 18 ảnh nền train.

| Split | Images | Boxes | Background images |
|---|---:|---:|---:|
| Train | 5.461 | 54.624 | 18 |
| Validation | 611 | 6.570 | 0 |
| Test | 545 | 8.400 | 0 |
| Total | 6.617 | 69.594 | 18 |

**Nói:** “Dataset V3 cuối cùng có 6.617 ảnh với gần 70 nghìn bbox. Trung bình mỗi ảnh có 10,5 biển, riêng test khoảng 15,4 biển/ảnh; có ảnh tới 54 biển. Tỷ lệ ảnh train/val/test khoảng 82,5/9,2/8,2%. Đây là tập dữ liệu dùng chung cho hai lần train so sánh. Không áp ngưỡng pixel để loại GT. Tuy nhiên chỉ có 18 ảnh nền trong train và chưa có ảnh nền trong val/test, đây là một hạn chế khi đo FP trên cảnh không biển.”

**Chuyển người:** “Với bộ dữ liệu này, phần tiếp theo trình bày cách chọn mô hình và huấn luyện.”

### 10 — Model Selection & YOLO26 Architecture (0:45)
**Mục tiêu:** giải thích lựa chọn kiến trúc và biến thể.  
**Hiển thị:** YOLO26, one-to-many training supervision + one-to-one inference, NMS-free, ProgLoss/STAL, Nano → Small.

**Nói:** “Nhóm chọn YOLO26 vì đây là detector end-to-end có nhánh one-to-one cho suy luận không cần NMS, đồng thời có các cải tiến về loss và gán nhãn vật thể nhỏ như ProgLoss và STAL theo tài liệu kiến trúc. Ban đầu nhóm sử dụng YOLO26n nhẹ hơn, rồi thử YOLO26s với cùng Dataset V3 và cấu hình chính để xem dung lượng mô hình lớn hơn có cải thiện chất lượng hay không.”

**Tránh:** không tuyên bố đã ablation riêng ProgLoss/STAL hoặc NMS-free; one-to-one không bảo đảm không có duplicate thực tế. Nguồn kiến trúc: paper `related_work.tex`, `method.tex`, `refs.bib`; không thêm thông số kiến trúc chưa kiểm chứng.

### 11 — Training Configuration & Strategy (1:15)
**Mục tiêu:** giải thích quyết định huấn luyện, đặc biệt imgsz.  
**Hiển thị:** minh họa biển cạnh 10 px ở ảnh Full HD → 5/6,67/10 px tại imgsz 960/1280/1920; bảng cấu hình gọn.

| Hạng mục | Cấu hình |
|---|---|
| Pretrained | yolo26n.pt / yolo26s.pt |
| Dataset | V3, AABB, 1 class |
| imgsz / batch | 1920 / 16 |
| Epochs / patience | 100 / 20 |
| Augmentation | scale=0.3, fliplr=0; còn lại mặc định |
| Inference | nms=False, one-to-one |
| Ultralytics | 8.4.215 |
| YOLO26s run | seed 145, NVIDIA L4, dừng sớm epoch 34 |
| YOLO26n run | seed 26848113; A100, dừng sớm epoch 47 theo báo cáo cũ |

**Nói:** “Ở ảnh Full HD, cạnh 10 pixel sau khi resize xuống 960 chỉ còn 5 pixel. Với stride nhỏ nhất 8, việc lấy mẫu xuống khiến đặc trưng vật thể nhỏ khó bảo toàn; đây là lý do chọn 1920. Stride không phải ngưỡng cứng không thể phát hiện. Nhóm giảm scale augmentation từ 0,5 xuống 0,3 để hạn chế thu nhỏ ảnh quá mức, tắt horizontal flip để giữ bối cảnh giao thông và bố cục biển. Train từ pretrained weights trên Colab; best.pt được chọn qua val, checkpoint lưu Drive để resume. YOLO26s dừng sớm ở epoch 34.”

**Tránh:** ví dụ 960/1280/1920 là minh họa resize, không phải ba kết quả train ablation; ảnh nguồn nhiều độ phân giải nên 1920 không đồng nghĩa không resize mọi ảnh. Không nói upscale khôi phục chi tiết. Không tạo training curves nếu chưa có `results.csv`/`results.png` thật.

### 12 — Evaluation Protocol & Metrics (1:00)
**Mục tiêu:** giải thích protocol và các độ đo (10 điểm), không chỉ liệt kê.
**Hiển thị:** 4 hình nhỏ GT/prediction minh họa TP, FP, FN, duplicate; công thức IoU, P, R, F1. Dòng quy trình train → val (best.pt, chọn confidence) → khóa cấu hình → test.

- IoU = diện tích giao / diện tích hợp. Duyệt dự đoán theo confidence giảm dần, khớp một-một với GT chưa match, IoU ≥ 0,5.
- TP: match hợp lệ; FN: GT chưa match; FP chuẩn: prediction không match, kể cả duplicate. Notebook tách duplicate D riêng khỏi FP nền/sai vị trí.
- $P_{custom}=TP/(TP+FP)$; $P_{std}=TP/(TP+FP+D)$; $R=TP/(TP+FN)$; $F_1=2PR/(P+R)$; FP/frame = FP / số ảnh. Dùng P tương ứng khi tính F1.
- AP: diện tích dưới đường precision–recall theo protocol Ultralytics; mAP50 ở IoU 0,5; mAP50–95 trung bình 10 ngưỡng IoU 0,50:0,05:0,95. Một class nên mAP là AP của lớp plate (hoặc trung bình theo IoU với mAP50–95). FPS = 1000 / latency ms.

**Nói:** “Chúng em ghép dự đoán và GT một-một bằng IoU 0,5. Recall cho biết tỷ lệ biển thật được phát hiện, precision cho biết tỷ lệ dự đoán đúng, F1 cân bằng hai chỉ số. Notebook tách các box trùng ra khỏi FP, nên precision và F1 tại ngưỡng cố định là metric tùy chỉnh; detection chuẩn tính cả box dư. AP do Ultralytics tính theo đường PR, không phải precision tại một ngưỡng. Best checkpoint và confidence được chọn trên val; test dùng cấu hình đã cố định.”
**Nguồn:** main.pdf mục III, IV-D (tr.2,4) và notebook repo. Nếu có TP/FP/FN/D chính xác trong summary, tính thêm P/F1 chuẩn, không suy ngược từ số làm tròn. Không đổi kết quả hiện có một cách âm thầm. Không đồng nhất IoU matching với NMS hay IoU dedup. Việc chạy lại test để báo cáo không đồng nghĩa tuning; xác nhận lịch sử chọn model trước khi khẳng định test hoàn toàn blind.

### 13 — Confidence Threshold Selection (1:00)
**Mục tiêu:** chứng minh ngưỡng là quyết định thực nghiệm, không dùng mặc định máy móc.
**Hiển thị:** panel F1–confidence thật từ `paper/figures/model_compare.png` hoặc vẽ lại từ sweep CSV thật. Đánh dấu 0,1; bảng nhỏ đánh đổi của s:

| YOLO26s trên val | conf 0,1 | conf 0,2 |
|---|---:|---:|
| FP/frame* | 0,610 | 0,336 |
| Duplicate/frame | 0,278 | 0,144 |

F1 tùy chỉnh tại 0,1: n=0,696; s=0,733. Recall s=0,612.
**Nói:** “Confidence thấp giữ lại nhiều biển khó nhưng cũng tăng box sai và box dư. Từ bảng quét trên val, 0,1 cho F1 lớn nhất trong lưới đã khảo sát ở cả hai mô hình. Đổi lại FP/frame của s cao hơn tại 0,1 so với 0,2. Nhóm chốt 0,1 trước đánh giá test; đây là operating point trong thực nghiệm, không phải ngưỡng tối ưu phổ quát.”
**Nguồn:** SPEC mục 2 và `paper/sections/experiments.tex`. Paper PDF cũ dùng 0,2 cho n, không dùng nó làm kết quả cuối. Không tạo điểm sweep chưa có. *FP/F1 tùy chỉnh tách duplicate.

### 14 — Model Comparison: YOLO26n vs YOLO26s (1:00)
**Mục tiêu:** chứng minh kết quả lựa chọn model.  
**Hiển thị:** bar chart mAP theo model và split; bảng P/R/F1 validation cùng conf 0,1; không lặp biểu đồ confidence ở slide 13; không dùng panel width.

| Metric | YOLO26n | YOLO26s |
|---|---:|---:|
| mAP50 val | 0,658 | 0,701 |
| mAP50–95 val | 0,399 | 0,431 |
| mAP50 test | 0,636 | 0,695 |
| mAP50–95 test | 0,349 | 0,379 |
| Precision val @0,1* | 0,919 | 0,915 |
| Recall val @0,1 | 0,560 | 0,612 |
| F1 val @0,1* | 0,696 | 0,733 |

**Nói:** “Cùng V3 và cấu hình train chính, YOLO26s có mAP cao hơn ở cả hai tập, đặc biệt trên val mAP50 tăng 4,3 điểm phần trăm. Tại cùng confidence 0,1, recall val tăng 5,2 điểm phần trăm, precision gần tương đương. Vì vậy nhóm chọn YOLO26s. Kết quả này là hai lần chạy với seed khác nhau, chưa đủ để kết luận thống kê rằng mọi lần train YOLO26s đều tốt hơn.”

**Tránh:** không so trực tiếp tốc độ A100 của n với L4 của s để kết luận model nào nhanh hơn; không sử dụng test để chọn conf.

### 15 — Final Model Performance (0:45)
**Mục tiêu:** trình bày kết quả cuối một cách trung thực.  
**Hiển thị:** YOLO26s, Test, conf=0,1; 6 KPI và FP/frame; 1 ảnh dự đoán thật nếu có.

| Chỉ số | Validation | Test |
|---|---:|---:|
| mAP50 | 0,701 | 0,695 |
| mAP50–95 | 0,431 | 0,379 |
| Precision* | 0,915 | 0,937 |
| Recall | 0,612 | 0,570 |
| F1* | 0,733 | 0,709 |
| FP/frame* | 0,610 | 0,593 |

Test speed: **33,1 ms/ảnh, 30,2 FPS**, NVIDIA L4, batch 1, imgsz 1920. Notebook dùng tổng preprocess + inference + postprocess theo đồng hồ Ultralytics, không gồm đọc file ảnh từ đĩa. Không phải FPS end-to-end của app hay video stream.

**Nói:** “Ở ngưỡng đã chọn, test đạt mAP50 69,5%, precision tùy chỉnh 93,7%, recall 57% và F1 70,9%. Trung bình 0,593 FP mỗi ảnh; tốc độ khoảng 30,2 FPS trên L4. Precision cao nhưng recall vẫn còn hạn chế: không thể chỉ nhìn precision rồi kết luận hệ thống phát hiện gần như đầy đủ. Tiếp theo nhóm phân tích kích thước để hiểu rõ hơn điểm yếu này.”

`*` P, F1, FP/frame loại duplicate khỏi FP theo protocol riêng; cần chú thích ngay slide.

### 16 — Small-object Detection & Error Analysis (1:30)
**Mục tiêu:** phân tích theo cạnh ngắn, không che giấu khó khăn của biển cực nhỏ.  
**Hiển thị:** `s = min(x2-x1, y2-y1)` (pixel ảnh gốc), đường recall cộng dồn theo ngưỡng 1–20 px và số GT; ảnh lỗi thật đã xác minh (ưu tiên val). Có thể dùng hai panel val/test.

**Công thức:** `Recall@MinSize(k) = số GT có s ≥ k được match / tổng GT có s ≥ k`. Thống kê thêm Recall-All và bins `[1,2), [2,3), …, [19,20), ≥20 px`; nếu có GT dưới 1 px thì thêm bin `<1 px`. Mỗi bin có GT, hit, recall; không có mẫu thì N/A. Đường cộng dồn không được làm trơn giả hoặc ép đơn điệu. Đây là metric theo tập con GT, không lọc nhãn khỏi dataset; match trên toàn ảnh trước khi phân nhóm.

**Nói (sau khi có số liệu):** “Nhóm đo kích thước theo cạnh ngắn của hộp GT, vì đó là chiều dễ mất thông tin khi resize. Mỗi mốc k là recall của tất cả biển có cạnh ngắn ít nhất k pixel. Biểu đồ đi kèm số GT để tránh diễn giải những nhóm quá ít mẫu. Các trường hợp biển xa, nhỏ hoặc che khuất minh họa giới hạn định vị; IoU 0,5 cũng nhạy với sai lệch vài pixel trên bbox rất nhỏ.” Sau đó nêu 1–2 mốc quan sát thực tế, không đọc toàn bộ biểu đồ.

**BLOCKER — chưa có dữ liệu theo cạnh ngắn:** repo hiện có `recall_by_width()` và `score_predictions()` dùng width. Không lấy các số width 0,401/0,907/0,960 hoặc biểu đồ width rồi đổi tên. Cần tính lại cho cả n/s trên val và test nếu có đủ checkpoint; với V3 + checkpoint đã khóa, conf 0,1, match IoU 0,5, không train lại. Ưu tiên so sánh n/s cùng split và ngưỡng, kèm số GT từng bin; kiểm tra Recall-All trước khi dùng. Nếu chưa kịp, chỉ trình bày định nghĩa và ảnh lỗi thật, nói rõ phân tích định lượng theo cạnh ngắn chưa hoàn tất; bỏ chart, không dùng đường giả. Mọi kết luận kích thước khác trong paper là width và không thay thế được.

### 17 — Model Integration & Live Demo (1:45)
**Mục tiêu:** cho thấy mô hình thực sự được đưa vào hai ứng dụng có chức năng khác nhau.  
**Hiển thị:** trained weights → Review Tool / Gradio Demo App. Dùng screenshot thật hoặc chuyển sang cửa sổ app.

**Nói/demo:** “Trọng số đã huấn luyện được tái sử dụng cho công cụ hỗ trợ gán nhãn. Người dùng có thể nhận/từ chối gợi ý, chỉnh bbox và lưu nhãn. Sản phẩm thứ hai là app Gradio chạy local, nhận ảnh đầu vào, chạy detector và xuất bbox, confidence, bảng tọa độ, số biển và thời gian suy luận.”

| Thời lượng | Thao tác |
|---|---|
| 0:30 | Review Tool: mở frame đã có suggestions, chọn/accept một gợi ý đúng, sửa bbox nếu cần; không chạy suggest cả dataset khi đang trình bày |
| 0:50 | Gradio: upload ảnh đã chuẩn bị, chạy detection, chỉ đầu ra |
| 0:25 | Ảnh khó, nhận xét một điểm mạnh và một hạn chế, chuyển slide kết luận |

**Chuẩn bị:** mở tool localhost:8765 và app localhost:7860 trước giờ. Repo README có lệnh chạy. App cần run seed 145 thật (`weights/best.pt`, `summary.json`, mặc định `full_stage1_img1920_s145/`); checkpoint suggest đi kèm repo là riêng, không giả định giống final. Dùng các ảnh `data/sample_test/` phù hợp, ưu tiên ảnh mới minh họa; ảnh test đã dùng chỉ là demo, không coi là test độc lập mới. Quay màn hình dự phòng; nếu app lỗi, phát clip hoặc dùng screenshot thật. App chỉ nhận ảnh, không nói hỗ trợ video/webcam/OCR.

### 18 — Conclusion, Limitations & Future Work (0:45)
**Mục tiêu:** nhận xét rút ra từ thực nghiệm, không chỉ kể lại sản phẩm (5 điểm).
**Hiển thị:** 3 kết luận: `YOLO26s: +5.2 pp val recall`, `Confidence trade-off`, `Tiny plates remain challenging`; 2 hạn chế/nghiên cứu tiếp: mở rộng data, rectification/OCR. Thank you/Q&A cùng slide.
**Nói:** “Qua thực nghiệm, YOLO26s tăng recall val 5,2 điểm phần trăm so với nano với precision tùy chỉnh gần tương đương. Chọn confidence thấp giúp giữ các dự đoán khó nhưng tăng FP và duplicate. Nhãn đầy đủ và ảnh độ phân giải cao là các quyết định thiết kế quan trọng; nhóm chưa đo riêng hiệu quả từng yếu tố. Biển cực nhỏ vẫn là thách thức, test chỉ có hai nhóm nguồn, chưa có ảnh nền val/test và mới một seed mỗi model. Hướng tiếp theo là cải thiện tiny-object detection, mở rộng dữ liệu và triển khai rectification/OCR. Nhóm em xin cảm ơn.”
**Nguồn:** main.pdf mục VI–VII (tr.6–7) cho khung nhận xét/hạn chế; số n/s lấy repo mới. Chỉ kết luận chi tiết theo cạnh ngắn khi có kết quả tính lại. Không khẳng định đã đạt OCR hoặc có ablation.

## 4. Câu hỏi phản biện nên chuẩn bị (không phải slide riêng)

| Câu hỏi | Ý trả lời |
|---|---|
| Tại sao không dùng bộ dữ liệu có sẵn? | Dữ liệu camera góc rộng, nhiều xe máy, nhiều biển nhỏ khác ảnh cận cảnh; nhóm bổ sung nguồn public nhưng tự xây pipeline và review. |
| Vì sao không bỏ biển rất nhỏ? | Detection khác OCR; bỏ nhãn thật khiến biển vẫn trong ảnh nhưng mất supervision và có thể bị tính là FP. Phân nhóm metric thay vì xóa GT. |
| 1920 có tối ưu nhất không? | Có lý do giữ chi tiết, chưa có ablation controlled để khẳng định tối ưu; 960/1280 chỉ minh họa resize. |
| Vì sao chọn YOLO26s? | mAP val cao hơn, recall/F1 tốt hơn tại cùng conf; seed khác nhau và mỗi biến thể một run, không khẳng định tính tất định. |
| Recall 57% có thấp không? | Mô hình còn bỏ sót đáng kể; phải phân tích theo kích thước và ngữ cảnh. Không dùng precision cao để che recall. |
| NMS-free có phải không còn box trùng? | Không. Nhánh one-to-one không chạy NMS truyền thống nhưng vẫn có duplicate thực tế; notebook báo riêng. |
| P 93,7% là precision chuẩn? | Là precision tùy chỉnh của nhóm, duplicate tách riêng; mAP theo Ultralytics. Nếu cần P chuẩn, tính lại bao gồm duplicate FP. |
| Test một lần? | Không tuning trên test; có thể chạy lại cùng cấu hình để tính thêm thống kê. Không cam kết tuyệt đối nếu lịch sử chọn model chưa xác nhận. |
| Có đảm bảo không leakage? | Chia theo nhóm nguồn/video và kiểm tra hash/group, không cam kết mọi camera thực sự độc lập do nguồn hỗn hợp. |
| Có đọc được số biển không? | Không, phạm vi là detector, OCR là future work. |
| Vì sao gọi model-assisted, không Active Learning? | AI gợi ý nhãn, người xác minh; chưa có cơ chế chọn mẫu uncertainty/active-learning được chứng minh. |

### Bổ sung theo phiếu đánh giá

| Câu hỏi | Ý trả lời |
|---|---|
| Khác gì các phương pháp đã công bố? | Khác bối cảnh dữ liệu và cách triển khai, không phải kiến trúc mới. So sánh Laroca/WPOD/CCPD theo phạm vi, không so mAP khác dataset. |
| Thực nghiệm nào riêng của nhóm? | V3 tự xây dựng; so n/s; sweep val; tốc độ; phân tích short side khi tính xong; hai app. Không nói đã ablation nếu chưa đo. |
| Tại sao AP khác precision ở conf .1? | AP tích hợp đường PR theo Ultralytics; P/F1 tại ngưỡng dùng matcher riêng và tách duplicate. |
| Tại sao không nói test đúng một lần? | Quan trọng là không tuning theo test; chạy lại phân tích/đo tốc độ được nếu khóa cấu hình. Xác nhận lịch sử chọn n/s. |

## 5. Checklist hai thành viên duyệt trước khi gửi Agent

- [ ] Chốt 18 slide theo bảng rubric; đánh số trang bắt buộc, có nguồn ngắn cho Related Work và số liệu.
- [ ] Xác nhận công thức/ảnh input-output slide 03; phân biệt ảnh GT và prediction.
- [ ] Lấy số đếm TP/FP/FN/D chính xác nếu có, bổ sung Precision/F1 chuẩn song song metric tùy chỉnh; không suy từ số làm tròn.
- [ ] Xác nhận cả hai thành viên hiểu khác biệt phương pháp, metric và hạn chế; tập bản 17:30 và bản rút gọn nếu Q&A tính chung.

- [ ] Duyệt 18 slide, thứ tự, thời lượng, phân công A/B và phạm vi demo.
- [ ] Xác nhận nguồn `plate` (paper: tự chụp; README/SPEC gộp nhóm Roboflow).
- [ ] Xác nhận pipeline gán nhãn lặp, checkpoint nào tích hợp Review Tool; không cần đưa số vòng nếu không có log.
- [ ] Tính và gửi `recall_by_short_side_px.csv` + `.png` (val/test) và số GT; kiểm tra tổng GT 6.570/8.400, hit/recall toàn tập khớp run đã khóa.
- [ ] Gửi `summary.json` của n/s, `results.csv`/`results.png`, confidence sweep thật nếu muốn thêm đồ thị; kiểm tra metric và seed. Không đổi số kết quả theo cảm tính.
- [ ] Xác nhận ngôn ngữ slide (đề xuất tiêu đề/nhãn kỹ thuật English, lời nói tiếng Việt) và format số.
- [ ] Chụp ảnh nguồn, screenshot Review Tool, ví dụ before/after pseudo-label, ảnh FP/FN thật, screenshot demo app. Không dùng hình stock thay dữ liệu.
- [ ] Test app, chuẩn bị ảnh, clip dự phòng. Xác nhận thời gian 15–20 phút có tính Q&A không.
- [ ] Rà toàn bộ slide: không pilot, không benchmark auto-labeler, không width giả short side, không OCR đã hoàn thành, không tuyên bố leakage-free tuyệt đối.

## 6. Nguồn kiểm chứng và giới hạn handoff

- Repo `cs2203-vlpr-main.zip` commit nêu đầu file: `README.md`, `SPEC.md`, `paper/main.tex`, `paper/sections/{method,experiments,problem_formulation,related_work,limitations}.tex`, `paper/refs.bib`.
- Code: `notebooks/stage1_plate_detector_vi.ipynb` (`match_image`, `score_predictions`, `sweep_validation`, `write_summary`, `recall_by_width`, `measure_speed`), `scripts/build_stage1_dataset.py`, `src/lpr/stage1_dataset.py`, `src/lpr/review/suggest.py`, `src/lpr/review/README.md`, `scripts/demo.py`, `src/lpr/demo.py`.
- Số liệu V3 và YOLO26s/n ở đây được đối chiếu với repo/paper LaTeX; không có toàn bộ dataset và run outputs để tái kiểm chứng. Không chạy train hoặc app trong lần viết handoff này. Các số cạnh ngắn chưa có. Lời thoại, bố cục, phân công A/B là đề xuất; chưa tự ý chốt thay nhóm. Không sửa repo/paper.
