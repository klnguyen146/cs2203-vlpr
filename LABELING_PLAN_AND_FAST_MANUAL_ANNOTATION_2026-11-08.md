# CS2203-VLPR — Quy trình gán nhãn 1 tuần và cách gán nhãn thủ công nhanh

> Ngày: 08/11/2026. Hạn nộp: 27/11/2026.
> Trạng thái: **đề xuất**. Các con số (thời gian/frame, ngưỡng kích thước, quy mô) là giả định, cần xác nhận ở pilot.
> Tài liệu liên quan: `STAGE2_LABELING_IDEAS_2026-11-08.md`, `CS2203_VLPR_Annotation_Review_v1_1_20261108.md`.

---

## 1. So sánh hai hướng

| | File quy trình v1.1 | Đề xuất bổ sung |
|---|---|---|
| Điểm mạnh | ID ổn định, `DONE`/checksum theo batch, chống leakage, audit Stage 1 bị loại, không gọi pseudo-label là GT | Chỉ ra ghi trùng ở Stage 2, chọn theo camera, tách nguồn mẫu train với val/test, quy tắc phạm vi gán nhãn, vòng self-training |
| Nặng so với 1 tuần, 2 người | Gallery tự viết, nhóm A/B/C, dedup bằng embedding, `review_batches/` + checksum + `DONE.json` | Đối chiếu hai detector cần chạy lại inference |
| Điểm yếu | A/B/C chọn mẫu theo độ khó nên nếu dùng cho val/test thì đánh giá bị lệch. Không có quy tắc "biển nào thì gán" | Chưa có lịch cụ thể |

Kết luận: giữ phần toàn vẹn dữ liệu của v1.1, thêm cách chọn mẫu và quy tắc gán nhãn, cắt phần hạ tầng nặng.

---

## 2. Quy trình chốt

### Phạm vi nhãn thủ công
- Chỉ gán **biển số**, một class `plate`.
- Xe: dùng detector COCO pretrained, không gán tay.
- Ký tự: dùng pseudo-label Stage 3.
- Nội dung biển số: chỉ sửa text cho val/test (~300–500 crop) để đo end-to-end.

### Chọn mẫu (~2.000 frame, chia theo video/camera, không chia theo frame)
- **Train (~1.400):** theo manifest, giới hạn số frame mỗi video, lọc trùng bằng pHash.
- **Val/test (~600):** ngẫu nhiên phân tầng theo camera, lấy từ pool Stage 1 để biển bị sót cũng được gán và đo được recall. Không chọn val/test theo độ khó.

### Công cụ và loại nhãn
- CVAT với pre-annotation AABB từ Stage 2 (kiểm tra giới hạn gói free và khả năng xuất YOLO-OBB ở pilot).
- OBB thật: xoay các box nghiêng từ box có sẵn, không vẽ lại. Nếu pilot cho thấy hơn ~60 giây/frame thì quay về AABB.

### Phân công và kiểm tra
- Mỗi người nhận một nửa camera.
- Người còn lại kiểm tra chéo ~15% train và 100% val/test.
- Bất đồng được ghi vào trang quy tắc chung, không tranh luận từng ca.

### Quản lý dữ liệu tối giản
- `manifest.csv`: `sample_id`, `video_source`, `frame_index`, `split`, `camera`, `annotator`.
- `review_status.csv`: `sample_id`, `status` (`unreviewed`/`approved`/`needs_fix`/`rejected`), `reviewer`, `notes`.
- Ghi `DONE` theo batch bằng một dòng trong `review_status.csv`, không dùng checksum riêng.
- Không sửa `plates.json`, `done.json` hay thư mục Stage 1/2/3.

### Bỏ hẳn
Gallery tự viết, `DONE.json` và checksum phức tạp, dedup bằng embedding, nhóm A/B/C cho val/test.

---

## 3. Lịch

| Ngày | Việc |
|---|---|
| 09/11 | Chốt quy tắc gán nhãn, tạo manifest, pilot 50 frame cả hai cùng gán để đo thời gian và độ đồng thuận (IoU) |
| 10–14/11 | Gán nhãn, ~350–400 frame/ngày cho cả nhóm |
| ~13/11 | Train v0 trên ~500 frame đã duyệt để pre-annotate phần còn lại (chạy Colab song song) |
| 15/11 | Kiểm tra chéo, xuất `dataset_verified`, kiểm tra leakage |
| 16–22/11 | Train và đánh giá; viết phần phương pháp/dataset trong lúc chờ |
| 23–27/11 | Paper IEEEtran, slides, đóng gói code |

Ngân sách: 2 người × 7 ngày × ~3 giờ ≈ 42 giờ. Ở ~40 giây/frame được khoảng 3.800 frame, đủ cho mục tiêu 2.000 frame cộng thời gian kiểm tra chéo và sửa.

Rủi ro: Stage 2 chưa chạy xong thì pilot và chọn mẫu chỉ làm được trên các video đã xong; cần đủ đa dạng camera trước khi chốt mẫu.

---

## 4. Cách gán nhãn thủ công nhanh

### 4.1. Nguyên tắc thao tác
1. **Duyệt, không vẽ.** Pre-annotation đã có box. Việc chính là xác nhận, chỉnh, xóa, thêm. Vẽ mới từ đầu chỉ cho biển bị sót.
2. **Mỗi frame một lượt theo thứ tự cố định:**
   1. Nhìn cả frame, tìm biển bị sót (xe nào chưa có box).
   2. Xóa box sai (false positive).
   3. Chỉnh box lệch/xoay box nghiêng.
   4. Thêm box còn thiếu.
   5. Sang frame tiếp theo.
3. **Giới hạn thời gian:** quá ~60 giây/frame thì đánh dấu `needs_fix` hoặc ghi chú rồi chuyển, quay lại sau.
4. **Làm theo khối:** 25 phút gán, 5 phút nghỉ; batch 100 frame mỗi task để tải nhanh, dễ theo dõi.
5. **Dùng bàn phím, hạn chế chuột.** Phím tắt CVAT thường dùng (kiểm tra lại trong Settings > Shortcuts của bản đang dùng):
   - `N`: vẽ hình mới (`Shift+N` để lặp lại lần vẽ trước)
   - `F` / `D`: frame tiếp theo / trước (một số bản dùng mũi tên)
   - `Delete`: xóa đối tượng đang chọn
   - `Ctrl+C` / `Ctrl+V`: sao chép / dán hình
   - `Ctrl+S`: lưu
6. **Zoom vừa đủ:** cuộn chuột để phóng to vùng biển nhỏ, không phóng to cả frame.
7. **Bật chế độ ẩn nhãn/chỉ hiện viền** để thấy rõ ảnh phía dưới box.
8. **Nhờ pre-annotation tốt hơn dần:** sau ~500 frame đã duyệt, train v0 rồi dự đoán lại phần còn lại; thời gian/frame sẽ giảm.

### 4.2. Quy tắc gán nhãn (chốt trước khi bắt đầu)
Đây là bản nháp, cần chỉnh sau pilot.

| Tình huống | Quy tắc |
|---|---|
| Phạm vi | Gán biển nhìn thấy rõ có chiều rộng ≥ N px (N chốt ở pilot, khởi điểm ~20 px). Nhỏ hơn: không gán, không tính là lỗi |
| Biển bị che | Gán nếu nhìn thấy ≥ ~50% và xác định được là biển; ngược lại bỏ qua |
| Biển 2 dòng | Một box bao cả hai dòng |
| Độ chặt box | Ôm sát mép ngoài của biển (gồm viền), không chừa nền |
| Biển nghiêng | Xoay box theo cạnh biển (nếu dùng OBB) |
| Xe không có biển (ví dụ xe máy quay mặt về camera) | Không gán; không coi là bỏ sót |
| Mơ hồ | Ghi `ambiguous` trong `review_status.csv`, không đoán |
| Text OCR (chỉ val/test) | Nhập chữ đọc được; ký tự không đọc được ghi `?`, không đoán theo định dạng biển |

### 4.3. Pilot (09/11)
1. Chọn 50 frame đa dạng (ngày/đêm, thưa/đông xe, biển nhỏ/lớn).
2. Cả hai cùng gán 50 frame, tính IoU giữa hai bộ nhãn.
3. Đo giây/frame trung bình và tỷ lệ box bị sửa/xóa/thêm.
4. Đo thêm thời gian import lên CVAT và export về.
5. Chỉnh quy tắc 4.2, quyết định OBB hay AABB, rồi mới bắt đầu gán nhãn thật.

### 4.4. Thống kê thu thập khi gán (dùng cho phần dataset của paper)
- Số frame, số box mỗi class, số box được giữ/sửa/xóa/thêm.
- Thời gian trung bình mỗi frame.
- Độ đồng thuận (IoU) trên phần kiểm tra chéo.
- Tỷ lệ biển bị sót trong mẫu Stage 1 (đo recall của Stage 2).

---

## 5. Việc cần chốt
- [ ] OBB hay AABB (đề xuất OBB, điều kiện theo pilot).
- [ ] Số video Stage 2 đã xong và độ đa dạng camera.
- [ ] Có sửa nhãn ký tự bằng tay không (đề xuất chỉ sửa text val/test).
- [ ] Ngưỡng kích thước biển tối thiểu N.
- [ ] Số frame mục tiêu train/val/test.

## 6. Việc tiếp theo
1. Notebook tạo manifest và chọn mẫu train/val/test.
2. Gói pre-annotation cho CVAT (ảnh + nhãn từ Stage 2) cho pilot 50 frame.
3. Chạy pilot và cập nhật quy tắc 4.2.
