# CS2203-VLPR — Ý tưởng xử lý nhãn Stage 2, cấu trúc Drive, giảm frame, giảm I/O

> Ngày: 08/11/2026. Đối chiếu với `VN_Plate_v4_2_Turbo_Resume_PerBatch.ipynb` (đọc `run_stage2`, `select_plate_frames`, `_s2_read_one`) và `CS2203_VLPR_Annotation_Review_v1_1_20261108.md`.
> Trạng thái: **đề xuất**, chưa lập trình, chưa benchmark. Các con số quy mô là ước lượng.

---

## 0. Phát hiện từ code: Stage 2 đang ghi trùng dữ liệu

Trong `run_stage2` (v4.2):

1. Mỗi frame được chọn bị đọc lại từ Stage 1, **mã hóa lại JPEG q96** rồi ghi thêm một bản vào `stage2/<video_id>/<sig>/frames/`. Đây là bản sao của ảnh Stage 1, lại bị nén thêm một lần.
2. Crop biển số (`plate_crops/`, q97) cũng ghi ra Drive, dù tính lại được từ frame và bbox.
3. `scenes` giữ detection của **mọi** frame có biển (nằm trong `progress.json`), nhưng `plates.json` chỉ giữ frame được chọn. Phần còn lại bị bỏ đi sau khi video xong.
4. `S2_READ_WORKERS = 2`: đọc JPG qua Drive mount chỉ bằng 2 luồng.

Đây là gốc chung của vấn đề 1 (thư mục), 2 (quá nhiều frame) và 3 (nghẽn Drive).

---

## 1. Vấn đề 3 — nghẽn khi truy xuất Drive

| # | Ý tưởng | Ghi chú |
|---|---|---|
| 1 | **Không sao chép lại frame ở Stage 2.** `plates.json` chỉ trỏ về ảnh Stage 1 (`stage1_sig` + `file`). Crop cắt trên SSD khi export/review. | Bớt cả ghi frame lẫn ghi crop. Đổi đầu ra Stage 2 nên chỉ áp dụng cho video chưa chạy. |
| 2 | **Lưu `all_detections.json`** (bbox, quality, track của mọi frame có biển, không ảnh). | Không đổi signature. Việc chọn frame trở thành chính sách đổi được sau, không chạy lại model. |
| 3 | **Đóng frame vào shard `.tar`** (~200–500 ảnh) rồi tải cả shard về SSD. | Drive đọc 1 file lớn tốt hơn nhiều file nhỏ. Cần đo, vì lần đầu lấy ảnh từ mount vẫn tốn. |
| 4 | **Tăng `S2_READ_WORKERS`** (thử 8–16) khi vẫn đọc qua mount. | Đọc là I/O-bound. Cẩn thận rate limit (403) của Drive. |
| 5 | Chỉ đồng bộ về Drive theo batch hoàn tất, không ghi từng thao tác. | Đã có trong tài liệu v1.1. |

Chỉ đo xong (giây/video end-to-end, MB/s) mới quyết định kỹ thuật nào giữ lại.

---

## 2. Vấn đề 1 — cấu trúc thư mục Drive

- **Giữ nguyên layout** `<video_id>/<sig>/` của pipeline, không di chuyển.
- Thêm **một `manifest.jsonl` duy nhất**, dựng từ các `plates.json` (~519 file nhỏ, không đọc ảnh). Video có nhiều signature thì manifest chỉ lấy signature hợp lệ mới nhất.
- `dataset_verified/` **phẳng theo split**, đặt tên theo `sample_id = {video_id}_f{frame:09d}`, không lồng theo video.
- Ảnh và nhãn giữ ID ổn định; không dùng basename video làm khóa (nhiều video trùng tên ở thư mục khác nhau).

---

## 3. Vấn đề 2 — quá nhiều frame lưu ở Stage 2

Nguyên nhân: 7 ứng viên/track ở Stage 1 → 2 frame/track ở Stage 2 → track bị phân mảnh → nhiều frame gần trùng. Mục tiêu trong tài liệu là ~1.000–2.000 frame đã duyệt, thấp hơn nhiều so với lượng hiện có.

Cách giảm (**chọn lại sau khi chạy xong, không xóa gì**):

1. **Chọn theo camera.** Tên video (ví dụ `12h.16.9.22`) cho thấy nhiều clip cùng camera. Trong mỗi camera, dùng k-center greedy trên embedding thumbnail nhỏ (hoặc pHash) để lấy ảnh đa dạng, tốt hơn lọc trùng theo track.
2. **Tách nguồn mẫu train và val/test.**
   - Train: có thể chọn theo độ khó (hai detector bất đồng, confidence thấp, biển nhỏ, tối, chói).
   - Val/test: **lấy ngẫu nhiên phân tầng theo camera và video**. Nếu lấy mẫu khó cho val/test thì đánh giá bị lệch. Nhóm A/B/C trong tài liệu v1.1 có nguy cơ này nếu dùng cho val/test.
3. Giữ một số **frame âm tính thật** (không có biển trong phạm vi gán nhãn) để detector học phân biệt nền.

---

## 4. Xử lý nhãn Stage 2 cho hợp lý

1. **Quy tắc phạm vi gán nhãn trước khi bắt đầu.** Ví dụ chỉ gán biển có chiều rộng ≥ N px và đọc được; còn lại đánh `ignore`/`difficult`. Nếu thiếu, việc tìm biển bị sót không có điểm dừng và hai người sẽ gán không nhất quán.
2. **Dùng bất đồng giữa hai detector để phân luồng duyệt** (Phat và Morse, đã có trong pipeline):
   - Box cả hai model cùng tìm thấy: duyệt nhanh.
   - Box chỉ một model tìm thấy: kiểm tra kỹ.
   - Xe không có biển: kiểm tra kỹ. Xe máy quay mặt về camera hợp lệ không có biển, nên đây là trường hợp cần quy tắc riêng.
   - Cách này chỉ cần xem toàn frame ở các ca đáng nghi. Cần chạy lại inference hoặc lưu detection của model thứ hai.
3. **Vòng self-training.** Sau ~300 frame đã xác minh, fine-tune detector, dự đoán lại phần còn lại, rồi duyệt tiếp. Pre-annotation tốt hơn thì các lần duyệt sau nhanh hơn.
4. **OBB.** Xác minh AABB trước. Chỉ vẽ lại OBB thật cho các biển nghiêng hoặc khi cần train YOLO26-OBB. Không đổi tên nhãn AABB thành OBB.
5. Các nguyên tắc cũ vẫn giữ: pseudo-label không phải GT; `approved` chỉ khi đã kiểm tra toàn frame; `predicted_text` tách khỏi `corrected_text`; hai người kiểm tra chéo 10–20%.

---

## 5. Đề xuất triển khai

Pipeline v4.2 đang chạy ổn, nên **không dừng để sửa Stage 2 giữa chừng**. Đề xuất: chạy xong v4.2, rồi viết một **notebook hậu xử lý độc lập**:

1. Dựng `manifest.jsonl` từ các `plates.json` (chỉ đọc JSON).
2. Chọn lại frame theo camera (train theo độ khó, val/test ngẫu nhiên phân tầng).
3. Đóng frame đã chọn thành shard, staging lên SSD theo batch.
4. Chuẩn bị gói CVAT (ảnh + nhãn AABB pre-annotation), pilot 50–100 frame để đo thời gian.
5. Nếu cần đối chiếu hai detector thì chạy thêm inference trong notebook này.

Chỉ nếu muốn có `all_detections.json` và bỏ việc ghi trùng frame/crop ngay từ bây giờ thì phải sửa v4.2 (video chưa chạy mới được hưởng lợi, video đã `SKIP` giữ nguyên). Việc sửa không được đổi chữ ký checkpoint.

---

## 6. Việc cần chốt

- [ ] Giữ nguyên v4.2 đến khi chạy xong, hay sửa để thôi ghi trùng frame/crop cho video chưa chạy?
- [ ] Quy tắc phạm vi gán nhãn (kích thước biển tối thiểu, xử lý xe không có biển).
- [ ] Số frame mục tiêu cho train / val / test.
- [ ] Có dùng đối chiếu hai detector để phân luồng duyệt không.
