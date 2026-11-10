# CS2203-VLPR — Quy trình đề xuất tốt nhất: từ Stage 2 đến dataset đã xác minh

> Ngày: 08/11/2026. Hạn nộp: 27/11/2026 (code + slides + paper IEEEtran).
> Căn cứ: (1) `CS2203_VLPR_HANDOFF_FULL_SESSION_2026-11-07.md`, (2) `CS2203_VLPR_Annotation_Review_v1_1_20261108.md`, (3) notebook `VN_Plate_v4_2_Turbo_Resume_PerBatch.ipynb` (đã đọc `run_stage2`, `select_plate_frames`, `_s2_read_one`).
> Trạng thái: **đề xuất**. Con số quy mô và thời gian là giả định cần xác nhận ở pilot. Chưa có công cụ nào trong tài liệu này được lập trình.

---

## 1. Tóm tắt quyết định

| # | Quyết định | Lý do |
|---|---|---|
| 1 | **Mục tiêu nhãn thủ công: chỉ biển số** (`plate`), không gán xe, không gán ký tự | Mục tiêu là detector biển số tốt. Xe dùng COCO pretrained; ký tự dùng pseudo-label Stage 3 |
| 2 | **Dừng pipeline ở Stage 2.** Bỏ Stage 3 và `export` cho toàn bộ video; chỉ chạy Stage 3 trên crop val/test sau khi gán nhãn | Export copy hàng chục nghìn JPG qua Drive và tạo `dataset_draft` mà quy trình này không dùng. Tiết kiệm nhiều giờ Drive I/O |
| 3 | **Không sửa v4.2 đang chạy.** Mọi công cụ mới là notebook hậu xử lý độc lập, chỉ đọc Stage 1/2 | Tránh phá checkpoint và signature |
| 4 | **Chọn mẫu sau, không xóa gì.** Dựng manifest từ `plates.json`, chọn ~2.000 frame theo camera | Stage 2 hiện lưu quá nhiều frame gần trùng; chọn lại rẻ hơn chạy lại |
| 5 | **Train chọn theo độ khó, val/test chọn ngẫu nhiên phân tầng** từ pool Stage 1 | Tránh đánh giá lệch; đo được recall biển bị sót |
| 6 | **CVAT + pre-annotation**, quy trình "duyệt, không vẽ" | Nhanh nhất cho 2 người trong 1 tuần |
| 7 | **Self-training giữa tuần:** train v0 trên ~500 frame đã duyệt, pre-annotate lại phần còn lại | Giảm thời gian/frame ở nửa sau |
| 8 | **Quản lý dữ liệu tối giản:** `manifest.csv` + `review_status.csv`, ID ổn định | Đủ truy vết, không cần `DONE.json`/checksum/Gallery |

---

## 2. Điều rút ra từ ba file

### 2.1. Hồ sơ bàn giao
- Dữ liệu nằm ở `MyDrive/CV_dataset/preprocessing/v4/`, mỗi video có `<video_id>/<sig>/`.
- Stage 2 đang chạy dở (snapshot 07/11: video ~78/519, ~1,25 giây/frame trên T4). Chưa có thống kê tổng.
- Nhãn hiện là pseudo-label, AABB (XYXY), chưa phải OBB.
- Nút thắt là Drive I/O, không phải GPU.
- Tên video dạng `12h.16.9.22.mp4` cho thấy nhiều clip cùng camera theo giờ/ngày.

### 2.2. File quy trình v1.1
- Mạnh ở tính toàn vẹn: ID ổn định, chống leakage, audit Stage 1, không gọi pseudo-label là GT, `approved` chỉ khi đã kiểm tra toàn frame.
- Nặng so với nguồn lực: Gallery tự viết, nhóm A/B/C, dedup bằng embedding, `review_batches/` + checksum + `DONE.json`.
- Rủi ro lệch: nhóm A/B/C chọn theo độ khó, không phù hợp cho val/test.

### 2.3. Notebook v4.2 (phát hiện từ code)
- Stage 2 đọc lại JPG Stage 1, **mã hóa lại JPEG q96 và ghi thêm một bản** vào `stage2/.../frames/`, đồng thời ghi `plate_crops/` ra Drive.
- `scenes` (detection mọi frame có biển) chỉ nằm trong `progress.json` rồi bị bỏ; `plates.json` chỉ giữ frame được chọn (tối đa 2 frame/track, cách nhau ≥ 0,8 giây).
- `S2_READ_WORKERS = 2`.
- Export copy ảnh/nhãn sang `dataset_draft` qua Drive.

---

## 3. Quy trình đề xuất

```text
Stage 1 (đã có)  ──►  Stage 2 (v4.2, tiếp tục chạy, KHÔNG sửa)
                              │
                              │  cắt: không chạy Stage 3 / export cho cả tập
                              ▼
P0  Manifest        đọc plates.json của các video đã xong (chỉ JSON)
                              ▼
P1  Chọn mẫu        train ~1.400 (theo độ khó, trải đều camera)
                    val/test ~600 (ngẫu nhiên phân tầng, lấy từ pool Stage 1)
                              ▼
P2  Chuẩn bị batch  copy ảnh được chọn Drive → SSD (1 lượt), tạo pre-annotation,
                    đóng gói task 100 frame
                              ▼
P3  CVAT            duyệt/sửa nhãn, 2 người chia camera
                              ▼
P4  Kiểm tra chéo   15% train + 100% val/test
                              ▼
P5  Xuất            dataset_verified/ (plate_detection) + split theo video
                              ▼
P6  Stage 3 + OCR   chỉ trên crop val/test, sửa text bằng tay (~300–500 crop)
                              ▼
P7  Train / đánh giá
```

### P0 — Manifest (chỉ đọc JSON)
- Đọc `plates.json` của các video có `done.json` hợp lệ. Không glob ảnh.
- Video có nhiều signature: lấy signature hợp lệ mới nhất.
- `sample_id = {video_id}_f{frame_index:09d}`, kèm `video_source`, `camera`, `stage1_sig`, `stage2_sig`, số plate dự đoán, `quality`, vị trí ảnh.
- `camera`: suy từ tên video/thư mục; xác nhận thủ công với một vài video.

### P1 — Chọn mẫu
- **Chia split theo video/camera trước**, rồi mới chọn frame trong từng split.
- **Train (~1.400 frame):** mỗi video có giới hạn số frame; lọc trùng bằng pHash trên ảnh thu nhỏ; ưu tiên frame khó (quality/confidence thấp, biển nhỏ), vẫn giữ một phần frame dễ.
- **Val/test (~600 frame):** ngẫu nhiên phân tầng theo camera, lấy từ **pool Stage 1** (không chỉ frame Stage 2 giữ). Nhờ vậy biển bị detector bỏ sót vẫn được gán và đo được recall. Với frame Stage 1 không có detection, chạy detector biển số trong notebook chuẩn bị để tạo pre-annotation.
- Giữ ~5–10% frame âm tính thật (không có biển thuộc phạm vi) trong train.
- Sau khi chọn: lập danh sách `selected` / `deferred` kèm lý do, không xóa nguồn.

### P2 — Chuẩn bị batch (giảm Drive I/O)
- Mỗi ảnh được chọn chỉ **copy từ Drive một lượt** về `/content/vlpr_review_work/` (SSD Colab); thumbnail, hash, đóng gói đều làm trên SSD.
- Crop biển số cắt trên SSD khi cần, không đọc lại từ Drive.
- Đóng gói task 100 frame; pre-annotation từ bbox Stage 2 (hoặc detector mới cho pool Stage 1).
- Đồng bộ kết quả về Drive theo batch, không ghi từng thao tác.
- Thử tăng số luồng đọc (8–16) và đo trước khi cố định; có rate limit Drive.

### P3 — Gán nhãn trên CVAT
- Pilot 50 frame cả hai cùng gán (xem mục 5).
- Loại nhãn: OBB thật nếu pilot cho phép (xoay box nghiêng từ pre-annotation); nếu hơn ~60 giây/frame thì AABB.
- Export bằng định dạng giữ được thông tin xoay (ví dụ CVAT XML), rồi tự chuyển sang YOLO-OBB. Cần kiểm tra ở pilot xem CVAT bản đang dùng có xuất thẳng YOLO-OBB không.
- Cách thao tác nhanh và quy tắc gán nhãn: xem `LABELING_PLAN_AND_FAST_MANUAL_ANNOTATION_2026-11-08.md`.

### P4 — Kiểm tra chéo
- Mỗi người nhận một nửa camera; người kia kiểm tra chéo 15% train (ưu tiên frame sửa nhiều) và **100% val/test**.
- Tỷ lệ lỗi cao thì mở rộng kiểm tra và chỉnh lại quy tắc.
- Mỗi frame có dòng trạng thái: `unreviewed` / `approved` / `needs_fix` / `rejected`, kèm người gán, người kiểm tra, ghi chú.

### P5 — Xuất `dataset_verified/`
```text
dataset_verified/
├── manifest.csv
├── review_status.csv
├── plate_detection/
│   ├── images/{train,val,test}/
│   ├── labels/{train,val,test}/
│   └── data.yaml
└── quality_report.md
```
- Đường dẫn ghi phải nằm dưới `CV_dataset/preprocessing/v4/dataset_verified/`; kiểm tra tuyệt đối không ghi vào gốc MyDrive.
- Kiểm tra leakage: không có video/camera/clip liên tiếp xuyên train–val–test.

### P6 — OCR/ký tự (chỉ val/test)
- Chạy Stage 3 trên crop val/test, người sửa chữ đọc được; ký tự không đọc được ghi `?`.
- `predicted_text` và `corrected_text` luôn tách riêng; không dùng regex đoán ký tự.

---

## 4. Lịch (hôm nay 08/11)

| Ngày | Việc | Đầu ra |
|---|---|---|
| 08–09/11 | Chốt quy tắc, viết notebook P0–P2, pilot 50 frame | Manifest, quy tắc v1, số đo giây/frame |
| 10–14/11 | Gán nhãn P3, ~350–400 frame/ngày cho cả nhóm | ~1.800–2.000 frame đã duyệt |
| ~13/11 | Train v0 trên ~500 frame đã duyệt, pre-annotate lại phần còn lại | Giảm thời gian/frame |
| 15/11 | P4 kiểm tra chéo, P5 xuất dataset, kiểm tra leakage | `dataset_verified` |
| 16–22/11 | P6 OCR val/test, train, đánh giá, ablation; viết phần phương pháp/dataset trong lúc chờ | Kết quả, bảng số liệu |
| 23–27/11 | Paper IEEEtran, slides, đóng gói code | Nộp đủ 3 phần |

**Mốc cắt Stage 2:** nếu đến ~11/11 Stage 2 chưa xong hết 519 video, dừng chạy tiếp ở mức phủ đủ camera/ngày-đêm rồi chọn mẫu trên phần đã có. Không đợi hết để không trễ lịch.

---

## 5. Pilot (09/11) — tiêu chí quyết định

1. Chọn 50 frame đa dạng; cả hai cùng gán.
2. Đo: giây/frame, tỷ lệ box giữ/sửa/xóa/thêm, IoU giữa hai người, thời gian import/export CVAT.
3. Quyết định:
   - OBB hay AABB (ngưỡng ~60 giây/frame).
   - Ngưỡng kích thước biển tối thiểu N.
   - Có tăng/giảm số frame mục tiêu không.
4. Chỉ sau pilot mới chạy hàng loạt.

---

## 6. Rủi ro và cách xử lý

| Rủi ro | Cách xử lý |
|---|---|
| Stage 2 chưa xong kịp | Mốc cắt 11/11; chọn mẫu trên phần đã xong, đảm bảo đủ camera |
| Drive I/O chậm khi chuẩn bị batch | Copy một lượt, làm mọi thứ trên SSD, đo MB/s ở pilot |
| CVAT free giới hạn task/dung lượng | Kiểm tra ở pilot; chia nhỏ task, xóa task cũ sau khi export; phương án dự phòng là CVAT tự host hoặc công cụ khác |
| Hai người gán không nhất quán | Quy tắc một trang + IoU ở pilot + kiểm tra chéo |
| Val/test lệch | Chọn ngẫu nhiên phân tầng, không theo độ khó |
| Leakage giữa train/val/test | Chia theo video/camera, kiểm tra clip liên tiếp |
| Nhãn OBB giả | Chỉ gọi là OBB khi box thực sự được xoay và xác minh |
| Colab reset mất file SSD | Chỉ coi Drive/CVAT là nơi lưu bền; đồng bộ theo batch |
| Không kịp 3 tuần | Lịch có đệm; viết tài liệu song song với train |

---

## 7. Việc cần chốt
- [ ] Đồng ý bỏ Stage 3/export cho cả tập (chỉ Stage 3 cho val/test).
- [ ] Số video Stage 2 đã xong và phân bố camera.
- [ ] OBB hay AABB (quyết định sau pilot).
- [ ] Quy mô mục tiêu: 2.000 frame (1.400/300/300) có hợp lý không.
- [ ] Ai phụ trách nhóm camera nào.

## 8. Việc tiếp theo
1. Notebook P0–P2: manifest, chọn mẫu, chuẩn bị batch SSD, pre-annotation.
2. Gói pilot 50 frame cho CVAT.
3. Cập nhật quy tắc gán nhãn sau pilot.
