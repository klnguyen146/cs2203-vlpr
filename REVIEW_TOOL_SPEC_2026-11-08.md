# CS2203-VLPR — Đặc tả công cụ duyệt nhãn biển số (Review Tool)

> Ngày: 08/11/2026. Hạn nộp: 27/11/2026.
> Trạng thái: **đặc tả đề xuất**, chưa lập trình, chưa kiểm thử. Các ngưỡng số là giả định, chốt sau pilot.
> Căn cứ: `CS2203_VLPR_HANDOFF_FULL_SESSION_2026-11-07.md`, `CS2203_VLPR_Annotation_Review_v1_1_20261108.md`, notebook `VN_Plate_v4_2_Turbo_Resume_PerBatch.ipynb`, cùng các tài liệu `STAGE2_LABELING_IDEAS_2026-11-08.md`, `LABELING_PLAN_AND_FAST_MANUAL_ANNOTATION_2026-11-08.md`, `BEST_PROCESS_PROPOSAL_2026-11-08.md`.

---

## 1. Mục đích và phạm vi

Công cụ giúp hai người duyệt nhanh nhãn biển số do Stage 2 sinh ra (pseudo-label), loại box sai, gắn cờ box cần sửa, phát hiện biển bị sót, rồi xuất `plates_verified.json` và nhãn YOLO.

**Công cụ là bộ lọc và gắn cờ, không phải công cụ vẽ nhãn đầy đủ.**
- Việc nhanh (loại dương tính giả, thêm box ngang trục, xác nhận) làm trong công cụ.
- Việc chậm (box xoay OBB, sửa phức tạp) chuyển sang CVAT.

**Ngoài phạm vi:** gán nhãn xe và ký tự bằng tay, sửa pipeline v4.2, thay thế CVAT.

---

## 2. Ràng buộc thiết kế

1. **Chạy cục bộ, offline** trên máy mỗi người, đọc ảnh đã tải về. Không đọc ảnh qua Drive mount trong lúc duyệt.
2. **Không sửa dữ liệu gốc.** `plates.json`, `done.json`, thư mục Stage 1/2/3 giữ nguyên. Kết quả ghi ra file mới.
3. **Hai người chạy song song,** mỗi người ghi file riêng, không ghi chung.
4. **Không xóa ảnh.** Dùng trạng thái trong CSV, không xóa file thật.
5. **Tự lưu tiến độ** sau mỗi hành động; thoát đột ngột không mất kết quả; có hoàn tác.
6. **Giữ ID ổn định:** `sample_id = {video_id}_f{frame_index:09d}`, `plate_id = {sample_id}_p{idx:03d}`.
7. **Không gọi pseudo-label là GT.** Nhãn chỉ là `approved` khi đã qua quy tắc ở mục 5.

---

## 3. Dữ liệu đầu vào

| Nguồn | Nội dung |
|---|---|
| `manifest.csv` | Danh sách frame đã chọn để duyệt (xem mục 8) |
| `plates.json` (mỗi video, mỗi `s2_sig`) | Bbox xe, bbox biển, `quality`, confidence, `crop_file` |
| Ảnh frame | JPG đã tải về SSD/máy cục bộ |
| Crop biển | `plate_crops/*.jpg` hoặc cắt tại chỗ từ frame |
| `characters.json` (Stage 3, tùy chọn) | Số ký tự đọc được, dùng làm tín hiệu chấm điểm |
| `assignments.csv` | `sample_id`, `camera`, `owner`, `role`, `split_source` |

---

## 4. Hai chế độ làm việc

### 4.1. Chế độ lưới crop (lọc dương tính giả)

- Hiển thị 30–50 crop mỗi trang, thứ tự theo điểm đáng nghi giảm dần (mục 6).
- Mỗi crop có ba trạng thái:

| Phím | Trạng thái | Ý nghĩa |
|---|---|---|
| `Y` | `keep` | Biển thật, box bao trọn |
| `N` | `false_positive` | Không phải biển, hoặc box chỉ chứa một phần quá nhiều |
| `F` | `needs_fix` | Biển thật nhưng box lệch/cắt ký tự/gộp hai biển, chuyển sang CVAT |
| `U` | `unsure` | Chưa chắc, không đoán; đưa vào buổi họp hằng ngày |

- Phím tắt khác: mũi tên chuyển ô, `Space` chọn cả hàng, `Z` hoàn tác, `PgDn/PgUp` chuyển trang.
- Chế độ "xác nhận ngoại lệ": nhóm điểm cao (rất có thể đúng) hiển thị trước để bấm chấp nhận hàng loạt, nhóm đáng nghi xem kỹ.

### 4.1b. Chế độ xử lý `unsure` (xem frame để quyết định luôn)

Mục đích: giải quyết các crop đã đánh `U` ngay bằng ngữ cảnh của cả frame, thay vì chờ họp hằng ngày.

- Công cụ có hàng đợi **"Unsure"** lấy mọi crop `U` của người đang duyệt. Có thể mở từ lưới crop (phím `V` trên một ô) hoặc duyệt lần lượt cả hàng đợi.
- Mỗi mục hiển thị:
  - Cả frame, **box đang xét tô nổi bật** (các box khác mờ đi), có thể phóng to/kéo vùng quanh box.
  - Bbox xe liên quan và các crop khác trong cùng frame.
  - Các crop cùng track ở frame khác (nếu có), để so sánh cùng một biển.
  - Thông tin hỗ trợ: confidence, kích thước, số ký tự Stage 3 đọc được (nếu có).
- Quyết định ngay trong màn hình này: `Y` (giữ) / `N` (loại) / `F` (sửa, chuyển CVAT). Kết quả **ghi đè** trạng thái `U` và lưu lại `resolved_from_unsure = true`.
- Phím `E` (escalate) chỉ dùng khi xem cả frame vẫn không thể quyết định: gán `ambiguous`, **tự loại khỏi tập test**, không cần họp. Đây là lối thoát duy nhất còn lại cho ca mơ hồ.
- Phím `Z` hoàn tác; có thể quay lại ca đã xử lý trong cùng phiên.
- Khi cần, một người có thể xem hàng đợi `ambiguous` của người kia để cho ý kiến, nhưng không bắt buộc họp.

Lưu ý về chất lượng:
- Bỏ họp hằng ngày thì quy tắc không còn được thống nhất qua trao đổi. Thay bằng: (a) tập hiệu chuẩn đo đồng thuận như mục 7; (b) cuối mỗi ngày xuất `unsure_report.csv` (số `U`, số chuyển thành `Y/N/F`, số `ambiguous`, ví dụ điển hình) để xem sau, không cần họp trực tiếp.
- Nếu tỷ lệ `U` hoặc `ambiguous` tăng cao thì quy tắc ở mục 5 đang chưa đủ rõ và cần sửa, dù không có buổi họp cố định.

### 4.2. Chế độ frame (kiểm tra cả ảnh, tìm biển bị sót)

- Hiển thị cả frame, vẽ bbox xe (màu xám) và bbox biển (màu theo trạng thái).
- **Xe không có box biển được tô viền cảnh báo.**
- **Danh sách kiểm tra theo xe:** mỗi xe bị cảnh báo phải được gán một lý do trước khi frame được `approved`:

| Giá trị | Ý nghĩa |
|---|---|
| `plate_drawn` | Đã vẽ hoặc chấp nhận box biển cho xe này |
| `no_plate_visible` | Xe quay mặt về camera, bị che, hoặc biển không hướng về camera |
| `plate_too_small` | Biển dưới ngưỡng kích thước |
| `ambiguous` | Không chắc, chuyển vào hàng đợi họp |

- Phím `M`: kéo chuột vẽ box biển bị sót (box ngang trục).
- **Gợi ý tự động:** chạy detector biển số với ngưỡng thấp (khởi điểm 0.05) trên crop xe chưa có box, phóng to crop. Kết quả hiển thị nét đứt, bấm `A` để chấp nhận.
- Phím `X`: xóa box đang chọn; `R`: chuyển trạng thái frame.
- Trạng thái frame:

| Trạng thái | Điều kiện |
|---|---|
| `approved` | Mọi biển ≥ ngưỡng kích thước đều có box, không còn box sai, mọi xe cảnh báo đã có lý do |
| `needs_fix` | Còn biển thiếu hoặc box cần sửa phức tạp (chuyển CVAT) |
| `rejected` | Ảnh không dùng được; ghi lý do (nhòe toàn bộ, trùng, không phù hợp) |

- **Frame mất hết crop ở chế độ lưới không được coi là ảnh nền.** Frame đó phải qua chế độ frame hoặc bị loại khỏi tập.
- Frame có quá nhiều xe thuộc `plate_too_small` không đưa vào tập test (nhãn sẽ không đầy đủ).

---

## 5. Quy tắc duyệt chung (bản nháp)

Chốt lại sau pilot 50 frame. Mỗi nhãn ghi `rule_version`.

| Tình huống | Quy tắc |
|---|---|
| Kích thước | Rộng ≥ 20 px: bắt buộc có nhãn. 12–20 px: gán nếu rõ ràng là biển. < 12 px: không gán (khớp `PLATE_MIN_WIDTH=12`) |
| Biển bị che | Giữ nếu thấy ≥ ~50% và chắc chắn là biển |
| Biển cắt ở mép ảnh | Giữ nếu còn ≥ ~50% |
| Biển 2 dòng | Một box bao cả hai dòng |
| Hai box trùng một biển (IoU > 0.5) | Giữ box ôm sát hơn, loại box còn lại |
| Độ chặt | Ôm sát mép biển; thừa nền không quá ~20% chiều rộng |
| Xe không thấy biển (ví dụ xe máy quay mặt về camera) | Không coi là bỏ sót |
| Xe tải, xe buýt, rơ-moóc | Có biển thì gán như xe khác |
| Không chắc ở bước lưới crop | Chọn `U`, không đoán; sau đó xử lý ở chế độ 4.1b (xem cả frame) |
| Vẫn không chắc sau khi xem cả frame | `E` (escalate): `ambiguous`, loại khỏi tập test |

Giới hạn `U` ≤ ~5% số crop mỗi người; vượt thì quy tắc đang chưa đủ rõ.

---

## 6. Tiêu chí chấm điểm và gắn cờ tự động

Các tiêu chí chỉ dùng để **ưu tiên thứ tự xem**, không tự quyết định đúng sai.

| Tiêu chí | Cách kiểm tra |
|---|---|
| Xe không có box biển | Xe đủ lớn, thuộc car/motorcycle/bus/truck, chưa có box biển nằm trong vùng xe |
| Box ngoài xe | Box biển không nằm trong hoặc sát bbox xe nào |
| Tỷ lệ cạnh bất thường | Rộng/cao ngoài khoảng hợp lý (ngưỡng chốt ở pilot) |
| Kích thước bất thường | Quá nhỏ (< 12 px) hoặc chiếm phần lớn bbox xe |
| Box trùng nhau | IoU > 0.5, hoặc một box trùm hai xe |
| Box bị cắt ở mép ảnh | Một phần nằm ngoài khung |
| Confidence thấp / detector bất đồng | Điểm thấp hoặc chỉ một model tìm thấy |
| Stage 3 đọc ký tự | ≥ 7 ký tự với độ tin cậy cao: nhiều khả năng là biển thật; 0 ký tự: nghi dương tính giả |
| Độ nét, độ sáng | Ảnh nhòe, tối hoặc chói đưa lên đầu hàng đợi |
| Frame gần trùng cùng track | Gom nhóm, hiển thị đại diện |
| Tỷ lệ biển/xe | Frame nhiều xe nhưng quá ít biển được ưu tiên |
| Nhất quán theo track | Biển có ở frame trước/sau nhưng thiếu ở frame này (chỉ làm được nếu có detection của mọi frame) |

---

## 7. Phân công hai người và hợp nhất

- Chia theo **camera/video**, xen kẽ trong mỗi camera bằng hash `video_id`; cân tải theo số biển dự đoán.
- Mỗi người ghi file riêng: `review_A.csv`, `review_B.csv`.
- Người kia kiểm tra chéo: ~15% train, **100% val/test**.
- **Tập hiệu chuẩn:** 50 frame pilot, cộng ~5% mỗi 2 ngày, cả hai gán độc lập để đo đồng thuận (đề xuất: ≥ 90% box khớp ở IoU ≥ 0.5 và IoU trung bình ≥ 0.8; dưới ngưỡng thì dừng, sửa quy tắc, gán lại tập hiệu chuẩn mới).
- **Không họp hằng ngày cho ca `U`:** mỗi người tự xử lý `U` bằng chế độ 4.1b. Chỉ ca `ambiguous` và các sai khác về tập hiệu chuẩn (IoU < 0.5, lệch số box) được xem qua `unsure_report.csv` / báo cáo đồng thuận, rồi ghi quy tắc mới vào `rules_vN` khi cần (có thể trao đổi bằng tin nhắn, không cần họp cố định).
- Ca `ambiguous`: loại khỏi tập test.

**Script gộp:** đọc `review_A.csv`, `review_B.csv`, kiểm tra không trùng `sample_id` (trừ tập hiệu chuẩn), không thiếu, không xung đột, rồi sinh `review_status.csv`.

---

## 8. Kiểm soát selection bias

Nguồn bias chính: Stage 1 chọn frame dễ thấy; Stage 2 chỉ giữ frame có plate proposal và chọn theo `quality`; nhãn nháp do chính detector tạo ra; người duyệt dễ chấp nhận box có sẵn (hiệu ứng neo).

Biện pháp công cụ phải hỗ trợ:

1. **Nguồn mẫu tách biệt:**
   - Train: chọn theo manifest, có thể ưu tiên frame khó.
   - Val/test: ngẫu nhiên phân tầng theo camera, ngày/đêm, số xe, kích thước xe, lấy từ **pool Stage 1**.
   - **Tập không thiên lệch ~100–150 frame lấy đều theo thời gian từ video gốc,** phân tầng theo camera, kể cả frame không có xe. Gán **từ đầu, không có pre-annotation**. Dùng để ước lượng recall gần end-to-end và đo hiệu ứng neo.
2. Công cụ có chế độ **"gán không pre-annotation"** (ẩn box nháp) cho tập không thiên lệch và tập hiệu chuẩn.
3. Manifest lưu `sample_source` (`train_selected`, `stage1_pool`, `raw_video`), `camera`, `quality`, để phân tích và cân trọng số sau.
4. **Báo cáo hai bộ số liệu:** một trên test lấy từ Stage 2, một trên test lấy từ Stage 1/video gốc. Khoảng cách giữa hai bộ là mức bias đo được.
5. Quality score và độ khó **không được dùng** để chọn val/test.
6. Ghi vào phần Limitations của paper: nhãn gốc từ detector pretrained, mẫu bị lọc bởi Stage 1/2, recall chỉ đo trên mẫu đã duyệt.

Lưu ý: pool Stage 1 vẫn bị lọc bởi detector xe và cách chọn track, nên chỉ đo được recall của Stage 2 so với Stage 1.

---

## 9. Đầu ra

```text
review_work/
├── manifest.csv
├── assignments.csv
├── review_A.csv / review_B.csv      # mỗi dòng: plate_id/sample_id, trạng thái, người duyệt, thời điểm, rule_version, ghi chú
├── review_status.csv                # sau khi gộp
├── plates_verified_A.json / _B.json # bản sao plates.json đã lọc theo quyết định
├── cvat_queue/                      # frame/box cần sửa (needs_fix, thiếu OBB)
├── labels_yolo/                     # nhãn AABB từ plates_verified
└── review_stats.json                # thống kê thời gian, tỷ lệ giữ/loại/sửa/thêm, đồng thuận
```

Đồng bộ lên Drive theo batch hoàn tất, ghi vào `dataset_verified/` dưới `CV_dataset/preprocessing/v4/`. Kiểm tra đường dẫn đích, không ghi vào gốc MyDrive.

**Nguyên tắc đồng bộ JSON:** script so tập `plate_id` còn lại sau duyệt với `plates.json`; plate không còn `keep` thì bỏ; frame hết plate thì loại khỏi tập (hoặc gắn cờ xem lại), không biến thành ảnh nền.

---

## 10. Công nghệ gợi ý

- Python + giao diện web local (Flask/FastAPI + HTML/JS canvas) hoặc OpenCV/Tkinter. Ưu tiên web local vì dễ hiển thị lưới và phím tắt, hai người dùng như nhau.
- Thumbnail tạo sẵn trên SSD; không `imread` từ Drive trong vòng lặp hiển thị.
- Chuyển box sang tọa độ gốc để xuất nhãn YOLO.
- Chạy detector hạ ngưỡng ở bước chuẩn bị (notebook Colab), lưu gợi ý vào file; công cụ chỉ đọc, không cần GPU lúc duyệt.

---

## 11. Thứ tự phát triển

1. Script manifest + chọn mẫu + gói ảnh/crop để tải về.
2. Chế độ lưới crop (`Y/N/F/U`) + lưu CSV + script đồng bộ JSON.
2b. Chế độ xử lý `unsure` (4.1b): xem frame có box nổi bật, quyết định `Y/N/F`, `E` để escalate, `unsure_report.csv`.
3. Chế độ frame: tô xe chưa có biển, danh sách kiểm tra theo xe, phím `M`.
4. Gợi ý box bằng detector hạ ngưỡng.
5. Chấm điểm và sắp xếp theo các tiêu chí tự động.
6. Chế độ ẩn pre-annotation + thống kê đồng thuận.
7. Script gộp hai người, xuất YOLO, hàng đợi CVAT.

---

## 12. Tiêu chí nghiệm thu

- [ ] Duyệt xong 50 frame pilot, đo được giây/frame và đồng thuận giữa hai người.
- [ ] Hoàn tác và tự lưu hoạt động; đóng và mở lại vẫn giữ trạng thái.
- [ ] Không ghi đè dữ liệu gốc; kiểm tra băm `plates.json` gốc không đổi.
- [ ] Mọi xe cảnh báo trong frame `approved` đều có lý do.
- [ ] Mọi crop `U` đều được xử lý thành `Y/N/F` hoặc `ambiguous`; không còn `U` khi xuất dataset.
- [ ] Script gộp báo đúng trường hợp trùng/thiếu `sample_id`.
- [ ] Nhãn YOLO xuất ra khớp tọa độ ảnh gốc (kiểm tra ngẫu nhiên bằng vẽ lại).
- [ ] Tập không thiên lệch được gán không có pre-annotation.

## 13. Việc cần chốt

- [ ] Công nghệ giao diện (web local hay OpenCV).
- [ ] Ngưỡng kích thước biển tối thiểu và tỷ lệ cạnh hợp lý.
- [ ] Có dùng Stage 3 làm tín hiệu chấm điểm không, và có chạy Stage 3 cho các frame được chọn không.
- [ ] Số frame tập không thiên lệch (100–150).
- [ ] Có cần `all_detections.json` để kiểm tra nhất quán theo track không (cần sửa v4.2 hoặc chạy lại).
