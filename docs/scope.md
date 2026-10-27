# Scope

**Input:** một ảnh chụp, có thể có một hoặc nhiều biển số Việt Nam.

**Output:**
- **Stage 1:** toạ độ của **tất cả** biển detect được, mỗi biển là một OBB (4 đỉnh) kèm confidence. Ảnh crop và ảnh vẽ box đều sinh ra từ toạ độ này, không phải output chính.
- **Stage 2:** với mỗi biển (đã crop và nắn thẳng theo OBB), trả về chuỗi ký tự (0–9, A–Z). Nếu không đủ tin cậy thì trả `"unrecognize"` thay vì một chuỗi sai.
  - Tiêu chí "unrecognize" (tạm thời): confidence dưới một threshold. Giá trị threshold cụ thể và có cần thêm tiêu chí khác (ví dụ chuỗi không khớp định dạng biển VN) hay không: **chốt sau khi làm xong Phase 2**.
- **Final output:** danh sách chuỗi biển theo từng box, ví dụ `["30A12345", "unrecognize"]`.

**Out of scope:** biển đặc biệt (quân đội, ngoại giao...), video.

Hệ quả của scope này:
1. Khi lọc dataset Phase 1: **không lọc theo số biển/ảnh**. Giữ nguyên toàn bộ box plate có trong label, ảnh 1 biển hay nhiều biển đều dùng để train/test.
2. Khi build dataset Phase 2: ảnh biển không có ground-truth text đáng tin (quá mờ, người cũng không đọc được) bị loại khỏi tập train/test. Đây là vấn đề thiếu nhãn, khác với "unrecognize" lúc inference là quyết định của model.
3. Khi inference: chạy Stage 2 độc lập cho từng box Stage 1 tìm được, không có bước chọn "box to và rõ nhất".
4. Khi báo cáo: nêu rõ tiêu chí unrecognize đã chọn và trade-off precision/recall đi kèm.

**Giới hạn đã biết:**
- YOLO26-OBB dự đoán hình chữ nhật xoay, nên bước nắn chỉ khử được độ nghiêng, không khử được méo phối cảnh (biển chụp xiên thành hình thang).
- OBB không phân biệt được biển bị lật 180°, nên crop đưa sang Stage 2 có thể bị lộn ngược. Stage 2 cần tự xử lý.

## Để sau (làm khi còn thời gian)

- **Tăng cường ảnh trên crop trước Stage 2** (CLAHE, sharpen, gamma, super-resolution cho biển nhỏ). Chỉ giữ lại nếu ablation cho thấy có lợi, và phải áp dụng cả lúc train lẫn test. Không tiền xử lý cả ảnh trước Stage 1.
- **Nắn phối cảnh thật:** dự đoán 4 góc biển bằng YOLO26-pose (4 keypoint, dùng lại label 4 đỉnh) rồi homography.
- **Tập test "khó"** chia theo điều kiện (đêm, mờ, nghiêng > 15°, biển nhỏ) để báo cáo accuracy theo từng nhóm.
