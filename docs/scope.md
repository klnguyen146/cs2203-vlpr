# Scope

**Input:** một ảnh chụp, có thể thấy một hoặc nhiều biển số Việt Nam.

**Output:**
- Stage 1: vị trí của **tất cả** biển số detect được trong ảnh (một oriented bounding box -- OBB, 4 đỉnh -- mỗi biển).
- Stage 2: với mỗi biển đã crop, chuỗi ký tự (0–9, A–Z) đọc được; nếu model không đủ tin cậy để đọc, output `"unrecognize"` thay vì một chuỗi sai.
  - Tiêu chí "unrecognize" (tạm thời): confidence dưới một threshold. Giá trị threshold cụ thể và có cần thêm tiêu chí khác (ví dụ số ký tự không hợp lệ) hay không — **chốt sau khi làm xong Phase 2**.
- Final output: danh sách chuỗi biển số theo từng box, ví dụ `["30A12345", "unrecognize"]`.

**Out of scope:** biển đặc biệt (quân đội, ngoại giao...), video.

Hệ quả của scope này:
1. Khi lọc dataset Phase 1: **không lọc theo số biển/ảnh** — giữ nguyên toàn bộ box plate có trong label, ảnh 1 biển hay nhiều biển đều dùng để train/test.
2. Khi build dataset Phase 2: ảnh biển không có ground-truth text đáng tin (quá mờ, không đọc được bằng mắt) vẫn bị loại khỏi tập train/test như cũ — khác với "unrecognize" lúc inference, đây là vấn đề thiếu nhãn chứ không phải quyết định của model.
3. Khi inference: chạy Stage 2 độc lập cho từng box Stage 1 tìm được, không còn bước chọn "box to và rõ nhất".
4. Khi báo cáo: nêu rõ tiêu chí unrecognize đã chọn và trade-off precision/recall đi kèm.
