# HANDOFF — Automatic Pre-labeling Pipeline
## CS2203-VLPR | Gán nhãn tự động sơ bộ

## 1. Mục tiêu

- Giảm thời gian và công sức gán nhãn thủ công.
- Ưu tiên Recall cao, hạn chế bỏ sót biển số.
- Chấp nhận FP ở mức có thể kiểm soát.
- Mỗi biển số vật lý tương ứng đúng một bounding box trong GT.
- AI chỉ đề xuất nhãn, con người quyết định Ground Truth.

## 2. Mô hình sử dụng

**Morse YOLO11s:**
- Kiến trúc YOLO11s của Ultralytics.
- Đã được fine-tune chuyên biệt cho phát hiện biển số.
- Sử dụng nguyên pretrained weights, không train lại.
- Chỉ phục vụ giai đoạn xây dựng dataset.

Nguồn: https://github.com/morsetechlab/Yolov11-License-Plate-Detection

**Mô hình nghiên cứu chính:** YOLO26.

## 3. Pipeline

```text
Ảnh gốc
    ├── Full-frame Inference
    └── Sliding Window
         ├── Original Tile
         ├── Horizontal Stretch
         ├── Keystone Left
         └── Keystone Right
                ↓
        Morse YOLO11s
                ↓
        Inverse Transformation
                ↓
        Merge & Deduplication
                ↓
        Pseudo-labels
                ↓
        Human Review
                ↓
        Verified Ground Truth
                ↓
        YOLO26 Training
```

## 4. Các kỹ thuật và thông số

| Kỹ thuật | Thông số | Mục đích |
|---|---|---|
| Full-frame | imgsz=1536 | Quan sát toàn ảnh |
| Sliding Window | 640×640 | Hỗ trợ phát hiện biển nhỏ |
| Overlap | 25% | Hạn chế cắt mất biển tại biên tile |
| Tile inference | imgsz=960 | Tăng kích thước đối tượng đầu vào |
| Horizontal Stretch | ×1.5 | Thay đổi tỷ lệ hình học |
| Keystone | Trái/phải, 0.20 | Hỗ trợ biển nhìn chéo |
| Confidence | 0.10 | Hạn chế bỏ sót |
| NMS IoU | 0.60 | Loại trùng trong từng inference |
| Merge IoU | 0.45 | Loại trùng giữa các inference |

Deduplication còn sử dụng khoảng cách tâm bounding box, tỷ lệ kích thước và mức độ bao chứa (containment).

## 5. Giải thích các kỹ thuật

### Full-frame Inference
Dự đoán trên toàn bộ ảnh, giữ được thông tin ngữ cảnh.

### Sliding Window
Chia ảnh thành nhiều vùng nhỏ chồng lấn nhau. Mỗi vùng được resize và đưa vào mô hình riêng. Giúp biển số nhỏ chiếm nhiều pixel hơn ở đầu vào model.

### TTA (Test-Time Augmentation)
Tạo nhiều phiên bản biến đổi của cùng một ảnh khi suy luận. Sử dụng cùng một mô hình để dự đoán trên các phiên bản đó. Không cập nhật trọng số.

### Inverse Transformation
Quy đổi bốn góc bounding box từ ảnh biến đổi về hệ tọa độ ảnh gốc bằng phép biến đổi ngược.

### Deduplication
Loại bỏ các bounding box dư thừa được tạo ra do nhiều lượt inference phát hiện cùng một biển số.

### Human Review
Người gán nhãn phải:
- Xóa FP.
- Bổ sung FN.
- Chỉnh sửa tọa độ bounding box.
- Xóa duplicate.
- Kiểm tra toàn bộ ảnh.
- Đảm bảo một biển số vật lý có đúng một bbox.

---

# CÂU HỎI PHẢN BIỆN

## Q1. Tại sao không gán nhãn thủ công hoàn toàn?
Gán nhãn thủ công tốn nhiều thời gian và công sức. AI giúp đề xuất trước vị trí biển số để người gán nhãn tập trung vào kiểm tra, chỉnh sửa và bổ sung.

## Q2. Tại sao chọn Morse YOLO11s?
Đây là mô hình đã được fine-tune chuyên biệt cho phát hiện biển số, có trọng số công khai. Nhóm có thể tận dụng trực tiếp mà không cần huấn luyện mô hình hỗ trợ gán nhãn từ đầu.

## Q3. Tại sao không fine-tune Morse YOLO11s luôn?
Hoàn toàn có thể và đây là một hướng Transfer Learning hợp lý vì mô hình đã học đặc trưng biển số.

Tuy nhiên, nhóm lựa chọn YOLO26 vì:
- STAL: hướng đến cải thiện việc học vật thể nhỏ.
- End-to-End NMS-Free: hỗ trợ phát hiện không cần NMS.
- Loại bỏ DFL, đơn giản hóa quá trình hồi quy bbox.
- Phù hợp với định hướng triển khai thời gian thực.

Không khẳng định YOLO26 tốt hơn Morse YOLO11s nếu chưa có thực nghiệm đối chứng.

## Q4. Tại sao sử dụng cả Full-frame và Sliding Window?
Full-frame giữ được ngữ cảnh toàn ảnh. Sliding Window giúp tăng kích thước biểu diễn của biển số nhỏ tại đầu vào mô hình. Hai phương pháp bổ trợ nhau nhằm hạn chế FN.

## Q5. Tại sao chọn tile 640 và inference 960?
Hệ số phóng đại: `960 / 640 = 1.5`.

Biển số có cạnh ngắn 4 px trong tile sẽ có kích thước khoảng 6 px sau resize. Điều này có thể giúp mô hình khai thác đặc trưng tốt hơn, nhưng không tạo ra thông tin mới. 640 và 960 là lựa chọn thiết kế, chưa chứng minh tối ưu.

## Q6. Tại sao overlap 25%?
Nếu các tile không chồng lấn, biển số nằm tại biên có thể bị cắt đôi và khó phát hiện. Overlap giúp tăng khả năng ít nhất một tile chứa toàn bộ biển số.

`Stride = 640 × (1 - 0.25) = 480 px`.

## Q7. Tại sao cần TTA?
Biển số trong thực tế có thể bị biến dạng hình học do góc nhìn của camera. Stretch và Keystone tạo thêm các phiên bản hình học để tăng cơ hội phát hiện biển số bị bỏ sót.

TTA không phải phương pháp khôi phục thông tin đã mất hoặc hiệu chỉnh chính xác từng biển số.

## Q8. TTA khác Data Augmentation như thế nào?
- Data Augmentation: biến đổi ảnh khi training, phục vụ quá trình học và cập nhật trọng số.
- TTA: biến đổi ảnh khi inference, tổng hợp dự đoán, không cập nhật trọng số.

## Q9. Đây có phải Ensemble không?
Không phải Model Ensemble theo nghĩa truyền thống. Pipeline chỉ sử dụng một mô hình Morse YOLO11s với cùng một bộ trọng số trên nhiều phiên bản ảnh. Tên phù hợp: Multi-view Inference + TTA.

## Q10. Tại sao confidence thấp đến 0.10?
Mục tiêu của pre-labeling là giảm FN. FP thường dễ xử lý vì AI đã đánh dấu vị trí. FN khó xử lý hơn vì người gán nhãn phải tự tìm biển số bị bỏ sót trong toàn bộ ảnh. Do đó, nhóm ưu tiên Recall thay vì Precision.

## Q11. NMS IoU 0.60 và Merge IoU 0.45 khác gì?
- NMS IoU: loại trùng trong từng lượt inference.
- Merge IoU: loại trùng giữa nhiều lượt inference sau khi đã quy đổi bbox về ảnh gốc.

Đây là hai bước xử lý khác nhau.

## Q12. Tại sao cần Inverse Transformation?
Bounding box trên tile đã biến đổi không sử dụng cùng hệ tọa độ với ảnh gốc. Cần biến đổi ngược bốn góc bbox, cộng offset tile và giới hạn tọa độ trong ảnh gốc trước khi hợp nhất.

## Q13. Deduplication có đảm bảo một biển một bbox?
Không đảm bảo tuyệt đối. Các quy tắc hình học có thể bỏ sót một số duplicate hoặc gộp nhầm hai biển số nằm gần nhau. Human Review vẫn là bước bắt buộc.

## Q14. Pseudo-label có phải Ground Truth không?
Không. Pseudo-label là nhãn do AI đề xuất. Chỉ sau khi con người kiểm tra, sửa lỗi và xác nhận thì mới được sử dụng làm Ground Truth.

## Q15. Biển số quá nhỏ có bị loại bỏ không?
Pipeline v6.4 loại proposal có cạnh ngắn dưới 3 px sau khi quy đổi về ảnh gốc. Tuy nhiên, đây chỉ là bộ lọc proposal tự động, không phải chính sách gán nhãn GT.

Nếu người gán nhãn xác định được biển số thật thì vẫn phải gán nhãn, kể cả biển số rất nhỏ. Không áp ngưỡng 20 px để loại GT hợp lệ.

## Q16. Pipeline này có cần chạy real-time không?
Không. Đây là pipeline chuẩn bị dữ liệu offline. Ưu tiên chất lượng proposal và giảm công gán nhãn hơn tốc độ inference. YOLO26 mới là mô hình hướng đến triển khai thực tế.

## Q17. Tại sao không dùng pipeline TTA và Tiling cho YOLO26 khi triển khai thực tế?
Hoàn toàn có thể sử dụng, nhưng sẽ tăng chi phí tính toán do phải inference nhiều lần trên mỗi ảnh. Cần đánh giá sự đánh đổi giữa Recall và FPS trước khi quyết định triển khai.

## Q18. AI gán nhãn sai có ảnh hưởng model YOLO26 không?
Có, nếu nhãn sai không được kiểm duyệt. FP, FN và bbox sai có thể tạo label noise, ảnh hưởng chất lượng học của YOLO26. Do đó, nhóm không dùng trực tiếp pseudo-label làm GT mà bắt buộc thực hiện Human Review.

## Q19. Làm sao tránh thiên lệch từ Morse YOLO11s?
Người gán nhãn không chỉ kiểm tra các box AI đề xuất mà phải quan sát toàn bộ ảnh để tìm các biển số bị sót. Không phụ thuộc vào confidence của AI để quyết định Ground Truth.

## Q20. Đây có phải Active Learning không?
Chưa đủ điều kiện để gọi là Active Learning. Tên chính xác hơn là Model-assisted Annotation hoặc Human-in-the-loop Annotation. Active Learning thường có thêm cơ chế chủ động lựa chọn mẫu dựa trên uncertainty hoặc informativeness.

## Q21. Đóng góp của nhóm nằm ở đâu?
- Thiết kế pipeline hỗ trợ gán nhãn tự động.
- Kết hợp Full-frame, Sliding Window và Geometric TTA.
- Xây dựng cơ chế quy đổi và loại trùng bbox.
- Xây dựng dataset biển số trong giao thông Việt Nam.
- Huấn luyện và đánh giá YOLO26.
- Phân tích khả năng phát hiện biển số siêu nhỏ.

Nhóm không tuyên bố phát minh kiến trúc YOLO mới.

## Q22. Các kỹ thuật trên có thực sự cải thiện Recall?
Đó là mục tiêu thiết kế của pipeline. Nếu muốn chứng minh bằng thực nghiệm, cần Ablation Study:
- Full-frame only.
- Full-frame + Sliding Window.
- Full-frame + Sliding Window + TTA.

Đánh giá trên cùng tập GT đã kiểm duyệt. Không khẳng định mức cải thiện định lượng nếu chưa có benchmark.

---

# LỜI THUYẾT TRÌNH (45–60 GIÂY)

Để giảm công sức xây dựng dataset, nhóm sử dụng mô hình Morse YOLO11s đã được huấn luyện chuyên biệt cho bài toán phát hiện biển số.

Nhóm kết hợp Full-frame Inference, Sliding Window và Test-Time Augmentation nhằm tăng cơ hội phát hiện các biển số nhỏ hoặc bị biến dạng do góc nhìn.

Các bounding box được quy đổi về tọa độ ảnh gốc và loại bỏ trùng lặp.

Pipeline ưu tiên Recall để hạn chế bỏ sót biển số, chấp nhận một lượng False Positive có thể kiểm soát.

Tuy nhiên, kết quả AI chỉ là nhãn sơ bộ. Người gán nhãn phải kiểm tra, xóa nhãn sai, bổ sung nhãn thiếu và chỉnh sửa bounding box trước khi sử dụng làm Ground Truth để train YOLO26.

---

# TỪ KHÓA CẦN NHỚ

- Pre-labeling: Gán nhãn sơ bộ.
- Pseudo-label: Nhãn đề xuất.
- Ground Truth: Nhãn chuẩn đã xác minh.
- Sliding Window: Cửa sổ trượt.
- TTA: Test-Time Augmentation.
- Keystone: Biến đổi phối cảnh.
- Inverse Transformation: Biến đổi tọa độ ngược.
- Deduplication: Loại bỏ trùng lặp.
- Human-in-the-loop: Con người tham gia kiểm duyệt.
- Transfer Learning: Học chuyển giao.
- Ablation Study: Thực nghiệm loại bỏ thành phần.
- Recall-oriented Pipeline: Pipeline ưu tiên Recall.

# GIỚI HẠN CẦN THỪA NHẬN

- Các hyperparameter chưa được chứng minh tối ưu.
- Chưa có benchmark riêng cho từng thành phần.
- Chưa chứng minh YOLO26 vượt trội Morse YOLO11s.
- Deduplication không đảm bảo loại trùng tuyệt đối.
- Chất lượng GT phụ thuộc quá trình kiểm duyệt.
- Thông số dựa trên cấu hình v6.4 đã chốt, chưa xác minh lại runtime cuối cùng.

# THÔNG ĐIỆP CỐT LÕI

**AI proposes. Humans verify. YOLO26 learns.**

AI đề xuất nhãn. Con người xác minh nhãn. YOLO26 học từ nhãn đã được xác minh.
