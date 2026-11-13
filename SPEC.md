# SPEC — cs2203-vlpr

Pipeline nhận diện biển số xe: Stage 1 detect biển, Stage 2 đọc ký tự trên crop biển.

## Pipeline notebook

4 notebook, mỗi notebook chạy độc lập trên một file `.ipynb`, không import hay mount từ file khác. Chạy trên Google Colab, mount Drive ngay trong notebook. Style chú thích (markdown và comment Python) theo `sam_reproduction_vi.ipynb`.

| # | Notebook | Nội dung | Trạng thái |
|---|---|---|---|
| 1 | Dữ liệu | Gộp, dedup, chia train/val/test cho Stage 1 | Đã chốt |
| 2 | Stage 1 | Train và đánh giá detector biển số | Đã chốt |
| 3 | Stage 2 | Train và đánh giá bộ đọc ký tự | Chưa chốt, bắt đầu sau khi có kết quả Stage 1 |
| 4 | End-to-end / demo | Chạy cả pipeline trên ảnh | Chưa chốt |

## 1. Notebook dữ liệu

- **Nguồn:** frame video giao thông (`data/stage2`, có thể bổ sung), nhãn YOLO xuất từ review tool. Mỗi nhãn là box thẳng (AABB), một class `plate`.
- **Đầu vào:** một thư mục đã merge sẵn trên Drive gồm `images/`, `labels/`, `data.yaml`, `dataset_index.csv` (có `split_source`, `camera`, `exclude_from_test`).
- **Dedup:** chạy trên toàn bộ dữ liệu trước khi chia.
- **Test:** lấy từ file danh sách `sample_id` do người dùng tự chọn, lưu trên Drive. Frame có `exclude_from_test` không được vào test.
- **Train/val:** chia 8:1 theo `split_source` (video gốc), không để frame cùng video rơi vào cả hai tập. Tỉ lệ tạm thời, hỏi lại khi có dữ liệu thật.

## 2. Stage 1 — detect biển số

- **Model:** YOLO26n, một class `plate`, box thẳng (AABB).
- **Train:** `imgsz=960`, 100 epochs, early stopping patience 20.
- **Augmentation:** mặc định Ultralytics, tắt flip ngang (`fliplr=0`).
- **Checkpoint:** lưu lên Drive để resume khi Colab ngắt phiên.
- **Metric:** mAP50, mAP50-95, precision, recall.

## 3. Stage 2 — đọc ký tự (chưa chốt)

- Hướng đã chọn: YOLO detect từng ký tự trên crop biển, train trên bộ ký tự biển số có sẵn.
- Bộ dữ liệu: chưa có, người dùng sẽ gửi tên/link.
- Metric tạm: accuracy ký tự và accuracy cả chuỗi.
- Các mục còn lại (model, cấu hình train, ghép ký tự thành chuỗi) chốt sau.

## Việc cần hỏi lại

- Sau khi có kết quả train: bộ metric đánh giá có phù hợp không.
- Khi có dữ liệu thật: tỉ lệ train/val.
- Khi bắt đầu Stage 2: tên/link bộ ký tự.
