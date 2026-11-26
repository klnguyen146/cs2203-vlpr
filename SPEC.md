# SPEC — cs2203-vlpr

Pipeline phát hiện biển số xe: chỉ còn Stage 1 (detect biển). Stage 2 (đọc ký tự) đã bỏ do không đủ thời gian trước hạn nộp 2026-11-27; tên "Stage 1" trong file/notebook/config giữ nguyên để không đổi đường dẫn.

## Pipeline notebook

Notebook train/đánh giá chạy độc lập trên một file `.ipynb`, không import hay mount từ file khác. Chỉ chạy trên Google Colab (fail-closed: thiếu Drive hoặc dataset thì dừng, không fallback sang local). Style chú thích (markdown và comment Python) theo `sam_reproduction_vi.ipynb`; quy ước này áp dụng cho các notebook pipeline dưới đây và thay cho quy ước notebook chung (local + Colab, không markdown hướng dẫn). Output được xoá (`nbstripout`) trước khi commit.

| # | Bước | Nội dung | Trạng thái |
|---|---|---|---|
| 1 | Dữ liệu (`scripts/build_stage1_dataset.py`) | Gộp, kiểm tra, dedup, chia train/val/test theo cảnh cho Stage 1 | Đã chốt (V3) |
| 2 | Stage 1 (`notebooks/stage1_plate_detector_vi.ipynb`) | Train, chọn ngưỡng trên val, đo test một lần | Đã chốt |
| 3 | Stage 2 | Train và đánh giá bộ đọc ký tự | Đã bỏ (hết thời gian) |
| 4 | Demo (`scripts/demo.py`) | App localhost: Stage 1 trên ảnh | Đã chốt |

## 1. Dữ liệu Stage 1

Dựng bằng `scripts/build_stage1_dataset.py` (logic ở `src/lpr/stage1_dataset.py`), chạy local, rồi nén nội dung thư mục `--out` thành `stage1_dataset.zip` và upload lên `MyDrive/cs2203-vlpr/stage1/`.

- **Nguồn:** thư mục frame video giao thông đã duyệt **toàn bộ frame** (bố cục `images/`+`labels/` hoặc `frames/`+`gt_labels/`), nhãn YOLO box thẳng (AABB), một class `plate`. File nhãn rỗng = frame nền đã xác minh. Ảnh chưa có file nhãn thì dừng, không đưa vào.
- **Không lọc box theo kích thước.** Chỉ xoá box vẽ trùng khít cùng một biển (IoU >= 0.999); cặp chồng nhiều (IoU >= 0.7) chỉ báo để người duyệt xem lại. Kích thước box chỉ dùng để báo cáo (nhóm <20 / 20-27 / >=28 px ảnh gốc).
- **Dedup:** trên toàn bộ dữ liệu trước khi chia: md5 trùng, hoặc dHash gần-trùng + bộ box khớp + cùng cảnh. Frame nền chỉ gộp khi md5 trùng.
- **Cảnh (`group`):** `video_id` trong `manifest.csv` nếu có, không thì tên frame bỏ hậu tố `_f<số>`/`_t<số>`; `--scene-map` gộp các video quay cùng một cảnh.
- **Test:** toàn bộ nguồn khai báo `--test-source` (GT độc lập) cố định vào test.
- **Val chỉ định (V3):** `--val-source` cố định nguồn vào val; khi dùng cờ này, val/test chỉ gồm các nguồn chỉ định (`--val-source`/`--test-source`), mọi cảnh còn lại (kể cả dataset Roboflow ngoài) vào train, không tìm cách chia 8/1/1.
- **Train/val/test:** chia theo cảnh, nhắm 8/1/1 theo số ảnh (phụ theo số box); không cảnh và không ảnh md5 nào nằm ở hai split. Val cần ít nhất 3 cảnh để chọn ngưỡng ổn định -- notebook Stage 1 cảnh báo nếu thiếu.
- **Đầu ra:** `images/{train,val,test}`, `labels/{train,val,test}`, `data.yaml`, `dataset_index.csv` (`sample_id`, `split`, `group`, `source`, kích thước, số box), `boxes.csv`, `stats.json`, `dataset_version.json` (phiên bản + sha256 của md5 ảnh/nhãn).

### Dataset V3 (bản train cuối)

Dựng ngày 2026-11-24 từ hai file zip tải Drive (`dataset_vlpr.zip`, `dataset_vlpr - 2.zip`) là **hai nửa của cùng một bộ**, không trùng ảnh nào: 31 thư mục, 6715 ảnh, 70214 box. Sau khi xoá 46 box vẽ trùng khít và dedup còn **6617 ảnh, 69594 box**. `dataset_version.json`: version `v3`, sha256 `aa1cf2851b5d...`.

| Split | Ảnh | Nền | Box | Box/ảnh | Biển <20 / 20-27 / >=28 px | Nguồn |
|---|---|---|---|---|---|---|
| train | 5461 (82,5%) | 18 | 54624 | 10,0 | 25130 / 12106 / 17388 | 24 video cũ + `cph`, `bienso`, `plate` (Roboflow) |
| val | 611 (9,2%) | 0 | 6570 | 10,8 | 1745 / 1272 / 3553 | `v8c7e8101c8-7b74ac` (339), `v3dce772186-3ae664` (272) |
| test | 545 (8,2%) | 0 | 8400 | 15,4 | 5726 / 1157 / 1517 | `v2a8d0a189d-f982f4` (330), `mixed-1a758e` (215) |

- Val/test do người dùng chỉ định theo video (`--val-source`, `--test-source`), không chia ngẫu nhiên; ba bộ Roboflow đều vào train.
- Val chỉ có 2 cảnh (SPEC yêu cầu >=3 để chọn ngưỡng ổn định); test thiên về biển nhỏ (<20 px chiếm 68%, val 27%). Kết quả thực tế: recall tổng val/test chênh nhau không nhiều (0.612/0.570), nhưng ở cùng nhóm kích thước val khó hơn test nhiều (xem mục 2), nên kích thước không giải thích hết độ khó của val.
- `mixed-1a758e` là ảnh 640x480 gộp từ nhiều nguồn, coi là một cảnh.
- Lệnh dựng: `build_stage1_dataset.py --source <31 thư mục> --val-source v8c7e8101c8-7b74ac --val-source v3dce772186-3ae664 --test-source v2a8d0a189d-f982f4 --test-source mixed-1a758e --version v3 --out data/stage1_v3`; nén nội dung thành `stage1_dataset.zip` đưa lên Drive.

## 2. Stage 1 — detect biển số

- **Model:** YOLO26s (`yolo26s.pt`, suy luận NMS-free `nms=False` (nhánh one-to-one của head, chỉ lọc theo `conf`, không có NMS IoU); `ultralytics==8.4.215` pin cứng để mọi phiên resume chạy cùng code; phiên bản ghi trong `config.json`), một class `plate`, box thẳng (AABB).
- **Train:** `imgsz=1920` (độ phân giải gốc của frame), batch 16, 100 epochs, early stopping patience 20. 27-68% box (tuỳ phân tập; 46,8% toàn bộ V3) là biển dưới 20 px ảnh gốc; ở 960/1280 các biển này chỉ còn khoảng 6-13 px, sát hoặc dưới stride nhỏ nhất (8) của detector, nên không thu nhỏ ảnh. Cần GPU nhiều bộ nhớ (vd G4).
- **Augmentation:** mặc định Ultralytics, trừ: tắt flip ngang (`fliplr=0`); `scale=0.3` thay vì 0.5, vì 0.5 thu nhỏ ảnh tới 50% làm biển 13 px còn khoảng 6 px.
- **Báo cáo:** vì biển nhỏ chiếm đa số, ngoài số tổng cần báo kèm recall theo nhóm kích thước (nhóm >=20/>=28 px là biển đủ lớn để đọc được, dù hệ thống không còn bước đọc ký tự).
- **Checkpoint:** lưu lên Drive để resume khi Colab ngắt phiên; `best.pt` chọn theo val.
- **Ngưỡng đầu ra:** chỉ `conf`, chọn thủ công trên **val** từ bảng quét (precision, recall, FP/frame, FN, box trùng, FP trên frame nền, recall theo nhóm kích thước). Test chỉ đo một lần sau khi khóa ngưỡng; `summary.json` đã ghi thì không đo lại.
- **Kết quả run `full_stage1_img1920_s145` (V3, seed 145, YOLO26s, NVIDIA L4, dừng sớm epoch 34):** khóa `conf=0.1` trên val (bảng quét: recall cao nhất 0.612 và F1 lớn nhất 0.733 trong lưới; đổi lại FP/ảnh 0.610 so với 0.336 ở `conf=0.2`, box trùng 0.278 so với 0.144). Val: P 0.915, R 0.612, F1 0.733; test (đo một lần): P 0.937, R 0.570, F1 0.709, FP/ảnh 0.593, 33.1 ms/ảnh (30.2 FPS). Recall test theo cảnh: `v2a8d0a189d` 0.672, `mixed` 0.479. Val/test không có ảnh nền nên FP trên frame nền chưa đo được.
- **Recall theo nhóm kích thước (conf 0.1):** val <20 / 20-27 / >=28 px: 0.234 / 0.453 / 0.854; test: 0.401 / 0.907 / 0.960.
- **Recall theo từng px cạnh ngắn** `min(rộng, cao)` (notebook mục 6.1, `recall_by_width_px.csv`/`.png`, chạy lại trên `best.pt` đã khóa, không train lại, không đổi `summary.json`):
  - Số liệu dưới đây đo theo độ rộng (bản cũ), cần chạy lại mục 6.1 để cập nhật theo cạnh ngắn.
  - Test: biển <6 px (1254 box, 15% test) gần như không bắt được (15/1254); recall theo px đạt 0.5 ở 11 px. Recall cộng dồn (mọi biển >= k px): >=10 px 0.809, >=20 px 0.937, >=28 px 0.960.
  - Val: recall theo px chỉ vượt 0.5 từ 20 px; cộng dồn >=20 px 0.748, >=28 px 0.854. Hai nhóm bất thường: 11 px (396 box, recall 0.025) và 25 px (377 box, recall 0.170) -- chưa rõ nguyên nhân, cần xem ảnh lỗi val (mục 5.3).
  - Ở cùng kích thước, val khó hơn test rõ rệt, nên ngưỡng `conf` được chọn trên một val có phân bố độ khó khác test.
- **Metric:** mAP50, mAP50-95 (Ultralytics); precision, recall, F1, FP/frame, FN tại ngưỡng đã chọn (`*_at_chosen`), tốc độ suy luận (ms/ảnh, FPS, batch 1, kèm tên GPU) trên test (`speed_at_chosen`), kèm recall theo nhóm kích thước và theo từng cảnh; recall theo từng px độ rộng và recall cộng dồn (>= k px) cho val/test ở ngưỡng đã khóa (`recall_by_width_px.csv`, chỉ để báo cáo). Precision/recall do Ultralytics in kèm mAP lấy tại conf có F1 lớn nhất, không dùng để báo cáo ở ngưỡng đã chọn.

## 3. Stage 2 — đọc ký tự (đã bỏ)

Bỏ vì hết thời gian trước hạn nộp. Phạm vi sản phẩm, slides và paper chỉ gồm phát hiện biển số (Stage 1); không báo cáo accuracy ký tự hay accuracy chuỗi, và kết luận paper nêu đọc ký tự là hướng mở rộng.

## 4. Demo localhost (Stage 1)

- **App:** Gradio chạy local (`scripts/demo.py`, logic ở `src/lpr/demo.py`), cài bằng `pip install -e ".[demo]"`. Không có Stage 2 nên demo chỉ detect biển, không crop hay đọc ký tự.
- **Đầu vào:** chỉ ảnh, tải từ máy hoặc dán từ clipboard; không webcam/video, không đóng gói ảnh mẫu.
- **Model và ngưỡng:** mặc định dùng run seed 145 ở `full_stage1_img1920_s145/` (gitignored; cần `weights/best.pt` và `summary.json`), đổi chỗ bằng env `LPR_STAGE1_RUN_DIR`; `conf` mặc định là `chosen_conf` trong `summary.json` (cần `nms` = false), `--conf` để ghi đè khi chạy; suy luận NMS-free; giao diện không có slider.
- **imgsz:** lấy từ `summary.json` (1920, như lúc train), không cho đổi.
- **Đầu ra:** ảnh vẽ box kèm conf, bảng toạ độ box, số biển, thời gian suy luận và device.

## Việc cần hỏi lại

- Sau khi có kết quả train: bộ metric đánh giá có phù hợp không.
- Khi có dữ liệu thật: tỉ lệ 8/1/1 và số cảnh val có đủ không.
