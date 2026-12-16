# SPEC — cs2203-vlpr

Phát hiện biển số xe từ camera giao thông. Tiền tố `stage1` trong tên file, thư mục và config giữ nguyên để không đổi đường dẫn.

| Bước | File | Trạng thái |
|---|---|---|
| Dữ liệu | `scripts/build_stage1_dataset.py` (logic `src/lpr/stage1_dataset.py`) | Đã chốt (V3) |
| Train + đánh giá | `notebooks/stage1_plate_detector_vi.ipynb` | Đã chốt |
| Demo | `scripts/demo.py` (logic `src/lpr/demo.py`) | Đã chốt |

**Quy ước notebook:**
- Một file `.ipynb` độc lập, chỉ chạy trên Colab; thiếu Drive hoặc dataset thì dừng.
- Style theo `sam_reproduction_vi.ipynb`.
- Xoá output (`nbstripout`) trước khi commit.

## Bài toán

- **Input:** ảnh RGB I.
- **Output:** tập `{(b_i, c_i)}`, với `b_i = (x_c, y_c, w, h)` là tâm và kích thước của box thẳng (AABB), tính theo pixel ảnh gốc, và `c_i ∈ [0,1]` là conf.
- Một class `plate`.

## 1. Dữ liệu (V3)

- **Nguồn:** frame video đã duyệt toàn bộ biển, nhãn YOLO. File nhãn rỗng là frame nền. Ảnh thiếu file nhãn thì dừng.
- **Làm sạch:**
  - Không lọc box theo kích thước.
  - Xoá box vẽ trùng khít (IoU ≥ 0.999). Cặp chồng nhau IoU ≥ 0.7 chỉ cảnh báo.
- **Dedup** (trước khi chia):
  - Gộp khi md5 trùng, hoặc khi dHash gần trùng + bộ box khớp + cùng cảnh.
  - Frame nền chỉ gộp khi md5 trùng.
- **Chia theo cảnh:**
  - Val/test là các video chỉ định qua `--val-source`/`--test-source`; mọi nguồn còn lại (kể cả Roboflow) vào train.
  - Không cảnh nào nằm ở hai split.
- **Kết quả:** 6715 ảnh / 70214 box → **6617 ảnh / 69594 box** (xoá 46 box trùng khít, 98 ảnh trùng). `dataset_version.json` v3, sha256 `aa1cf2851b5d...`. Nén thành `stage1_dataset.zip` và upload lên `MyDrive/cs2203-vlpr/stage1/`.

| Split | Ảnh | Box | Biển <20 / 20-27 / ≥28 px | Nguồn |
|---|---|---|---|---|
| train | 5461 | 54624 | 25130 / 12106 / 17388 | 24 video + `cph`, `bienso`, `plate` |
| val | 611 | 6570 | 1745 / 1272 / 3553 | `v8c7e8101c8`, `v3dce772186` |
| test | 545 | 8400 | 5726 / 1157 / 1517 | `v2a8d0a189d`, `mixed` (ảnh 640×480 nhiều nguồn) |

Lưu ý:
- Val/test không có ảnh nền.
- Val chỉ có 2 cảnh.
- Test thiên về biển nhỏ: 68% dưới 20 px, so với 27% ở val.

## 2. Train và đánh giá

**Train:**
- **Model:** YOLO26s, NMS-free (`nms=False`), `ultralytics==8.4.215` (pin cứng).
- **Cấu hình:** `imgsz=1920` (giữ độ phân giải gốc vì biển nhỏ sẽ dưới stride 8 nếu thu ảnh), batch 16, 100 epochs, patience 20.
- **Augmentation:** `fliplr=0`, `scale=0.3`.
- **Checkpoint:** lưu lên Drive để resume; `best.pt` chọn theo val.

**Chọn ngưỡng:**
- Chỉ chỉnh `conf`, chọn thủ công trên **val** từ bảng quét (P, R, F1, FP/frame, FN, recall theo nhóm kích thước), không có quy tắc tự chọn. YOLO26s chốt 0.1, cũng là ngưỡng F1 tốt nhất.
- Test chỉ đo một lần sau khi khóa ngưỡng; `summary.json` đã ghi thì không đo lại.

**Cách đếm:**
- Ghép tham lam theo conf giảm dần, ngưỡng IoU ≥ 0.5.
- FP là box không đạt IoU ≥ 0.5 với GT nào.
- `P = TP/(TP+FP)`, `R = TP/(TP+FN)`, F1.
- Box dư trúng một biển đã khớp (D) **không báo cáo**. Notebook vẫn ghi `dup_per_image` nhưng báo cáo và slide không dùng (chốt 2026-12-14).
- P/R mà Ultralytics in kèm mAP không dùng để báo cáo.

**Metric báo cáo:**
- mAP50, mAP50-95.
- P, R, F1, FP/frame, FN tại ngưỡng đã khóa.
- Tốc độ (ms/ảnh, FPS, batch 1, kèm GPU).
- Recall theo nhóm kích thước, theo cảnh và theo từng px cạnh ngắn `min(w, h)`.

**Kết quả run `full_stage1_img1920_s145`** (YOLO26s, seed 145, NVIDIA L4, dừng sớm ở epoch 34), khóa `conf = 0.1`:

| | P | R | F1 | FP/ảnh | Recall <20 / 20-27 / ≥28 px |
|---|---|---|---|---|---|
| val | 0.915 | 0.612 | 0.733 | 0.610 | 0.234 / 0.453 / 0.854 |
| test | 0.937 | 0.570 | 0.709 | 0.593 | 0.401 / 0.907 / 0.960 |

- **Tốc độ trên test:** 33.1 ms/ảnh (30.2 FPS). mAP50 test 0.695.
- **Recall test theo cảnh:** `v2a8d0a189d` 0.672, `mixed` 0.479.
- **Recall cộng dồn theo cạnh ngắn** (số trong báo cáo; `results/stage1/*/recall_by_width_px.csv` trong repo vẫn là bản cũ đo theo độ rộng):
  - Test: ≥10 px 0.920, ≥20 px 0.948, ≥28 px 0.949. Biển dưới 6 px chỉ bắt được 9.4%.
  - Val: ≥20 px 0.804, ≥28 px 0.947. Nhóm 25 px bất thường (recall 0.224), chưa rõ nguyên nhân.
- **So sánh model:** YOLO26n (seed 26848113) có mAP thấp hơn YOLO26s trên cả val và test, nên chọn YOLO26s.

## 3. Demo localhost

- **Giao diện:** Gradio (`pip install -e ".[demo]"`). Input chỉ là ảnh, tải lên hoặc dán; không có slider.
- **Model:**
  - Mặc định dùng `results/stage1/yolo26s_s145/` (`best.pt` + `summary.json`); đổi bằng env `LPR_STAGE1_RUN_DIR`.
  - `conf` và `imgsz` lấy từ `summary.json` (bắt buộc `nms=false`); `--conf` để ghi đè.
- **Output:** ảnh vẽ box kèm conf, bảng `(x_c, y_c, w, h, conf)` theo pixel ảnh gốc, số biển, thời gian suy luận, device.
