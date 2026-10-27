# Nhận diện biển số xe Việt Nam bằng YOLO26

Đồ án môn **Xử lý ảnh và thị giác máy tính** (CS2203.26.1.CH.02), Trường Đại học Công nghệ Thông tin, ĐHQG-TPHCM, Khoa Khoa học máy tính.
Giảng viên: TS. Mai Tiến Dũng.

Nhóm:
- Nguyễn Khánh Linh — 26848113
- Đặng Anh Khoa — 26848099

**Hạn nộp: 27/11/2026** (sản phẩm + slides + paper LaTeX).

**Người mới vào project, bắt đầu từ đây:** [docs/onboarding.md](docs/onboarding.md).

## Scope

Input là một ảnh chụp, có thể có một hoặc nhiều biển số Việt Nam. Output là danh sách (vị trí biển, chuỗi biển hoặc `"unrecognize"`). Ngoài phạm vi: biển đặc biệt (quân đội, ngoại giao...), video. Chi tiết: [docs/scope.md](docs/scope.md).

## Approach

```
ảnh (có thể nhiều biển)
   │
   ▼
[Stage 1] YOLO26-OBB detect biển → 4 đỉnh + confidence mỗi biển      lpr.plate.PlateDetector
   │
   ▼
[Nắn thẳng] warp theo OBB → crop thẳng, giữ tỉ lệ, padding 8%        lpr.plate.rectify
   │
   ▼
[Stage 2] đọc chuỗi ký tự từ crop                                    (chưa làm)
   │
   ▼
chuỗi biển, ví dụ 30A12345, hoặc "unrecognize"
```

Vì sao chọn như vậy:
- **OBB cho biển:** biển trong ảnh thực tế thường nghiêng. OBB cho phép xoay thẳng crop trước khi đọc.
- **Nắn thẳng giữa 2 stage:** độ nghiêng là thuộc tính của cả biển, nên chỉ ước lượng một lần ở Stage 1. Train crop và inference dùng chung một hàm.
- **Stage 2:** người phụ trách Phase 2 quyết định cách làm, dataset và metric. Input là crop từ `rectify`. Lưu ý: OBB không phân biệt được biển bị lật 180°, nên crop có thể bị lộn ngược.

## Tech Stack

- **Detection (cả 2 stage):** [Ultralytics YOLO26](https://docs.ultralytics.com/).
- **Image processing & data:** OpenCV, NumPy, Pillow, `imagehash` (dedup).
- **Demo:** [Gradio](https://www.gradio.dev/) (dự kiến).
- **Training:** Google Colab (GPU T4), dataset lưu trên Google Drive.
- **Report:** LaTeX (IEEEtran).

## Project Structure

```
.
├── pyproject.toml          # package `lpr`, dependencies (lõi + extras train/demo/dev)
├── configs/                # plate_det.yaml (data config YOLO26-OBB)
├── docs/                   # onboarding, scope, conventions
├── notebooks/              # Colab, chạy theo thứ tự 01 → 05, mỗi notebook tự bootstrap
├── src/lpr/
│   ├── plate.py            # Stage 1: PlateDetector, rectify
│   ├── config.py           # InferenceConfig (weights, ngưỡng, padding)
│   ├── device.py
│   └── data/               # dedup, pool, split theo nguồn, viz, logging, paths
├── paper/                  # bản nộp cuối kỳ, LaTeX IEEEtran
├── reports/                # artifact nhỏ copy từ kết quả train (args.yaml, results.csv...)
└── data/, weights/         # (gitignored) dataset & weights, chỉ tồn tại local/Colab; data/phase1_raw là fixture 60 ảnh
```

## Dataset

- **Nguồn:** pool OBB gộp từ 5 bộ Roboflow (`congtuu`, `duydieunguyen`, `vehicle_v3i`, `vlp_v2i`, `vlp_v8t6`), 1 class `plate`. Khoảng 7.5k ảnh sau dedup phash. File trên Drive: `MyDrive/cs2203-vlpr/CV_dataset/raw_obb.zip`.
- **Chia 80/10/10 theo ảnh/video gốc** (`lpr.data.split.group_by_source`), không chia từng ảnh. Lý do: Roboflow xuất nhiều bản `.rf.<hash>` của cùng một ảnh, và có nhiều frame cắt từ cùng một video.
- License từng bộ: _chưa điền_ (thường là CC BY 4.0 trên Roboflow, kiểm tra lại trước khi trích dẫn trong paper).

## Results

_Chưa có kết quả._ Khi train xong sẽ điền: mAP Stage 1 (OBB); metric Stage 2 (người phụ trách Phase 2 chọn); accuracy end-to-end có/không nắn thẳng.

## Getting Started

```bash
uv venv .venv
source .venv/bin/activate     # hoặc .venv\Scripts\activate trên Windows
uv pip install -e ".[train,dev]"
```

Chạy Stage 1 khi đã có weights:

```python
import cv2
from lpr.plate import PlateDetector, rectify

img = cv2.imread("car.jpg")
for polygon, conf in PlateDetector("weights/plate_obb_best.pt")(img):
    crop = rectify(img, polygon)   # input cho Stage 2
```

Train trên Colab, set up Drive và token, trạng thái từng notebook: [docs/onboarding.md](docs/onboarding.md). Git và code convention: [docs/conventions.md](docs/conventions.md).

## Weights

_Chưa có. Cập nhật link `best.pt` của hai stage khi train xong._

## Paper

Bản LaTeX nằm ở [paper/](paper/main.tex) (outline trong `paper/README.md`).
