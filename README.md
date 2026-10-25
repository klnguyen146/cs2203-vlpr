# Nhận diện biển số xe Việt Nam bằng YOLO26

Đồ án môn **Xử lý ảnh và thị giác máy tính** (CS2203.26.1.CH.02) — Trường Đại học Công nghệ Thông tin, ĐHQG-TPHCM, Khoa Khoa học máy tính.
Giảng viên: TS. Mai Tiến Dũng.

Nhóm:
- Nguyễn Khánh Linh — 26848113
- Đặng Anh Khoa — 26848099

**Hạn nộp: 27/11/2026** (sản phẩm + slides + paper LaTeX).

**Người mới vào project, bắt đầu từ đây:** [docs/onboarding.md](docs/onboarding.md).

## Scope

Một ảnh chụp, có thể thấy một hoặc nhiều biển số Việt Nam — Stage 1 detect **tất cả** biển trong ảnh, không giới hạn 1 biển/ảnh. Ngoài phạm vi: biển đặc biệt (quân đội, ngoại giao...), video. Chi tiết: [docs/scope.md](docs/scope.md).

## Approach

```
ảnh (có thể nhiều biển)
   │
   ▼
[Stage 1] YOLO26-OBB detect biển → oriented bounding box
   │  crop biển (pad ~8%)
   ▼
[Stage 2] character reader (so sánh 3 approach)
   │  Approach 1: YOLO detect từng ký tự rồi ghép lại
   │  Approach 2: LPRNet hoặc PARSeq đọc cả biển ra chuỗi
   │  Approach 3: PaddleOCR pretrained
   ▼
chuỗi biển số, ví dụ 30A12345
```

## Tech Stack

- **Detection:** [Ultralytics YOLO26](https://docs.ultralytics.com/) (Stage 1: plate detection; Approach 1 của Stage 2: character detection).
- **Text recognition (Stage 2):** [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) (Approach 3), [PARSeq](https://github.com/baudm/parseq) / LPRNet (Approach 2).
- **Image processing & data:** OpenCV, NumPy, Pillow, `imagehash` (dedup), Pandas.
- **Demo:** [Gradio](https://www.gradio.dev/) (dự kiến, chưa có code).
- **Training:** Google Colab (GPU T4), dataset lưu trên Google Drive.
- **Report:** LaTeX (IEEEtran).

## Project Structure

```
.
├── pyproject.toml            # package `lpr`, dependencies (lõi + extras train/demo/dev)
├── configs/                  # YOLO data config (plate_det.yaml, char_det.yaml), character classlist
├── docs/
│   ├── scope.md               # scope, input/output
│   ├── dataset_audit.md       # dataset audit table
│   ├── labeling_rules.md      # character labeling rules
│   └── conventions.md         # code/commit conventions, setup
├── notebooks/                 # Colab notebooks, theo thứ tự 00 → 05
├── scripts/                   # data processing/evaluation scripts, chạy một lần theo thứ tự
├── src/lpr/                   # package `lpr`: config (InferenceConfig), device; data/ = dedup, pool, split, viz, logging. Stage 2 (readers, pipeline) chưa có
├── paper/                     # bản nộp cuối kỳ, LaTeX dạng paper khoa học (IEEEtran)
├── reports/                   # artifact nhỏ copy từ kết quả train để lưu vết (args.yaml, results.csv...)
├── data/, weights/            # (gitignored) dataset & weights nặng, chỉ tồn tại local/Colab
└── .github/                   # PR template
```

Chi tiết từng file trong `src/lpr/` và `scripts/` dùng cho bước nào: xem [docs/conventions.md](docs/conventions.md).

## Results

_Chưa có kết quả — bảng mAP50/mAP50-95 (Stage 1, Stage 2) và accuracy end-to-end sẽ điền sau khi train._

## Getting Started

### Chạy local (scripts, notebook 01)

```bash
uv venv .venv
.venv\Scripts\activate       # Windows PowerShell — hoặc source .venv/bin/activate trên Linux/macOS
uv pip install -e ".[train,dev]"
```

Chi tiết setup/convention: xem [docs/conventions.md](docs/conventions.md).

### Train trên Colab

Dataset (pool OBB đã gộp+normalize sẵn từ 5 bộ nguồn `congtuu`, `duydieunguyen`, `vehicle_v3i`, `vlp_v2i`, `vlp_v8t6`, xem [docs/dataset_audit.md](docs/dataset_audit.md)) nằm trên Google Drive `MyDrive/cs2203-vlpr/CV_dataset/raw_obb.zip`. Mỗi notebook trong `notebooks/` tự mount Drive + clone repo + cài dependencies ở cell đầu, chạy độc lập được (không bắt buộc theo đúng thứ tự `00` → `05`) — chi tiết set up và trạng thái từng notebook: [docs/onboarding.md](docs/onboarding.md).

## Contributing

Git/commit convention, setup local: xem [docs/conventions.md](docs/conventions.md).

## Weights

_Chưa có — cập nhật link `best.pt` của hai stage khi train xong._

## Dataset & License

_Chưa điền — bảng dataset, link Kaggle, license: xem [docs/dataset_audit.md](docs/dataset_audit.md)._

## Paper

Bản LaTeX đầy đủ nằm ở [paper/](paper/main.tex), theo cấu trúc paper khoa học (xem outline trong `paper/README.md`).
