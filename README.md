# Nhận diện biển số xe bằng YOLO26

Đồ án môn **Xử lý ảnh và thị giác máy tính** (CS2203.26.1.CH.02), Trường Đại học Công nghệ Thông tin, ĐHQG-TPHCM, Khoa Khoa học máy tính.
Giảng viên: TS. Mai Tiến Dũng.

Nhóm:
- Nguyễn Khánh Linh — 26848113
- Đặng Anh Khoa — 26848099

**Hạn nộp: 27/11/2026** (sản phẩm + slides + paper LaTeX).

Đặc tả và các quyết định thiết kế: [SPEC.md](SPEC.md).

## Cấu trúc

```
.
├── SPEC.md                 # đặc tả pipeline
├── src/lpr/review/         # công cụ duyệt nhãn (xem README trong thư mục)
├── src/lpr/data/dedup.py   # dedup ảnh bằng pHash
├── scripts/review.py       # lối vào của công cụ duyệt nhãn
├── scripts/demo.py         # demo localhost Stage 1 (Gradio)
├── paper/                  # paper LaTeX (IEEEtran)
├── team/                   # kế hoạch và tiến độ duyệt nhãn
└── data/, weights/         # gitignored; dữ liệu nặng để trên Drive
```

Notebook pipeline sẽ được thêm theo [SPEC.md](SPEC.md).

## Dữ liệu Stage 1 (Dataset V3)

Bản train cuối, dựng ngày 2026-11-24 từ 31 thư mục đã duyệt (24 video của nhóm, 4 video mới, 3 bộ Roboflow): **6617 ảnh, 69594 box**, một class `plate`, nhãn YOLO box thẳng.

| Split | Ảnh | Box | Nguồn |
|---|---|---|---|
| train | 5461 (82,5%) | 54624 | 24 video cũ + `cph`, `bienso`, `plate` (Roboflow) |
| val | 611 (9,2%) | 6570 | video `v8c7e8101c8`, `v3dce772186` |
| test | 545 (8,2%) | 8400 | video `v2a8d0a189d`, `mixed` |

## Cài đặt công cụ duyệt nhãn

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -e .
python scripts/review.py serve --user A
```

## Demo Stage 1 (localhost)

```bash
uv pip install -e ".[demo]"
.venv/bin/python scripts/demo.py
```

Gọi thẳng `.venv/bin/python` (không dùng `python` trần): trên macOS, nếu shell đang ở conda `base` thì `python` trỏ về conda và bước dự đoán bị segfault do xung đột OpenMP (giao diện báo "Connection to the server was lost").

Demo mặc định dùng run **seed 145** (YOLO26s, `conf` 0.1) ở `full_stage1_img1920_s145/` (thư mục gitignored, chép từ Drive: cần `weights/best.pt` và `summary.json`). Dùng run khác bằng env `LPR_STAGE1_RUN_DIR=<thư mục run>`. Mở http://127.0.0.1:7860, tải ảnh lên hoặc dán từ clipboard; ngưỡng mặc định lấy từ `summary.json`.

## Công cụ duyệt nhãn: mở tool và gợi ý biển bị sót

```bash
python scripts/review.py serve --user A     # người B: --user B (cổng khác nếu cùng máy: --port 8766)
```

Mở http://127.0.0.1:8765. Ở tab **Dữ liệu**, sau khi nạp video, bấm **Chạy gợi ý biển bị sót (best.pt)**: tool chạy model `models/suggest_plate/best.pt` (có sẵn trong repo) cho frame của từng user (A, B) rồi mở frame để thấy gợi ý nét đứt G1, G2... (nhận bằng `A`/`Y`, nhận hết bằng `L`). Nút này cần `ultralytics`; cài một venv sạch và chạy server bằng python của venv đó (tránh segfault libomp như trên):

```bash
python -m venv data/suggest_model/venv
data/suggest_model/venv/bin/pip install ultralytics opencv-python numpy
data/suggest_model/venv/bin/python scripts/review.py serve --user A
```

Chạy gợi ý bằng dòng lệnh: `data/suggest_model/venv/bin/python scripts/review.py suggest --work src/lpr/review/output/<video> --user A` (thêm `--eval` để chấm recall). Chi tiết: [src/lpr/review/README.md](src/lpr/review/README.md).
