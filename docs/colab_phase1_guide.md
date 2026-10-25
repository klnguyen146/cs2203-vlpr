# Hướng dẫn: Set up Google Colab & chạy pipeline Phase 1 (detect biển số)

Tham khảo thêm [scope.md](scope.md) và [conventions.md](conventions.md).

## Pipeline

```
cs2203-vlpr/CV_dataset/raw_obb.zip (Drive) → giải nén vào /content → 1 folder images/+labels/
  → lpr.data.pool.dedup_pool           (dedup phash trên folder đã gộp)
  → nén data sau dedup → Drive cs2203-vlpr/dedup.zip (dùng lại cho các bước sau)
  → lpr.data.split.split_groups        (chia 80/10/10 theo nhóm dedup, tránh leak)
  → copy vào /content/stage1_plate_dataset/{images,labels}/{train,val,test}
  → nén lưu Drive cs2203-vlpr/stage1_plate_dataset.zip (notebook 02 giải nén để train)
  → lpr.data.viz.show_samples · lpr.data.logging_utils.log_dataset
  → train YOLO26-OBB (configs/plate_det.yaml) → save_run_info / eval_and_log / save_report (lpr.data.logging_utils)
```

Input của pipeline này là **1 file zip đã gộp sẵn** nhiều dataset khác nguồn,
label đã chuẩn hoá về 1 class `plate=0`, **OBB 9 cột** (`cls x1 y1 x2 y2 x3 y3 x4 y4`,
toạ độ 0-1) -- bước gộp/normalize làm thủ công trước, ngoài pipeline.
Không trộn box 5 cột với OBB: `log_dataset` báo lỗi nếu nhãn lẫn hai loại. Toàn bộ chạy trên Colab
(GPU T4 free tier đủ cho Stage 1). Dataset gốc và weights không đưa lên
GitHub — nằm trên Google Drive.

## 1. Chuẩn bị Google Drive

```
MyDrive/
└── cs2203-vlpr/
    ├── CV_dataset/
    │   └── raw_obb.zip   # ảnh+label đã gộp sẵn (images/, labels/ -- class=0, OBB 9 cột)
    ├── dedup.zip # notebook 01 tự tạo sau bước dedup (cùng layout images/, labels/)
    ├── stage1_plate_dataset.zip # notebook 01 tự tạo sau bước split (images/, labels/ x train/val/test)
    └── runs/         # YOLO ghi kết quả train vào đây (project=... khi model.train)
```

`src/lpr/data/paths.py` có `DRIVE_ROOT = /content/drive/MyDrive/cs2203-vlpr` làm gốc cho `CV_dataset/` (input), `dedup.zip`,
`stage1_plate_dataset.zip` (notebook 01 ghi) và `runs/`. Đổi bằng env `LPR_DRIVE` nếu Drive bạn để khác chỗ.

## 2. GitHub token cho Colab

`00_setup_colab.ipynb` clone repo bằng token (Colab là máy tạm, không dùng SSH):

1. GitHub → Settings → Developer settings → Fine-grained tokens → tạo token mới, chỉ scope repo `klnguyen146/cs2203-vlpr`, quyền `Contents: Read and write`.
2. Colab → 🔑 Secrets → New secret `GITHUB_TOKEN` = token đó, bật Notebook access.

Đọc bằng `userdata.get('GITHUB_TOKEN')` — không hard-code hoặc commit token.

## 3. Mở notebook trực tiếp từ GitHub (mỗi notebook tự bootstrap)

Colab không share runtime giữa các notebook mở riêng: mở `01_phase1_data.ipynb`
bằng nút "Open in Colab" (hoặc URL GitHub) luôn chạy trên 1 runtime **mới**,
trống — kể cả khi bạn vừa chạy `00_setup_colab.ipynb` ở tab khác. Mở file khác
qua Files panel trong Colab chỉ ra màn xem (view), không gắn vào runtime đang
chạy để execute được.

Vì vậy mỗi notebook cần chạy thật (hiện tại: `01_phase1_data.ipynb`) tự có cell
Setup đầu tiên: mount Drive, clone repo bằng `GITHUB_TOKEN` vào
`/content/lpr-proj` (chạy lại cell = xoá repo và dữ liệu `/content` của lần trước rồi clone mới, nên luôn dùng code mới nhất của nhánh `BRANCH`), `pip install -e ".[train]"` (đọc `pyproject.toml`), thêm `src/` vào `sys.path` (logic dùng lại nằm trong
package `lpr`, `scripts/*.py` chỉ là CLI mỏng gọi vào `lpr`, không cần thêm
vào `sys.path`). Chỉ cần mở notebook
đó, Runtime → GPU (T4) → Run all — không cần chạy `00_setup_colab.ipynb` trước.

> `/content` không giữ được giữa các phiên Colab — mỗi lần runtime bị ngắt,
> chạy lại từ đầu notebook (cell Setup sẽ tự clone lại).

`00_setup_colab.ipynb` giữ lại để kiểm tra nhanh môi trường (GPU, token, clone)
trước khi viết notebook mới — khi viết `02_phase1_train.ipynb` trở đi, copy
cùng pattern cell Setup từ `01_phase1_data.ipynb` vào đầu notebook đó.

## 4. Chuẩn bị dữ liệu — `01_phase1_data.ipynb`

Cell Setup trên Colab tự giải nén `MyDrive/cs2203-vlpr/CV_dataset/raw_obb.zip` vào
`paths.RAW_PHASE1_DIR` (= `/content/phase1_raw` trên Colab; local thì tự dùng
fixture `data/phase1_raw` trong repo, không cần set gì). Đổi path zip trong
cell Setup nếu Drive bạn để dataset ở chỗ khác. Chạy từng cell theo thứ tự
(không chạy lại `dedup_pool`/`split_groups` nhiều lần với seed khác nhau, vì sẽ
làm train/val/test đổi giữa các lần chạy). Notebook tự làm hết: giải nén →
dedup → split → ghi dataset YOLO → soi nhãn bằng mắt → log dataset.

## 5. Train — `02_phase1_train.ipynb` (còn TODO)

1. Train YOLO26 trên `configs/plate_det.yaml` (`model.train(..., project="/content/drive/MyDrive/cs2203-vlpr/runs")`).
2. `save_run_info(run_dir)`.
3. Eval: so sánh nhiều config dùng `split="val"`; chỉ chạy `split="test"` một lần
   duy nhất cho bản cuối cùng (xem [conventions.md](conventions.md#code-conventions)).
4. `save_report(...)` copy report nhẹ vào `reports/phase1/<run_name>/` để commit
   (weights `best.pt` vẫn nằm trên Drive, không commit).
5. Commit `exp(plate): yolo26n 640, mAP50-95=0.xx`, mở PR (không push thẳng `main`).

## 6. Checklist

- [ ] `MyDrive/cs2203-vlpr/CV_dataset/raw_obb.zip` và `MyDrive/cs2203-vlpr/runs/` đã tạo.
- [ ] `GITHUB_TOKEN` trong Colab Secrets.
- [ ] Runtime GPU (T4) đã chọn, cell Setup đầu `01_phase1_data.ipynb` chạy xong (clone
      + import `lpr` không lỗi).
- [ ] `docs/dataset_audit.md` đã điền (số liệu dedup, tự ghi khi chạy `phase1_build_pool.py`).
- [ ] Đã quyết định `duphany`/`topkek69` có phải ảnh biển crop sẵn kèm chuỗi text
      không (ảnh hưởng Hướng 2/3 ở Phase 2).
- [ ] `02_phase1_train.ipynb` còn TODO — viết trước khi train thật.
