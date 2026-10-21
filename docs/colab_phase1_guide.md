# Hướng dẫn: Set up Google Colab & chạy pipeline Phase 1 (detect biển số)

Tham khảo thêm [scope.md](scope.md) và [conventions.md](conventions.md).

## Pipeline

```
raw_zips/ (Drive) → giải nén + gộp + normalize label thủ công → 1 folder images/+labels/
  → phase1_build_pool.py::dedup_pool  (dedup phash trên folder đã gộp)
  → 04_split.py::split_groups         (chia 80/10/10 theo nhóm dedup, tránh leak)
  → copy vào /content/plate_det/{images,labels}/{train,val,test}
  → lpr.viz.show_samples · lpr.logging_utils.log_dataset
  → train YOLO26 (configs/plate_det.yaml) → save_run_info / eval_and_log / save_report
```

Input của pipeline này là **1 folder đã gộp sẵn** nhiều dataset khác nguồn, label
đã chuẩn hoá về 1 class `plate=0`, box 5 cột (không còn OBB) -- bước gộp/normalize
làm thủ công trước, ngoài pipeline. Toàn bộ chạy trên Colab (GPU T4 free tier đủ
cho Stage 1). Dataset gốc và weights không đưa lên GitHub — nằm trên Google Drive.

## 1. Chuẩn bị Google Drive

```
MyDrive/lpr/
├── raw_zips/   # 10 bộ dataset đã nén, copy tay 1 lần
└── runs/       # YOLO ghi kết quả train vào đây (project=... khi model.train)
```

`src/lpr/config.py` đọc `DRIVE_ROOT = /content/drive/MyDrive/lpr` làm gốc.

## 2. GitHub token cho Colab

`00_setup_colab.ipynb` clone repo bằng token (Colab là máy tạm, không dùng SSH):

1. GitHub → Settings → Developer settings → Fine-grained tokens → tạo token mới, chỉ scope repo `klnguyen146/cs2203-vlpr`, quyền `Contents: Read and write`.
2. Colab → 🔑 Secrets → New secret `GITHUB_TOKEN` = token đó, bật Notebook access.

Đọc bằng `userdata.get('GITHUB_TOKEN')` — không hard-code hoặc commit token.

## 3. Chạy `00_setup_colab.ipynb`

Runtime → GPU (T4) → Run all: mount Drive, cài `ultralytics`/`imagehash`, clone repo
bằng token, `pip install -r requirements.txt`, thêm `src/` vào `sys.path`.

> `/content` không giữ được giữa các phiên Colab — phải chạy lại notebook này mỗi
> khi runtime bị ngắt.

## 4. Chuẩn bị dữ liệu — `01_phase1_data.ipynb`

`LPR_RAW_PHASE1` phải trỏ tới folder đã gộp sẵn (images/+labels/, label đã
chuẩn hoá class=0). Chạy từng cell theo thứ tự (không chạy lại `dedup_pool`/
`04_split` nhiều lần với seed khác nhau, vì sẽ làm train/val/test đổi giữa các
lần chạy). Notebook tự làm hết: dedup → split → ghi dataset YOLO → soi nhãn
bằng mắt → log dataset.

## 5. Train — `02_phase1_train.ipynb` (còn TODO)

1. Train YOLO26 trên `configs/plate_det.yaml` (`model.train(..., project="/content/drive/MyDrive/lpr/runs")`).
2. `save_run_info(run_dir)`.
3. Eval: so sánh nhiều config dùng `split="val"`; chỉ chạy `split="test"` một lần
   duy nhất cho bản cuối cùng (xem [conventions.md](conventions.md#code-conventions)).
4. `save_report(...)` copy report nhẹ vào `reports/phase1/<run_name>/` để commit
   (weights `best.pt` vẫn nằm trên Drive, không commit).
5. Commit `exp(plate): yolo26n 640, mAP50-95=0.xx`, mở PR (không push thẳng `main`).

## 6. Checklist

- [ ] `MyDrive/lpr/raw_zips/` và `MyDrive/lpr/runs/` đã tạo.
- [ ] `GITHUB_TOKEN` trong Colab Secrets.
- [ ] `00_setup_colab.ipynb` chạy xong, `ultralytics.checks()` thấy GPU.
- [ ] `docs/dataset_audit.md` đã điền (số liệu dedup, tự ghi khi chạy `phase1_build_pool.py`).
- [ ] Đã quyết định `duphany`/`topkek69` có phải ảnh biển crop sẵn kèm chuỗi text
      không (ảnh hưởng Hướng 2/3 ở Phase 2).
- [ ] `02_phase1_train.ipynb` còn TODO — viết trước khi train thật.
