# Onboarding — bắt đầu từ đâu

## 1. Project này làm gì

Nhận diện biển số xe Việt Nam từ ảnh chụp (một ảnh có thể có nhiều biển):

- **Stage 1:** YOLO26-OBB detect tất cả biển, trả về 4 đỉnh cho mỗi biển.
- **Nắn thẳng:** crop từng biển theo OBB thành ảnh thẳng (`lpr.plate.rectify`).
- **Stage 2** (chưa làm, người phụ trách Phase 2 quyết định cách làm): đọc chuỗi ký tự trên crop (ví dụ `30A12345`) hoặc `"unrecognize"`.

Lý do chọn từng bước: [README](../README.md#approach). Input/output và giới hạn: [scope.md](scope.md).

## 2. Nên đọc gì, theo thứ tự nào

Không cần đọc hết repo. Đọc theo thứ tự dưới đây, mỗi file chỉ mất vài phút:

| # | File | Đọc để biết | Ai cần |
|---|---|---|---|
| 1 | File này (`onboarding.md`) | Set up Colab, chạy notebook nào | Mọi người |
| 2 | [README](../README.md) (mục Approach, Dataset) | Pipeline 2 stage và lý do chọn từng bước | Mọi người |
| 3 | [scope.md](scope.md) | Input/output chính xác, "unrecognize", những gì để sau | Mọi người |
| 4 | [conventions.md](conventions.md) | Quy ước Git/commit/PR, quy ước code | Ai sửa code |
| 5 | [paper/README.md](../paper/README.md) | Cấu trúc paper, cách compile | Người viết paper |

**Theo việc đang làm, chỉ cần mở các file code sau:**
- **Phase 1 (detect biển):** notebook `01`, `02` và `src/lpr/plate.py`. Phần chuẩn bị dữ liệu nằm trong `src/lpr/data/`, chỉ cần đọc khi sửa dedup hay split.
- **Phase 2 (đọc ký tự):** hàm `rectify` trong `src/lpr/plate.py` (input của Phase 2), notebook `03`, `04`.
- **Ghép pipeline, demo:** notebook `05`, sau khi có Phase 2.

Có thể bỏ qua lúc đầu: `src/lpr/device.py`, `src/lpr/data/logging_utils.py`, `src/lpr/data/viz.py` (tiện ích), `reports/` (log sau khi train), `data/phase1_raw/` (fixture 60 ảnh để chạy thử local).

## 3. Cấu trúc repo và nơi đặt file mới

**Code, nơi làm việc hằng ngày:**

| Đường dẫn | Chứa gì | Khi nào sửa |
|---|---|---|
| `src/lpr/plate.py` | Phase 1: `PlateDetector`, `rectify` | Đổi cách detect hoặc cách nắn crop |
| `src/lpr/config.py` | `InferenceConfig`: weights, ngưỡng, padding | Đổi tham số lúc chạy model |
| `src/lpr/device.py` | Chọn GPU/CPU | Hầu như không |
| `src/lpr/data/` | Chuẩn bị dữ liệu: `dedup`, `pool`, `split`, `paths`, `viz`, `logging_utils` | Đổi cách dedup/split, đường dẫn Drive hoặc Colab |
| `notebooks/01`–`05` | Chạy trên Colab theo thứ tự | Mỗi phase một cặp notebook |
| `configs/*.yaml` | Data config cho YOLO (`plate_det.yaml` của Phase 1) | Khi đổi dataset hoặc danh sách class |

**Tài liệu và sản phẩm nộp:**

| Đường dẫn | Chứa gì |
|---|---|
| `README.md` | Tổng quan, approach, dataset, kết quả |
| `docs/` | onboarding, scope, conventions |
| `paper/` | Paper LaTeX IEEEtran: `main.tex`, mỗi section một file trong `sections/`, trích dẫn trong `refs.bib` |
| `reports/phase1/`, `reports/phase2/` | File nhẹ copy từ mỗi lần train (`args.yaml`, `results.csv`, `eval_test.json`) để lưu vết |

**Không commit, chỉ có ở local hoặc trên Colab/Drive:**

| Đường dẫn | Ghi chú |
|---|---|
| `data/` | Dataset thật để trên Drive. Ngoại lệ duy nhất là `data/phase1_raw/`, fixture 60 ảnh để chạy thử |
| `weights/` | File `.pt` để trên Drive |
| `.venv/`, `.claude/`, `CLAUDE.md`... | Môi trường và file của AI/agent, đã có trong `.gitignore` |

**Quy tắc đặt file mới:**
- **Code dùng lại được** (hàm, class) → `src/lpr/`. Notebook chỉ gọi hàm, không chứa logic dài. Ví dụ Phase 2 nên có module riêng trong `src/lpr/`, không viết hết trong notebook `03`/`04`.
- **Code chuẩn bị dữ liệu** → `src/lpr/data/`.
- **Đường dẫn mới** (Drive, Colab) → chỉ khai báo trong `src/lpr/data/paths.py`, không hard-code trong notebook.
- **Tham số model** (ngưỡng, kích thước ảnh) → `InferenceConfig` trong `src/lpr/config.py`.
- **Kết quả train** → weights để trên Drive. Chỉ copy file nhẹ vào `reports/<phase>/<tên run>/` bằng `save_report`.
- **Không tạo lại thư mục `scripts/`** cho việc chạy một lần. Đưa vào notebook, phần logic thì đưa vào `src/lpr/`.

## 4. Set up Google Colab (chạy 1 lần)

1. **Google Drive:** tạo sẵn thư mục dự án:
   ```
   MyDrive/cs2203-vlpr/
   ├── CV_dataset/raw_obb.zip      # pool OBB đã gộp sẵn: giải nén ra có images/, labels/ (class 0, 9 cột)
   └── collab_phase1/              # mọi thứ của Phase 1 (paths.PHASE1_DRIVE_DIR)
       ├── phase1_data_deduped.zip # notebook 01 tự tạo: data sau dedup
       ├── phase1_data_splited.zip # notebook 01 tự tạo: dataset OBB đã chia train/val/test
       └── runs/                   # notebook 02 ghi checkpoint, log (paths.PHASE1_RUNS_DIR)
   ```
   `raw_obb.zip` là dataset thật. Hỏi người trong nhóm nếu chưa có. Gốc Drive đổi được bằng env `LPR_DRIVE` (`src/lpr/data/paths.py`).
2. **GitHub token:** notebook clone repo bằng token vì Colab là máy tạm, không có SSH key.
   - GitHub → Settings → Developer settings → Fine-grained tokens → Generate new token.
   - Repository access: chỉ repo `klnguyen146/cs2203-vlpr`. Permissions: `Contents: Read and write`.
   - Colab → 🔑 Secrets → New secret tên `GITHUB_TOKEN`, bật **Notebook access**. Mỗi notebook mới mở phải bật lại 1 lần.
   - Không hard-code hay commit token.

## 5. Mở và chạy notebook

Mở bằng nút "Open in Colab" hoặc `File → Open notebook → GitHub`. Không double-click trong Files panel, vì cách đó chỉ xem file, không chạy được.

Colab không share runtime giữa các notebook, nên **mỗi notebook tự bootstrap** ở cell đầu: mount Drive, xoá dữ liệu `/content` của lần trước, clone nhánh `BRANCH` vào `/content/lpr-proj`, `pip install -e ".[train]"`. Muốn chạy code của một nhánh khác thì sửa `BRANCH`. Notebook mới thì copy cell đầu của `01`.

| Notebook | Làm gì | GPU? | Trạng thái |
|---|---|---|---|
| `01_phase1_data` | Giải nén → dedup (phash) → chia 80/10/10 **theo ảnh/video gốc** → dataset OBB → lưu zip lên Drive → soi nhãn → log dataset | Không | sẵn sàng |
| `02_phase1_train` | Train + eval YOLO26-OBB | Có | TODO |
| `03_phase2_label` | Chuẩn bị dữ liệu Phase 2 | Tuỳ | TODO |
| `04_phase2_train` | Train + eval Phase 2 | Có | TODO |
| `05_eval_demo` | Ghép 2 stage, eval end-to-end, phân tích lỗi, Gradio demo | Tuỳ | TODO |

Lưu ý:
- `/content` mất khi runtime bị ngắt, khi đó chạy lại từ cell đầu.
- Chỉ bật GPU cho `02` và `04` để tiết kiệm quota.
- Không chạy lại bước split với seed khác, vì train/val/test sẽ đổi giữa các lần chạy.
- So sánh config dùng `split="val"`. `split="test"` chỉ chạy **một lần** cho bản cuối.
- Sau khi train, `save_report(...)` copy file nhẹ vào `reports/<phase>/<run_name>/` để commit. Weights để trên Drive.

## 6. Chạy local

Dùng khi sửa code trong `src/lpr` hoặc chạy thử notebook `01` bằng Jupyter/VSCode. Không cần GPU. Fixture 60 ảnh ở `data/phase1_raw/` (xem README trong đó) là mặc định; trỏ sang dataset khác bằng env `LPR_RAW_PHASE1`.

```bash
uv venv .venv
source .venv/bin/activate     # hoặc .venv\Scripts\activate trên Windows
uv pip install -e ".[train,dev]"
nbstripout --install          # tự xoá output notebook trước mỗi commit
```

Quy ước Git và code: [conventions.md](conventions.md). Paper: [../paper/](../paper/main.tex).
