# Onboarding — bắt đầu từ đâu

Hướng dẫn nhanh cho người mới vào project: project làm gì, set up Colab, chạy notebook nào trước, và cách chạy local khi không cần Colab.

## 1. Project này làm gì

Nhận diện biển số xe Việt Nam từ ảnh chụp (có thể thấy nhiều biển trong 1 ảnh), chia làm 2 giai đoạn:

- **Stage 1** — detect vị trí tất cả biển số trong ảnh bằng YOLO26, trả về oriented bounding box (OBB) cho mỗi biển.
- **Stage 2** — với mỗi biển đã crop, đọc ra chuỗi ký tự (ví dụ `30A12345`). Đang so sánh 3 approach khác nhau (YOLO detect từng ký tự, LPRNet/PARSeq đọc cả chuỗi, PaddleOCR pretrained) để chọn ra cách tốt nhất — xem chi tiết ở [README](../README.md).

Input/output chính xác, giới hạn phạm vi (loại biển nào không xử lý, v.v.): [scope.md](scope.md).
Tổng quan kiến trúc, tech stack, cấu trúc thư mục toàn repo: [README](../README.md).

## 2. Set up Google Colab (chạy 1 lần, giữ nguyên cho các lần sau)

1. **Google Drive** — tạo sẵn thư mục dự án trong `MyDrive/`:
   ```
   MyDrive/
   └── cs2203-vlpr/
       ├── CV_dataset/
       │   └── raw_obb.zip   # ảnh+label OBB đã gộp sẵn: giải nén ra phải có images/, labels/
       ├── dedup.zip     # (notebook 01 tự tạo) data sau dedup, cùng layout images/, labels/
       ├── stage1_plate_dataset.zip # (notebook 01 tự tạo) data sau split, dùng để train ở notebook 02
       └── runs/         # notebook train sẽ tự ghi kết quả (checkpoint, log) vào đây
   ```
   `raw_obb.zip` là dataset thật (không phải fixture test nhỏ trong repo) — hỏi người đã
   có bộ dataset nếu chưa có file này.
2. **GitHub token** — cần vì notebook tự `git clone` repo bằng token thay vì SSH (Colab là máy ảo tạm, không có SSH key sẵn):
   - GitHub → Settings → Developer settings → Fine-grained tokens → Generate new token.
   - Repository access: chỉ chọn repo `klnguyen146/cs2203-vlpr` (không cấp quyền toàn bộ account).
   - Permissions: `Contents: Read and write`.
   - Trong Colab: biểu tượng 🔑 Secrets (panel bên trái) → New secret → tên chính xác
     `GITHUB_TOKEN`, dán token vào Value, bật **Notebook access** cho notebook đang mở
     (mỗi notebook mới mở phải tự bật lại quyền này 1 lần).
3. Xong 2 bước trên là đủ — không cần cài gì thêm thủ công. Mỗi notebook tự mount Drive,
   tự `git clone` repo + `pip install -e ".[train]"` ngay ở cell đầu tiên khi chạy.
   Nếu thiếu `GITHUB_TOKEN` hoặc chưa bật Notebook access, cell đó sẽ báo lỗi rõ ràng
   (không lấy được secret) thay vì treo im lặng.

Giải thích đầy đủ hơn (vì sao mỗi notebook tự bootstrap riêng thay vì chỉ chạy `00` một lần,
cách biến môi trường Drive/`sys.path` được set): [colab_phase1_guide.md](colab_phase1_guide.md).

## 3. Mở và chạy notebook

**Luôn mở notebook bằng nút "Open in Colab" hoặc `File → Open notebook → GitHub`.**
**Không mở bằng cách double-click file trong Files panel (sidebar trái)** — Files panel chỉ
xem nội dung file trên ổ đĩa của VM, không phải trình soạn thảo notebook, nên không chạy
được cell nào. Lý do sâu hơn: mỗi notebook mở từ GitHub là 1 runtime/session riêng, Colab
không tự share code đã clone giữa các notebook mở khác nhau — đó là lý do mục 2 nói mỗi
notebook phải tự bootstrap lại từ đầu.

Thứ tự chạy, trong `notebooks/`:

| Notebook | Làm gì | Cần GPU? | Trạng thái |
|---|---|---|---|
| `00_setup_colab.ipynb` | Kiểm tra môi trường nhanh (GPU, token, clone) trước khi viết notebook mới | Không | sẵn sàng |
| `01_phase1_data.ipynb` | Chuẩn bị dataset Stage 1: giải nén → dedup (phash) → lưu `dedup.zip` lên Drive (Colab) → split 80/10/10 → ghi dataset YOLO → lưu `stage1_plate_dataset.zip` lên Drive → soi nhãn bằng mắt → log dataset | Không | sẵn sàng |
| `02_phase1_train.ipynb` | Train + eval YOLO26 Stage 1 | Có | TODO |
| `03_phase2_label.ipynb` | Chọn approach Stage 2 + labeling | Không | TODO |
| `04_phase2_train.ipynb` | Train + eval Stage 2 | Có | TODO |
| `05_eval_demo.ipynb` | Ghép pipeline, eval end-to-end, demo | Tuỳ | TODO |

Mỗi notebook tự đủ để chạy riêng (`Runtime → GPU (T4) → Run all`), không bắt buộc phải
chạy `00` trước — `00` chỉ hữu ích để kiểm tra nhanh môi trường còn sống không trước khi
bắt đầu viết thêm code mới.

Lưu ý khi chạy:
- `/content` (ổ đĩa VM của Colab) không giữ được dữ liệu giữa các phiên — runtime bị ngắt
  (timeout idle, hết quota, tự đóng tab) thì lần sau phải chạy lại từ cell đầu của notebook.
- Chỉ bật `Runtime → GPU (T4)` cho các notebook thật sự cần train (`02`, `04`) — bật GPU
  cho notebook không cần (`00`, `01`, `03`) chỉ tốn quota GPU free tier vô ích.

## 4. Chạy local (không qua Colab)

Dùng khi: viết/sửa code trong `src/lpr`, `scripts/`, hoặc chạy thử
`01_phase1_data.ipynb` bằng Jupyter/VSCode local (không cần GPU, repo đã có sẵn fixture
dataset nhỏ ở `data/phase1_raw/` (OBB, 60 ảnh), dùng qua env `LPR_RAW_PHASE1` để test không cần tải dataset thật từ Drive).

Setup 1 lần sau khi clone:

```bash
uv venv .venv
.venv\Scripts\activate       # Windows PowerShell — hoặc source .venv/bin/activate trên Linux/macOS
uv pip install -e ".[train,dev]"
nbstripout --install          # tự xoá output notebook trước mỗi commit
```

Quy ước code/commit đầy đủ (Git branch, Conventional Commits, code style): [conventions.md](conventions.md).

## 5. Tài liệu tham khảo thêm

- [dataset_audit.md](dataset_audit.md) — dataset đã kiểm kê: số ảnh, loại nhãn, số liệu dedup mỗi bộ.
- [labeling_rules.md](labeling_rules.md) — quy tắc gán nhãn ký tự thủ công cho Stage 2.
- [../paper/](../paper/main.tex) — bản LaTeX đầy đủ của paper khoa học nộp cuối kỳ.
