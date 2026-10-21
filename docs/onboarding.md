# Onboarding — bắt đầu từ đâu

Hướng dẫn nhanh cho người mới vào project: project làm gì, set up Colab, chạy notebook nào trước.

## 1. Project này làm gì

Nhận diện biển số xe Việt Nam từ ảnh chụp (có thể nhiều biển/ảnh), 2 giai đoạn:
Stage 1 detect vị trí biển (YOLO26) → Stage 2 đọc chuỗi ký tự trên biển đã crop.
Chi tiết input/output, giới hạn phạm vi: [scope.md](scope.md).
Tổng quan kiến trúc, tech stack, cấu trúc thư mục: [README](../README.md).

## 2. Set up Google Colab (chạy 1 lần)

1. **Google Drive** — tạo sẵn 2 chỗ trong `MyDrive/`:
   - `CV_dataset/raw.zip` — dataset đã gộp+normalize sẵn (ảnh+label, class `plate=0`).
   - `lpr/runs/` — nơi YOLO ghi kết quả train vào.
2. **GitHub token** — GitHub → Settings → Developer settings → Fine-grained tokens →
   tạo token scope riêng cho repo `klnguyen146/cs2203-vlpr`, quyền `Contents: Read and write`.
   Trong Colab: 🔑 Secrets (panel bên trái) → New secret, tên `GITHUB_TOKEN`, bật Notebook access.
3. Xong 2 bước trên là đủ — không cần cài gì thêm thủ công, mỗi notebook tự clone
   repo + cài `requirements.txt` khi chạy cell đầu tiên.

Giải thích đầy đủ (vì sao mỗi notebook tự bootstrap riêng, cách Drive/`sys.path` được set):
[colab_phase1_guide.md](colab_phase1_guide.md).

## 3. Mở và chạy notebook

**Luôn mở notebook bằng nút "Open in Colab" hoặc link GitHub** (`File → Open notebook → GitHub`
trên Colab), **không mở bằng cách double-click trong Files panel** — Files panel chỉ xem nội
dung, không chạy được, vì Colab không share runtime giữa các notebook mở riêng.

Thứ tự chạy, trong `notebooks/`:

| Notebook | Làm gì | Trạng thái |
|---|---|---|
| `00_setup_colab.ipynb` | Kiểm tra môi trường nhanh (GPU, token, clone) trước khi viết notebook mới | sẵn sàng |
| `01_phase1_data.ipynb` | Chuẩn bị dataset Stage 1: giải nén → dedup (phash) → split 80/10/10 → ghi dataset YOLO → soi nhãn bằng mắt → log dataset | sẵn sàng |
| `02_phase1_train.ipynb` | Train + eval YOLO26 Stage 1 | TODO |
| `03_phase2_label.ipynb` | Chọn approach Stage 2 + labeling | TODO |
| `04_phase2_train.ipynb` | Train + eval Stage 2 | TODO |
| `05_eval_demo.ipynb` | Ghép pipeline, eval end-to-end, demo | TODO |

Mỗi notebook `Runtime → GPU (T4) → Run all` là chạy được, không cần chạy `00` trước.
`/content` không giữ được giữa các phiên Colab — runtime bị ngắt thì chạy lại từ đầu notebook.

## 4. Chạy local (không qua Colab)

Dùng cho: viết/sửa code trong `src/lpr`, `scripts/`, chạy `app.py` demo. Setup + quy ước
code/commit: [conventions.md](conventions.md).

## 5. Khi bí, xem thêm

- Dataset đã kiểm kê, số liệu dedup: [dataset_audit.md](dataset_audit.md)
- Quy tắc gán nhãn ký tự (Stage 2): [labeling_rules.md](labeling_rules.md)
- Paper LaTeX: [paper/](paper/main.tex)
