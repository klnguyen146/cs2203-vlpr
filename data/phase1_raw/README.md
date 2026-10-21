# Fixture data cho test local Phase 1

`images/` + `labels/`: mô phỏng 1 folder ảnh+label đã gộp sẵn từ các bộ dataset
khác nguồn -- đúng input mà pipeline Phase 1 nhận (class đã ép về `0`, box 5
cột, không còn OBB). Chỉ để chạy thử pipeline với vài chục ảnh, không phải
dataset train thật. Ngoại lệ trong `.gitignore` (`!data/phase1_raw/`) để
commit được dù `data/*` bị ignore.

Cách dùng: set env var trước khi mở notebook/chạy script --
```
LPR_RAW_PHASE1=<repo>/data/phase1_raw
```
rồi chạy `01_phase1_data.ipynb` hoặc `python scripts/phase1_build_pool.py`.

## Nội dung

60 ảnh + label: 50 ảnh lấy ngẫu nhiên từ pool đã gộp thật (trải đều 7 bộ
dataset nguồn, phân biệt qua tiền tố `<tên_bộ>__` trong tên file) + 10 ảnh là
bản copy trùng y hệt 10 trong số đó (hậu tố `_dup`) -- để test `dedup_pool`
thật sự phát hiện và loại được ảnh trùng (sau dedup phải còn đúng 50 ảnh).
Label cùng tên (khác đuôi `.txt`), mỗi dòng: `0 cx cy w h` (normalize 0-1).
