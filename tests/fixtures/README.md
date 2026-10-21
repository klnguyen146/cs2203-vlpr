# Fixture data cho test local Phase 1

`phase1_merged/images/` + `phase1_merged/labels/`: mô phỏng 1 folder ảnh+label
đã gộp sẵn từ các bộ dataset khác nguồn -- đúng input mà pipeline Phase 1 nhận
(class đã ép về `0`, box 5 cột, không còn OBB). Chỉ để chạy thử pipeline với
vài ảnh, không phải dataset train thật.

Cách dùng: set env var trước khi mở notebook/chạy script --
```
LPR_RAW_PHASE1=<repo>/tests/fixtures/phase1_merged
```
rồi chạy `01_phase1_data.ipynb` hoặc `python scripts/phase1_build_pool.py`.

## Cần thêm gì

Thêm ảnh vào `images/`, label cùng tên (khác đuôi `.txt`) vào `labels/`. Mỗi
dòng label: `0 cx cy w h` (toạ độ normalize 0-1). **~10 ảnh** là đủ để dedup +
split 80/10/10 chạy có ý nghĩa.
