# Fixture OBB cho test local Phase 1

`images/` + `labels/`: mô phỏng 1 folder ảnh+label đã gộp sẵn từ các bộ dataset
khác nguồn -- đúng input mà pipeline Phase 1 nhận (class đã ép về `0`, OBB 9
cột `cls x1 y1 x2 y2 x3 y3 x4 y4`). Chỉ để chạy thử pipeline với vài chục ảnh, không phải
dataset train thật. Ngoại lệ trong `.gitignore` (`!data/phase1_raw/`) để
commit được dù `data/*` bị ignore.

Cách dùng: local mặc định dùng folder này (`paths.RAW_PHASE1_DIR`), chỉ cần chạy
`01_phase1_data.ipynb` hoặc `python scripts/phase1_build_pool.py`. Muốn dùng
dataset thật ở chỗ khác thì set env `LPR_RAW_PHASE1=<folder>`.

## Nội dung

60 ảnh + label: 50 ảnh lấy ngẫu nhiên (seed 0) từ pool OBB đã gộp thật (12228 ảnh;
10 ảnh/bộ x 5 bộ nguồn `congtuu`, `duydieunguyen`, `vehicle_v3i`, `vlp_v2i`, `vlp_v8t6`,
phân biệt qua tiền tố `<tên_bộ>__` trong tên file) + 10 ảnh là
bản copy trùng y hệt 10 trong số đó (hậu tố `_dup`, 2 ảnh/bộ) -- để test `dedup_pool`
thật sự phát hiện và loại được ảnh trùng (sau dedup phải còn đúng 50 ảnh).
Label cùng tên (khác đuôi `.txt`), mỗi dòng: `0 x1 y1 x2 y2 x3 y3 x4 y4` (normalize 0-1).
