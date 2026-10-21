# Dataset Audit (10 bộ)

Điền tay khi gộp/normalize từng bộ dataset thủ công (trước khi đưa vào 1 folder
chung cho `phase1_build_pool.py`), và xem bằng mắt 20 ảnh/bộ.

| Dataset | # Images | Label type | Format | License | Quality | Use? | Stage |
|---|---|---|---|---|---|---|---|
| | | | | | | | |

**Lưu ý khi điền:**
- Khoảng 30 class tên 0–9, A–Z → có label ký tự, để dành Stage 2.
- 9 cột mỗi dòng label → oriented bounding box (OBB), không trộn với box thường (5 cột).
- Không có `labels/`, chỉ có csv/json chứa chuỗi → dataset chỉ có text, dùng làm test/baseline cho Approach 2, 3.
- Xác nhận riêng: `duphany`, `topkek69` có đúng là ảnh biển crop sẵn kèm chuỗi text không?

## Deduplication

Số ảnh trước / sau khi dedup: 42796 / 22551 (loại 20245 ảnh trùng/gần trùng, phash hamming <= 4 bit).
Dataset nào trùng với dataset nào nhiều nhất (số ảnh chung trong các nhóm trùng):

- `phatphat9blht` <-> `tranhaiquan`: 20648 ảnh
- `baocaovan` <-> `phatphat9blht`: 11071 ảnh
- `baocaovan` <-> `tranhaiquan`: 11071 ảnh
- `nghiaphm20` <-> `ngkhtr`: 9572 ảnh
- `nghiaphm20` <-> `phatphat9blht`: 422 ảnh
- `nghiaphm20` <-> `tranhaiquan`: 422 ảnh
- `ngkhtr` <-> `phatphat9blht`: 422 ảnh
- `ngkhtr` <-> `tranhaiquan`: 422 ảnh
- `baocaovan` <-> `nghiaphm20`: 408 ảnh
- `baocaovan` <-> `ngkhtr`: 408 ảnh
