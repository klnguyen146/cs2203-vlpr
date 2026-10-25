# Dataset Audit (5 bộ OBB: `congtuu`, `duydieunguyen`, `vehicle_v3i`, `vlp_v2i`, `vlp_v8t6`)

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

Chưa chạy trên pool OBB -- `scripts/phase1_build_pool.py` sẽ tự ghi số liệu vào mục này.
