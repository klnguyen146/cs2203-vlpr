# Theo dõi output (reviewer B)

Cập nhật: 2026-11-24. Dữ liệu nặng không nằm trong git; file này liệt kê các video hiện có trong `src/lpr/review/output/` để đối chiếu khi làm tiếp trên máy khác. Tên thư mục kết quả có hậu tố `-<6 hex>` (mã băm đường dẫn ảnh) nên cùng một video ở hai máy có thể khác hậu tố.

Frame (manifest) là số frame của video; Frame trong dataset và Box là số ảnh và số box trong `dataset_B/` sau khi duyệt xong và Lưu & kiểm tra. Video có trong thư mục được coi là đã nhận (trạng thái lấy trong `plan.json`).

| Video | Frame (manifest) | Frame trong dataset | Box | Ghi chú |
|---|---|---|---|---|
| `12h01_24_9_22_c1f3a13d77-e00034` | 256 | 141 | 2422 | vẽ ground truth + duyệt frame |
| `12h25_9_9_22_5404a2d45a-78f8ec` | 212 | 212 | 2566 | vẽ ground truth + duyệt frame |
| `12h_10_9_22_b2a8ef02ff-717503` | 277 | 150 | 2465 | vẽ ground truth + duyệt frame |
| `12h_12_9_22_d79395f3a8-9f6803` | 260 | 260 | 4203 | vẽ ground truth + duyệt frame |
| `12h_13_9_22_d96cdaa958-50f865` | 268 | 268 | 4398 | vẽ ground truth + duyệt frame |
| `12h_14_9_22_ff0f4e318a-942527` | 264 | 264 | 3301 | vẽ ground truth + duyệt frame |
| `12h_14_9_22_ff69bb60e7-db2dcb` | 163 | 73 | 303 | chỉ duyệt frame |
| `12h_15_9_22_bf9887af7b-f400b5` | 273 | 273 | 4586 | vẽ ground truth + duyệt frame |
| `12h_18_9_22_705d4d2b4d-49a1eb` | 70 | 33 | 150 | chỉ duyệt frame |
| `12h_7_9_22_cb56b58f20-b173c4` | 104 | 41 | 260 | chỉ duyệt frame |
| `16h15_15_9_22_1__66d68afea0-be1202` | 253 | 139 | 1670 | chỉ duyệt frame |
| `16h30_15_9_22_0906fc6c4d-2de51a` | 140 | 59 | 207 | chỉ duyệt frame |
| `16h30_7_9_22_26ba155f24-28379e` | 276 | 276 | 4886 | vẽ ground truth + duyệt frame |
| `16h_15_9_22_c6bc3e4417-688fc9` | 120 | 114 | 630 | chỉ duyệt frame |
| `16h_25_9_22_1__e2166b0827-931d20` | 272 | 272 | 5147 | vẽ ground truth + duyệt frame |
| `18h_14_9_22_5c6b2c6ffa-754e8b` | 86 | 40 | 172 | chỉ duyệt frame |
| `29A_424_09_2022_02_17_03_52__193afffa69-565b6b` | 50 | 41 | 59 | vẽ ground truth + duyệt frame |
| `7h30_10_9_22_ba06b1b2bb-281ad7` | 164 | 164 | 2500 | vẽ ground truth + duyệt frame |
| `7h30_15_9_22_558fb45239-5f4a26` | 147 | 56 | 89 | chỉ duyệt frame |
| `7h30_15_9_22_adcfe2938e-d7c4ae` | 241 | 241 | 6825 | vẽ ground truth + duyệt frame |
| `7h30_3_9_22_c49b4cc1b3-5a1ff4` | 45 | 24 | 72 | chỉ duyệt frame |
| `7h30_3_9_22_de08444bd7-918966` | 47 | 43 | 140 | vẽ ground truth + duyệt frame |
| `7h_9_9_22_7be451118b-89322a` | 112 | 36 | 40 | chỉ duyệt frame |
| `YTSave_to_YouTube_Media_YnJ0_5ef620f586` | 337 | 337 | 1280 | vẽ ground truth + duyệt frame |

### Video mới (Khoa, thêm 2026-11-18/19) và split Dataset V3

Chưa có trong bảng 24 video và tổng bên dưới. Dùng làm val/test của Dataset V3 (xem `SPEC.md` mục 1).

| Video | Frame | Box | Split V3 |
|---|---|---|---|
| `v8c7e8101c8-7b74ac` | 339 | 3922 | val |
| `v3dce772186-3ae664` | 272 | 2648 | val |
| `v2a8d0a189d-f982f4` | 330 | 3970 | test |
| `mixed-1a758e` | 215 | 4430 | test |

24 video cũ và 3 dataset ngoài đều thuộc train V3.

Tổng: 24 video · 4437 frame (manifest) · 3557 frame trong dataset · 48371 box.

## Dataset ngoài

Không phải video (ảnh lẻ từ Roboflow), không có `manifest.csv`/`review_B.csv` nên không tính vào bảng và tổng ở trên; chỉ có `dataset_B/` (ảnh, nhãn YOLO, `dataset_index.csv`).

| Dataset | Frame | Box | Chia gốc (train / valid / test) | Nguồn | Ghi chú |
|---|---|---|---|---|---|
| `cph.v1i.yolo26` | 1581 | 4990 | 996 / 250 / 335 | [Roboflow Universe: yydkb-o5xmy/cph](https://universe.roboflow.com/yydkb-o5xmy/cph) | giấy phép CC BY 4.0; export 2026-11-24; lớp `0: plate`; 14 frame không có box; giữ chia gốc ở cột `split_source` |
| `bienso.v1i.yolo26` | 361 | 1430 | 0 / 361 / 0 | [Roboflow Universe: phms-workspace-d7dba/bienso-lszhg](https://universe.roboflow.com/phms-workspace-d7dba/bienso-lszhg) | giấy phép CC BY 4.0; export 2026-11-24 từ bản v1 (2026-11-19) trong workspace riêng; chỉ có tập valid; lớp `0: plate`; 4 frame không có box |
| `plate.v1i.yolo26` | 60 | 453 | 60 / 0 / 0 | [Roboflow (workspace riêng): khanh-linh-nguyen-zbwza/plate-hwl9t](https://app.roboflow.com/khanh-linh-nguyen-zbwza/plate-hwl9t) | giấy phép Private (dataset của nhóm, cần đăng nhập để xem); export 2026-11-24, v1; chỉ có tập train; lớp `0: plate`; 2 ảnh trùng tên gốc `images_jpeg` được thêm 6 ký tự đầu của mã Roboflow để phân biệt |

## Tổng toàn bộ dataset thu được

| | Frame (manifest/gốc) | Frame trong dataset | Box |
|---|---|---|---|
| 24 video của nhóm | 4437 | 3557 | 48371 |
| Dataset ngoài (`cph.v1i.yolo26`, `bienso.v1i.yolo26`, `plate.v1i.yolo26`) | 2002 | 2002 | 6873 |
| **Tổng** | **6439** | **5559** | **55244** |
