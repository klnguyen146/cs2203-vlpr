# Công cụ duyệt nhãn biển số (Review Tool)

Công cụ web chạy trên máy cá nhân giúp **hai người duyệt nhanh nhãn biển số do Stage 2 sinh ra**, loại box sai, gắn cờ box cần sửa, bổ sung biển bị sót, rồi **xuất ra dataset YOLO** (ảnh và nhãn) để train sau này.

- Chạy offline trên `127.0.0.1`, đọc ảnh đã tải về máy, **không sửa dữ liệu gốc** và không ghi lên Drive.
- Mọi thao tác **tự lưu ngay** vào file CSV; đóng trình duyệt hoặc tắt server không mất dữ liệu.
- Đây là bộ lọc và gắn cờ, không phải công cụ vẽ nhãn đầy đủ: việc nhanh (loại dương tính giả, thêm box ngang trục, xác nhận) làm trong công cụ; việc chậm (box xoay, sửa phức tạp) chuyển sang CVAT.

## Mục lục

1. [Cài đặt](#1-cài-đặt)
2. [Bắt đầu nhanh](#2-bắt-đầu-nhanh)
3. [Quy trình hai người](#3-quy-trình-hai-người)
4. [Lấy dữ liệu từ Drive hoặc thư mục local](#4-lấy-dữ-liệu-từ-drive-hoặc-thư-mục-local)
5. [Giao diện và cách duyệt](#5-giao-diện-và-cách-duyệt)
6. [Đầu ra và dataset YOLO](#6-đầu-ra-và-dataset-yolo)
7. [Tham chiếu lệnh](#7-tham-chiếu-lệnh)
8. [Giả định và hạn chế](#8-giả-định-và-hạn-chế)
9. [Xử lý lỗi thường gặp](#9-xử-lý-lỗi-thường-gặp)
10. [Cấu trúc mã nguồn](#10-cấu-trúc-mã-nguồn)
11. [Cấu hình duyệt nhanh](#11-cấu-hình-duyệt-nhanh)
12. [Lọc box nhỏ (tab Lọc box)](#12-lọc-box-nhỏ-tab-lọc-box)
13. [Dataset YOLO: xem, lấy/bỏ, sửa biển (tab Dataset YOLO)](#13-dataset-yolo-xem-lấybỏ-sửa-biển-tab-dataset-yolo)

---

## 1. Cài đặt

Yêu cầu Python ≥ 3.10 và hai thư viện nhẹ (mỗi máy cài một lần):

```bash
pip install opencv-python numpy
```

Không cần `pip install -e .` (lệnh đó kéo cả `ultralytics`/`torch`, chỉ cần khi train model). Chạy mọi lệnh từ **thư mục gốc repo**: `python scripts/review.py <lệnh>`.

Muốn lấy ảnh từ Google Drive, cài thêm [rclone](https://rclone.org) (xem [mục 4](#4-lấy-dữ-liệu-từ-drive-hoặc-thư-mục-local)). Không bắt buộc: có thể dùng thư mục local.

**Nơi lưu kết quả:** trong `src/lpr/review/output/` (đã nằm trong `.gitignore`). Mỗi thư mục dữ liệu bạn nạp có một thư mục kết quả riêng ở đó (tên dạng `<tên thư mục>-<mã ngắn>`), nên nạp thư mục khác không đè kết quả cũ, và nạp lại thư mục cũ thì giữ nguyên những gì đã chấm. Thư mục dựng bằng dòng lệnh nằm ở `output/review_work/` (giá trị mặc định của `--work`). Đổi thư mục gốc bằng biến môi trường `LPR_REVIEW_OUTPUT`.

## 2. Bắt đầu nhanh

**Cách khuyên dùng: chọn thư mục ngay trên giao diện.** Số frame **không cố định**: đúng những frame đang có sẵn trong thư mục bạn chọn.

```bash
python scripts/review.py serve --user A
```

**Tự tiếp tục việc đang làm dở:** khi khởi động mà không chỉ định `--work`, tool tự mở lại thư mục bạn làm lần trước (ghi ở `output/last_<user>.json`; chưa có thì lấy thư mục có kết quả duyệt của bạn sửa gần nhất) và mở lại đúng tab đang dùng, nên **không cần nạp lại dữ liệu**. Mọi quyết định đã tự lưu từng thao tác nên không mất gì khi tắt đột ngột. Tool không tự mở lại (và báo lý do ở thanh thông báo và terminal) nếu thư mục ảnh đã nhớ không còn trên máy này hoặc server khác đang giữ thư mục đó; khi đó nạp lại ở tab **Dữ liệu**. Truyền `--work` tường minh thì dùng đúng thư mục đó. Chỉ lịch sử hoàn tác (`Z`) không giữ qua lần khởi động.

Khi chưa nạp thư mục nào, giao diện mở ở tab **Dữ liệu** (các tab duyệt tạm khóa). Khung **Nguồn dữ liệu** có hai chế độ: **Thư mục local** (bấm **Chọn thư mục…** rồi **Nạp thư mục này**) hoặc **Google Drive (qua rclone)** (nhập đường dẫn Drive, chọn thư mục tải về, bấm **Tải về và nạp**; xem [mục 4](#4-lấy-dữ-liệu-từ-drive-hoặc-thư-mục-local)). Chọn được thư mục video (ví dụ `17h30_19_9_22_5bad2e6d94`), thư mục signature hoặc thư mục gốc Stage 2. Công cụ lấy **tất cả frame đang có sẵn trong thư mục `frames/`** (cùng cấp với `plate_crops`, `plates.json`, `done.json`) mà `plates.json` có biển; không lấy mẫu, không giới hạn số frame, và báo số frame bị bỏ qua vì chưa có ảnh. Crop được cắt từ frame nên không cần `plate_crops/`. Thêm ảnh vào `frames/` rồi nạp lại thì các frame mới xuất hiện, kết quả cũ giữ nguyên. Chọn thư mục chứa **nhiều video** (gốc Stage 2, hoặc tải nhiều thư mục từ Drive) thì công cụ **tách thành một thư mục kết quả riêng cho từng video**, đặt tên theo video (ví dụ `12h_5_9_22_9b96b717b8-5e2cdb`) và mở video chưa duyệt đầu tiên; kết quả các video không bị trộn với nhau, và video đã làm trước đó được nối lại đúng thư mục cũ. Muốn đổi video thì mở thư mục khác ở danh sách thư mục kết quả.

Chỉ video có `done.json` mới được tính. Chia train/val/test theo video (băm tên video). Chế độ này dành cho một người duyệt toàn bộ frame trong thư mục; chia việc cho hai người và kiểm tra chéo dùng dòng lệnh (mục 3).

**Thử bằng dữ liệu giả** (không cần Drive):

```bash
python scripts/review.py demo /tmp/rv_demo
python scripts/review.py build --source /tmp/rv_demo/stage2 --blind-dir /tmp/rv_demo/raw
python scripts/review.py assign --calibration 5
python scripts/review.py serve --user A
```

Mở http://127.0.0.1:8765 (`Ctrl+C` để tắt). Nếu thư mục `--work` đã có dữ liệu cũ không khớp, dùng `--work` mới.

**Dòng lệnh tương đương** (cho người quen terminal hoặc để chạy lại tự động), giả sử Stage 2 đã tải về `./stage2`:

```bash
python scripts/review.py build --source ./stage2 --per-camera 200
python scripts/review.py assign --calibration 50
python scripts/review.py serve --user A --images-root ./stage2
```

## 3. Quy trình hai người

Hai người làm độc lập trên hai máy, mỗi người ghi file riêng nên không xung đột.

1. **Người A dựng một lần** bằng dòng lệnh `build` (chọn mẫu, tạo manifest) rồi `assign` (chia việc). Chỉ làm **một lần**: dựng lại sẽ chọn mẫu khác và làm hai máy lệch nhau.
2. **Gửi cả thư mục kết quả** (`output/review_work/`) cho người B (Drive hoặc branch riêng) để B đặt vào `output/` của máy mình. B **không** dựng lại; B khởi động với `--images-root ./stage2` (đường dẫn Stage 2 trên máy B).
3. **Mỗi máy lấy ảnh của mình** ([mục 4](#4-lấy-dữ-liệu-từ-drive-hoặc-thư-mục-local)): chỉ các frame được giao cho mình.
4. **Mỗi người duyệt:**
   ```bash
   python scripts/review.py serve --user A --images-root ./stage2
   python scripts/review.py serve --user B --images-root ./stage2     # máy của B
   ```
5. **Gộp:** gom `review_A.csv`, `review_B.csv` (và `events_*.jsonl`) vào cùng một `review_work/` rồi chạy `merge`:
   ```bash
   python scripts/review.py merge --stage2-root ./stage2
   ```
   `merge` dừng, không xuất dữ liệu, nếu còn crop `unsure`, `plates.json` gốc bị đổi (so băm) hoặc có `sample_id` trùng người duyệt chính. Thêm `--force` để vẫn xuất phần hợp lệ. Máy chạy `merge` cần có `plates.json` gốc.

**Cách chia việc:** chia theo video (cân tải theo số biển dự đoán). Người kia kiểm tra chéo 100% frame val/test và khoảng 15% frame train. Một số frame **hiệu chuẩn** được cả hai gán độc lập (ẩn box nháp) để đo độ đồng thuận (đề xuất: ≥ 90% box khớp ở IoU ≥ 0.5 và IoU trung bình ≥ 0.8).

**Chỉ một server cho mỗi (thư mục `--work`, người duyệt):** file `review_<user>.lock` giữ PID và cổng. Server thứ hai bị từ chối kèm địa chỉ server đang chạy. Khóa tự xóa khi tắt server (`Ctrl+C` hoặc `kill`); nếu tiến trình chết đột ngột, khóa cũ tự bị thay ở lần chạy sau. Cổng bận thì tự thử cổng kế tiếp (8765, 8766, ...). Khóa chỉ chặn trên cùng một máy.

## 4. Lấy dữ liệu từ Drive hoặc thư mục local

### Cấu trúc Stage 2

```text
stage2_plate_candidates/<video_id>/<signature>/
├── frames/        # ảnh frame
├── plate_crops/   # không cần tải: công cụ tự cắt crop từ frame
├── done.json      # chỉ video có file này mới được lấy
└── plates.json    # {"frames": {"<file>.jpg": {frame_index, width, height, plates: [...], vehicles: [...]}}}
```

Với 519 video và chỉ cần khoảng vài nghìn frame, **nên dùng rclone**: chỉ tải đúng frame được giao, chạy lại chỉ tải phần còn thiếu. Tải tay từng thư mục chỉ hợp lý khi cần vài video.

### Ba cách lấy

**Cách 1, trên giao diện (khuyên dùng):** khung **Nguồn dữ liệu** ở tab **Dữ liệu** (tab mặc định khi mở công cụ) có hai chế độ. **Thư mục local:** chọn thư mục đã có sẵn trên máy và nạp tại chỗ (không sao chép). **Google Drive (qua rclone):** nhập đường dẫn Drive tới thư mục video (hoặc gốc Stage 2), tick "Được chia sẻ với tôi" nếu cần, chọn thư mục tải về trên máy (mặc định `data/stage2`); công cụ tải cả thư mục **trừ `plate_crops`** rồi nạp tất cả frame trong `frames/`; chạy lại chỉ tải phần còn thiếu. Ô **thư mục local dự phòng**: nếu lấy từ Drive lỗi (chưa cài rclone, sai đường dẫn, mất mạng) thì tự nạp thư mục đó. Có nhật ký chạy trực tiếp. Hướng dẫn kết nối Drive kèm nút sao chép lệnh nằm ở cột phải. Các ô đường dẫn thư mục có nút **Chọn thư mục…**: trên macOS mở **hộp thoại chọn thư mục của Finder**; trên Windows/Linux mở hộp thoại tkinter nếu Python có sẵn; nếu hộp thoại hệ thống không mở được thì tự dùng hộp duyệt thư mục trong trang.

**Cách 2, dòng lệnh:**

```bash
# trước khi build: chỉ lấy plates.json và done.json (nhẹ)
python scripts/review.py fetch --what meta --from drive --source gdrive:CV_dataset/preprocessing/v4/stage2_plate_candidates --shared-with-me --dest ./stage2 --fallback-local /thư/mục/local
# sau build và assign: chỉ lấy ảnh còn thiếu theo manifest
python scripts/review.py fetch --what images --from drive --source gdrive:CV_dataset/preprocessing/v4/stage2_plate_candidates --shared-with-me --dest ./stage2 --fallback-local /thư/mục/local
```

`--from local --source <thư mục>` chép từ thư mục có sẵn trên máy (kể cả thư mục của Google Drive for Desktop).

**Cách 3, tự dùng rclone** với danh sách do `build` tạo ra:

```bash
rclone copy "gdrive:CV_dataset/preprocessing/v4/stage2_plate_candidates" ./stage2 --drive-shared-with-me --files-from src/lpr/review/output/review_work/needed.txt -P
```

### Cấu hình rclone (một lần)

1. **Cài:** `brew install rclone` (macOS), `winget install Rclone.Rclone` (Windows), hoặc tải ở rclone.org/downloads.
2. **Kết nối Google:** chạy `rclone config`, chọn `n` (New remote), đặt tên `gdrive`, storage `drive`, nhập `client_id` và `client_secret` **của riêng bạn** (client_id dùng chung của rclone sẽ ngừng hoạt động trong 2026; nếu rclone hỏi `Continue using the shared client_id anyway?` thì chọn `n`; cách tạo ở bước 2b bên dưới), scope `2` (`drive.readonly`, chỉ đọc), `Edit advanced config: n`, `Use web browser to automatically authenticate: y` (đăng nhập **đúng tài khoản Google được chia sẻ thư mục dữ liệu**), `Configure as a Shared Drive: n`, xác nhận `y`, thoát `q`. Token lưu ở `~/.config/rclone/rclone.conf`, công cụ này không đọc và không gửi đi.
   **2b. Tạo client_id riêng (một lần, khoảng 10 phút)**, theo [rclone.org/drive](https://rclone.org/drive/#making-your-own-client-id). Đăng nhập `console.cloud.google.com` bằng **đúng email Google được chia sẻ thư mục dữ liệu**; mỗi người (Khoa, Linh) làm trên tài khoản của mình. Chọn hoặc tạo một project, rồi:
   1. **Bật Google Drive API:** **APIs & Services → Library**, tìm `Google Drive API`, mở thẻ và bấm **Enable**.
   2. **OAuth consent screen** (hoặc *Google Auth Platform*): **User Type = External**, **Create**. Điền **App name** (tên bất kỳ), **User support email** (email của bạn), **Developer contact information** (email của bạn). Bấm **Save and Continue**: bước **Scopes** để trống; bước **Test users** bấm **+ ADD USERS**, nhập **chính xác email Google của bạn**, **Add**, **Save and Continue** (nếu hai người dùng chung một client_id thì thêm cả hai email). Cuối cùng **Back to Dashboard**.
   3. **Credentials → + CREATE CREDENTIALS → OAuth client ID**, **Application type = Desktop app**, đặt tên tùy ý, **Create**. Sao chép **Client ID** và **Client secret** từ hộp thoại hiện ra rồi dán vào `rclone config`.
   4. **Tạo remote trong rclone.** Cách 1 (hỏi đáp): dán Client ID và Client secret vào hai câu hỏi của `rclone config`. Cách 2 (một lệnh, nên dùng khi cần làm lại), thay hai giá trị vừa sao chép:

      ```
      rclone config delete gdrive
      rclone config create gdrive drive client_id=YOUR_CLIENT_ID client_secret=YOUR_CLIENT_SECRET scope=drive.readonly
      ```

      Lệnh `delete` không in gì. Lệnh `create` mở trình duyệt để đăng nhập và cho phép quyền chỉ đọc; nếu Google báo "app chưa được xác minh" thì bấm **Advanced → Go to … (unsafe)** vì đây là app của chính bạn. Client secret chỉ lưu trong `~/.config/rclone/rclone.conf`, đừng dán vào chat hay đưa lên git.
   5. **Kiểm tra kết nối:** chạy `rclone lsd gdrive: --drive-shared-with-me`. Thấy danh sách thư mục được chia sẻ (ví dụ có `CV_dataset`) là xong.

   Lỗi `403 access_denied` khi đăng nhập nghĩa là email chưa nằm trong **Test users**. Ứng dụng ở trạng thái *Testing* làm token **hết hạn sau 7 ngày** (khi đó chạy `rclone config reconnect gdrive:`); đặt **Publishing status → In production** để khỏi phải làm lại hằng tuần (không cần Google xác minh khi chỉ bạn dùng). Google Drive API miễn phí, không cần nhập thẻ thanh toán.
3. **Tìm đường dẫn:** `rclone lsd gdrive: --drive-shared-with-me` liệt kê thư mục được chia sẻ; đi vào từng cấp bằng `rclone lsf "gdrive:<đường dẫn>" --drive-shared-with-me --dirs-only` tới khi thấy `stage2_plate_candidates`. Nếu không thấy, thêm thư mục vào "Drive của tôi" bằng lối tắt rồi dùng đường dẫn từ My Drive (không cần cờ chia sẻ).
4. **Điền vào tab Dữ liệu:** remote dạng `gdrive:<đường dẫn tới stage2_plate_candidates>`.

### An toàn khi dùng rclone

- **Công cụ chỉ đọc từ Drive:** scope `drive.readonly` không cho sửa hay xóa file trên Drive, và công cụ chỉ chạy `rclone copy` (không `sync`, không tải lên). Công cụ không đọc hay gửi token đi đâu.
- **Rủi ro chính là file token** `~/.config/rclone/rclone.conf` (nằm ngoài repo, không bao giờ được commit hay chia sẻ). Ai có file này đọc được **toàn bộ Drive** của tài khoản đó (scope chỉ giới hạn quyền đọc, không giới hạn theo thư mục). Giảm rủi ro: đặt mật khẩu cho cấu hình (`rclone config` rồi `s`; khi đó đặt biến `RCLONE_CONFIG_PASS` trước khi chạy `serve`), dùng một tài khoản Google riêng chỉ được chia sẻ thư mục dữ liệu, và khi xong thì thu hồi: `rclone config delete gdrive` và gỡ quyền ở myaccount.google.com/permissions.
- **Cài rclone từ nguồn chính thức** (`brew install rclone` hoặc rclone.org), không dùng bản tải từ trang lạ.
- **Server của công cụ chỉ nghe `127.0.0.1`** và từ chối yêu cầu có `Host` hoặc `Origin` không phải của chính nó, nên trang web khác đang mở trong trình duyệt không thể bấm nút thay bạn.

Tên remote và đường dẫn trong ví dụ chỉ là minh họa. Ảnh của tập không thiên lệch (`_blind/`) không lấy được từ Stage 2, hãy đặt thủ công vào `<thư mục Stage 2>/_blind/<camera>/`.

## 5. Giao diện và cách duyệt

Giao diện có hai hàng cố định ở trên cùng:

- **Hàng 1:** tên công cụ kèm nhãn `<người duyệt> · <thư mục>`; nhóm **tab duyệt** (Lưới crop, Unsure, Frame, Đã xử lý, Dataset; huy hiệu là số mục còn lại; mờ khi chưa nạp dữ liệu); nhóm **tab thiết lập** nhẹ hơn (Dữ liệu, Phân công, Dataset YOLO, Cấu hình ([mục 11](#11-cấu-hình-duyệt-nhanh)), Hướng dẫn); bên phải là thanh tiến độ crop và frame, rồi nút **Lưu & kiểm tra**.
- **Hàng 2 (chỉ hiện khi có nội dung):** bên trái là công cụ của màn hình đang mở, chia nhóm có nhãn nhỏ (**Danh sách** Frame/Crop, **Lọc** theo trạng thái, **Sắp xếp**, hiển thị bbox, nút **Chọn cả trang**); bên phải là các **cảnh báo bấm được**: `N unsure chưa xử lý` (mở tab Unsure), `✎ Vẽ lại N biển F` (mở hàng đợi vẽ lại), `Ẩn N frame trùng`, `Gom N biển đứng yên` và `Gom N biển giả cùng vị trí` (mở Cấu hình).

Trong lưới crop, một thanh duy nhất gồm số crop, số trang và phân trang (có thêm một thanh phân trang ở cuối lưới), kèm bảng phím tắt gọn chia nhóm Chốt, Xem, Chọn, Khác. Bấm **Ẩn ×** để ẩn bảng phím tắt (nút **⌨ Phím tắt** hiện lại; lựa chọn được nhớ).

### Trạng thái của một biển

| Phím | Trạng thái | Ý nghĩa |
|---|---|---|
| `Y` | Giữ (`keep`) | Biển thật, box bao trọn |
| `N` | Loại (`false_positive`) | Không phải biển, hoặc box chỉ chứa một phần quá nhiều |
| `F` | Cần sửa (`needs_fix`) | Biển thật nhưng box lệch/cắt ký tự/gộp hai biển. Vẽ lại ngay bằng `D` (xem bên dưới) hoặc sửa bằng CVAT |
| `U` | Chưa chắc (`unsure`) | Không đoán; xử lý sau ở tab Unsure (nên giữ dưới khoảng 5% số crop) |
| `E` | Mơ hồ (`ambiguous`) | Xem cả frame vẫn không quyết định được; **loại khỏi tập test** |

### Lưới crop

Hiện crop chưa duyệt (crop vừa chốt `Y/N/F/U` hoặc vẽ lại xong **rời khỏi lưới ngay**, crop kế dồn vào vị trí đó; trang trống thì tự nạp trang kế; `Z` đưa crop vừa chốt quay lại; xem lại crop đã chốt ở **Đã xử lý → Crop**), xếp **chắc đúng trước** (mặc định, để lướt rồi chọn cả trang bằng `A` và chấp nhận hàng loạt nhóm chắc đúng; đổi sang **đáng nghi trước** ở ô Thứ tự trên thanh trên cùng khi muốn soát các ca khó trước; **box rộng nhất trước** hoặc **box nhỏ nhất trước** sắp theo bề rộng bbox: với crop confidence thấp, box to thường là mảng xe mờ, trên video thử khoảng 77% crop rộng từ 40 px là biển giả nên các trang đầu gần như toàn biển giả để loại hàng loạt, còn crop nhỏ dưới 20 px khoảng 75% là biển thật). Điểm đáng nghi tính từ các cờ như box ngoài xe, tỷ lệ cạnh lạ, quá nhỏ, trùng nhau, bị cắt ở mép, confidence thấp. Chỉ dùng để sắp thứ tự, không quyết định đúng sai.

- **Crop có thêm nền** quanh bbox (khoảng 25% chiều rộng mỗi bên, 37,5% chiều cao mỗi bên) để dễ nhìn; **khung xanh lá viền trắng là bbox thật** (ô "Hiện khung bbox" để tắt).
- **`Space`** mở khung xem lớn cho crop đang chọn, có hai chế độ đổi qua lại bằng **`V`** (hoặc `Tab`, hoặc bấm nút trên khung):
  - **Crop phóng to** (mặc định): đúng vùng bbox ở kích thước gốc, phóng nguyên số lần, không thêm nền.
  - **Cả frame**: frame đầy đủ có zoom/kéo, bbox của crop được khoanh bằng khung vàng và một **vòng tròn vàng** (để dễ thấy khi biển rất nhỏ so với frame); các biển khác trong frame vẽ mờ theo màu trạng thái. `0` phóng vào box hoặc quay về cả frame. Thanh dưới ghi kích thước frame, kích thước bbox và số biển trong frame.

  Trong khung xem vẫn chấm `Y/N/F/U`, vẽ lại bằng `D`, chuyển crop bằng `←/→`; chế độ đang chọn được giữ khi chuyển crop và khi mở lại. `Space` hoặc `Esc` để đóng.
- **`V`** xem cả frame của crop đó (chuyển sang giao diện Unsure).
- **Nhãn đỏ ×N** ở góc ô crop (khi bật **Gom biển giả cùng vị trí**, [mục 11](#11-cấu-hình-duyệt-nhanh)): biển này dẫn đầu một nhóm N biển giống nhau ở cùng vị trí; bấm `N` loại cả nhóm, `Y/F/U` thì các biển còn lại quay về lưới.
- **`R`** chọn cả hàng (các ô được chọn phủ màu xanh dương kèm chữ ✓ đã chọn; bấm `R` lần nữa để bỏ chọn; `Y/N/F/U` sau đó áp cho mọi ô đã chọn); **`A`** chỉ chọn cả trang (bấm lại để bỏ chọn), không tự chốt; sau đó bạn bấm `Y/N/F/U` để áp cho mọi ô đã chọn. Khi đã có ô được chọn, **bấm vào một ô** để bật/tắt chọn ô đó (cách nhanh: `A`, bấm bỏ chọn vài biển thật, rồi `N`); **Shift+bấm** chọn cả dải từ ô đang trỏ, **Ctrl/Cmd+bấm** bật/tắt từng ô kể cả khi chưa chọn gì.
- **`D`** **vẽ lại box** cho crop đang chọn (dùng nhất cho crop đã đánh `F`): mở khung phóng frame quanh biển, box cũ là khung vàng nét đứt. Cách chỉnh nhanh nhất là **sửa box có sẵn** thay vì vẽ lại từ đầu (chi tiết ở [mục 11](#11-cấu-hình-duyệt-nhanh)): kéo cạnh/góc, kéo trong box để dời, phím mũi tên, hoặc bấm `S` dùng box gợi ý (cyan). **Enter** để lưu thì biển tự chuyển thành `Y` với box mới và tự sang biển `F` kế tiếp, `Esc` để hủy, `Z` hoàn tác. Box mới được dùng cho crop, nhãn YOLO và `plates_verified`; box gốc của detector lưu ở cột `note` của `review_A.csv`. Lọc crop `F` ở tab **Đã xử lý → Crop → Hiện: Cần sửa (CVAT)**. Ở tab Frame mỗi dòng biển có nút **Vẽ lại** (hoặc phím `D`).
- **Phân trang** ở trên và dưới lưới (‹ Trước, số trang, Sau ›, ô "Đến trang") và ô **Mỗi trang** (20, 40, 60, 100, 200; mặc định 40, được nhớ). `PgUp/PgDn` vẫn dùng được.

### Unsure

Hàng đợi các crop đã đánh `U`. Mỗi ca hiện cả frame với box đang xét nổi bật (các box khác mờ đi), cuộn để zoom, kéo để di chuyển, kèm các crop cùng frame và cùng track ở frame khác. Quyết định `Y/N/F`, hoặc `E` nếu vẫn không chắc; `←/→` chuyển ca; `0` đổi zoom; `Esc` quay lại.

### Frame

Tab **Frame (N chưa xử lý)** chỉ chứa frame chưa xử lý. Dùng để tìm biển bị sót và xác nhận cả ảnh.

**Frame tự được coi là đã duyệt:** khi mọi biển trong frame đã chốt `Y`, `N` hoặc `E` (không còn chưa duyệt, `U` hay `F`) thì frame tính là **đã duyệt (tự động)**: tính vào tiến độ frame, rời hàng đợi tab Frame và hiện ở **Đã xử lý → Frame** kèm nhãn "(tự động)". Đổi một biển về `F` hoặc `U` thì frame hết trạng thái này. Chỉ là hiển thị và tiến độ: dataset vẫn chỉ phụ thuộc vào các biển, và trạng thái tự động không được ghi vào file kết quả. Mở frame đó rồi bấm **Bỏ đánh dấu** để đưa lại hàng đợi (ví dụ để kiểm tra xe thiếu biển); lúc này duyệt tay vẫn cần xử lý các xe cảnh báo như thường lệ. Frame ẩn box nháp (hiệu chuẩn, không thiên lệch) không tự duyệt.

- Mỗi box biển có **số** trên ảnh trùng số trong danh sách bên phải; rê chuột vào dòng để làm nổi box. Mỗi dòng có nút `Y/N/F/U`.
- **Khung cam** (nhãn `Xe A ?`, `Xe B ?`...) là xe chưa có box biển nào. Mỗi xe cần một lý do (*Không thấy biển*, *Biển quá nhỏ*, *Không chắc*) hoặc bạn vẽ biển bị sót bằng *Vẽ biển (`M`)*. Xe đã xử lý chuyển sang khung xám nét đứt.
- Thẻ **Việc cần làm trước khi duyệt frame** liệt kê còn bao nhiêu biển chưa quyết định, biển "Cần sửa", xe chưa xử lý. Khi hết việc, thẻ chuyển xanh với nút **Duyệt frame và sang frame sau** (`Enter`).
- Frame chỉ duyệt được khi hết biển `pending`/`unsure`/`needs_fix` và mọi xe cảnh báo đã có lý do. Frame có biển "Cần sửa" **không vào dataset** cho tới khi bạn đổi lại Giữ/Loại.
- Cả frame có thể chuyển **Cần sửa (CVAT)** hoặc **Loại frame** (ghi lý do: nhòe toàn bộ, trùng, không phù hợp).
- Frame thuộc **tập hiệu chuẩn** hoặc **tập không thiên lệch** ẩn box nháp: bạn tự vẽ mọi biển bằng `M`.

### Đã xử lý

Hai mục phụ: **Frame** (ảnh thu nhỏ có vẽ box theo màu trạng thái, mới nhất trước, lọc theo Đã duyệt / Cần sửa / Đã loại; bấm vào để mở lại và sửa; **Bỏ đánh dấu** đưa frame về hàng đợi) và **Crop** (các crop đã có quyết định, vẫn đổi quyết định bằng phím). Thanh lọc có nút **Tất cả, Y Giữ, N Loại, F Cần sửa, U Chưa chắc, E Mơ hồ**, mỗi nút kèm số lượng và cập nhật ngay khi bạn đổi quyết định. Ở mục **Frame** có nút lọc **Tất cả, Đã duyệt, Cần sửa (CVAT), Đã loại**.

### Dataset

Trang kiểm tra để **không bị trùng lặp hay mất frame** giữa quyết định của bạn và file thật trong `dataset_<user>/`. Công cụ so từng frame với ảnh và nhãn trên đĩa (nhãn so từng dòng với nhãn sẽ xuất), rồi chia thành năm nhóm:

| Nhóm | Ý nghĩa |
|---|---|
| **Đã vào dataset** | Có ảnh và nhãn trên đĩa, khớp đúng quyết định hiện tại |
| **Cần lưu lại** | Đã đủ điều kiện nhưng chưa có file, hoặc nhãn đã đổi sau lần Lưu trước (ví dụ bạn đổi Y thành N, hoặc vẽ lại box) |
| **Chưa xác minh đủ** | Đã chấm một phần: còn biển chưa chấm, biển Cần sửa, hoặc frame bị loại. Xếp frame gần xong nhất lên đầu, kèm "còn N biển chưa chấm, x Y / y biển" |
| **Chưa chấm** | Chưa có quyết định nào. Xếp frame ít biển nhất lên đầu |
| **Thừa trên đĩa** | File đang nằm trong dataset nhưng frame không còn đủ điều kiện; **lần Lưu tiếp theo sẽ xóa các file này** |

Bấm vào một frame để mở và chấm nốt (nút **← Về trang Dataset** quay lại). Nút **Lưu & cập nhật dataset** ghi lại ngay. Mỗi frame chỉ có một ảnh và một nhãn, đặt tên theo mã frame, nên không thể bị thêm trùng; quyết định đổi thì được ghi đè ở lần Lưu.

### Phân công

Tab **Phân công** chia video cho từng người và hiện tiến độ của cả nhóm. Phía trên bảng video có **bảng tổng** theo từng người và **Tổng cả nhóm**: số video xong, số frame đã duyệt xong và số crop đã chốt (Y hoặc N). Số liệu lấy từ file tiến độ của từng người (`team/progress_<user>.json`, người kia nhận qua `git pull`), tính theo mọi video có trong file chứ không chỉ video được giao. Video cả hai cùng duyệt được tính ở cả hai người và có ghi chú dưới bảng. Video mới trên Drive được giao người phụ trách **tự động** theo băm tên (kết quả cố định, chia đều ~50/50): vừa khi bấm **Đồng bộ từ Drive**, vừa khi nạp một thư mục mà video chưa có trong kế hoạch (tool ghi vào nhật ký video nào giao cho ai). Dùng băm thay cho số ngẫu nhiên mỗi lần để hai máy ra cùng kết quả mà không cần gửi file; muốn đổi người thì sửa tay trong bảng. Mỗi lần mở tab, tool **quét lại mọi thư mục trong `output/`** (đọc `review_<user>.csv` trên đĩa, có cache theo thời điểm sửa file) nên số liệu luôn khớp với output, kể cả thư mục chưa nạp trong phiên này; khóa video lấy theo tên thư mục kết quả nên frame giải nén vào thư mục tên khác (vd `Downloads`) vẫn khớp kế hoạch. Mỗi lần lưu, tool **gộp** tiến độ của thư mục đang mở vào các video đã có trong file (không ghi đè), nên chuyển sang thư mục khác không làm mất tiến độ các thư mục đã làm trước. Thanh lọc video có thêm nút **Xong: <tên>** cho từng người, chỉ hiện các video người đó đã chấm xong (kể cả video không được giao cho họ), kèm số lượng.

### Dataset YOLO

Tab **Dataset YOLO** liệt kê các thư mục `dataset_<user>/` bạn đã xuất (một thư mục cho mỗi thư mục dữ liệu đã nạp) kèm số ảnh, số file nhãn, có `data.yaml` hay không, và tổng cộng. Mỗi dòng có nút **Sao chép** đường dẫn. Dataset nằm trong `output/` nên không được commit lên git; trước khi train cần gom dataset của cả hai người về một nơi (xem [mục 6](#6-đầu-ra-và-dataset-yolo)). Danh sách này trước đây nằm trong tab Phân công và hộp nhắc commit. Cuối tab có thẻ **Lọc box nhỏ** (lọc nhanh các dataset đang đặt Lấy theo ngưỡng, nằm ở cột bên phải; **ghi đè thẳng vào `output/`**, không hoàn tác được nên nên bấm Xem trước trước). Muốn xem lại từng frame, đổi tay và chép sang thư mục khác thì dùng tab **Lọc box**, xem [mục 12](#12-lọc-box-nhỏ-tab-lọc-box).

### Dữ liệu

Trạng thái ảnh có trên máy, form lấy ảnh từ Drive hoặc local, hướng dẫn rclone ([mục 4](#4-lấy-dữ-liệu-từ-drive-hoặc-thư-mục-local)).

### Lưu & kiểm tra (`Ctrl+S`)

Dù đã tự lưu, nút này **ghi lại, đọc ngược file trên đĩa để so với bộ nhớ**, rồi hiện: đường dẫn file kết quả, số Y/N/F/U/mơ hồ/chưa duyệt, số box vẽ tay, số frame theo trạng thái và cảnh báo (còn pending, còn unsure, thiếu ảnh). Mỗi lần lưu còn **xuất lại dataset YOLO** của bạn ([mục 6](#6-đầu-ra-và-dataset-yolo)). Khi hết pending và unsure, hộp thoại báo đã sẵn sàng tắt server và chạy `merge`.

### Phím tắt

| Màn hình | Phím |
|---|---|
| Lưới crop | `Y` `N` `F` `U` · `Space` phóng to crop / xem cả frame · `V` xem frame ở màn hình Unsure · `R` chọn hàng · `A` chọn cả trang · `Z` hoàn tác · mũi tên · `PgUp/PgDn` |
| Khung xem (Space) | `Y` `N` `F` `U` · `D` vẽ lại · `←/→` chuyển crop · `V`/`Tab` đổi crop phóng to và cả frame · `0` phóng vào box (chế độ cả frame) · `Space`/`Esc` đóng |
| Vẽ lại box | Kéo cạnh/góc · mũi tên dời box (`Alt` bước lớn) · `Shift`+mũi tên đổi cỡ · `S` box gợi ý · `O` box cũ · `Z` hoàn tác · `N` loại biển khỏi hàng đợi · `Y` giữ box cũ · `Tab`/`Shift+Tab` biển kế/trước · `Enter` lưu · `Esc` hủy |
| Unsure | `Y` `N` `F` · `E` mơ hồ · `←/→` · `0` đổi zoom · `Esc` quay lại |
| Frame | `Enter` duyệt frame · `←/→` đổi frame · `G` giữ hết biển chưa duyệt · `M` vẽ biển · `Z` hoàn tác · biển đang chọn: `Y/N/F/U/E`, `X` xóa · xe đang chọn: `1` không thấy biển, `2` biển quá nhỏ, `3` không chắc · `A` nhận gợi ý |
| Chung | `Ctrl+S` lưu & kiểm tra |

Hoàn tác (`Z`) chỉ giữ trong phiên server đang chạy.

## 6. Đầu ra và dataset YOLO

Tất cả nằm trong thư mục `--work` (mặc định `src/lpr/review/output/review_work/`).

| File | Nội dung |
|---|---|
| `manifest.csv`, `assignments.csv`, `detections.json`, `needed.txt` | Do `build` và `assign` tạo; dùng chung cho cả hai người |
| `review_A.csv`, `review_B.csv` | Quyết định của từng người (mỗi thao tác ghi ngay) |
| `events_A.jsonl`, `events_B.jsonl` | Nhật ký thao tác (tính giây/frame) |
| `unsure_report_A.csv`, `_B.csv` | Thống kê `U`/mơ hồ theo ngày (tạo khi tắt server hoặc `report`) |
| `dataset_A/`, `dataset_B/` | Dataset YOLO riêng của từng người, **cập nhật mỗi lần bấm Lưu** |
| `review_status.csv`, `plates_verified_A.json`, `_B.json`, `dataset/`, `cvat_queue.csv`, `review_stats.json` | Do `merge` tạo: trạng thái từng frame sau gộp, bản `plates.json` đã lọc, dataset gộp cả hai người, danh sách cần sửa bằng CVAT, thống kê và độ đồng thuận |

### Cấu trúc dataset

```text
dataset_A/
├── images/<sample_id>.jpg    # hardlink tới ảnh gốc, không tốn thêm dung lượng
├── labels/<sample_id>.txt    # YOLO: class x_center y_center w h (chuẩn hóa), class 0 = plate
├── data.yaml                 # train và val cùng trỏ vào images/ (tạm thời)
└── dataset_index.csv         # sample_id, split_source, camera, exclude_from_test, n_boxes
```

- **Hiện gộp chung một tập**, chưa chia train/val/test. Vì `val` đang trỏ vào chính `images/`, số liệu val khi train lúc này không có ý nghĩa đánh giá.
- Khi cần chia, dùng `dataset_index.csv`: cột `split_source` là cách chia theo video đã có trong manifest; frame có `exclude_from_test = 1` (nhãn mơ hồ hoặc quá nhiều biển quá nhỏ) không nên đưa vào test.
- **Quy tắc vào dataset:** một frame chỉ vào dataset khi **mọi** biển trong frame đã được chấm Y hoặc N (không còn chưa chấm, `Chưa chắc` hay `Cần sửa`) và có ít nhất một Y. Biển chưa chấm sẽ thành biển thiếu nhãn khi train nên frame đó chưa được xuất; vì vậy chấm vài crop Y rải rác trong lưới chưa làm ảnh xuất hiện trong `dataset_A/`. Hộp thoại **Lưu & kiểm tra** nêu rõ có bao nhiêu frame chưa đủ điều kiện, lý do, và bao nhiêu biển Y đang chờ. Cách nhanh: tab Frame, `G` (giữ hết biển chưa duyệt) rồi `Enter`. Mỗi lần xuất, file thừa của lần trước (do bạn đổi quyết định) được xóa.
- Hardlink không đi qua ổ đĩa khác: nếu `review_work` và ảnh ở hai ổ thì tự chuyển sang sao chép. Chép dataset sang máy khác (zip, Drive) thì ảnh được sao chép đầy đủ.
- Box là hộp ngang trục (từ `bbox`), phù hợp YOLO thường. Box xoay (OBB) làm ở CVAT theo spec.

## 7. Tham chiếu lệnh

`python scripts/review.py <lệnh> [tùy chọn]`; mọi lệnh (trừ `demo`) nhận `--work <thư mục>` (mặc định như ở [mục 1](#1-cài-đặt)). `serve` chạy được cả khi `--work` chưa có bộ dữ liệu (chế độ thiết lập).

| Lệnh | Tác dụng | Tùy chọn chính |
|---|---|---|
| `demo <thư mục>` | Sinh dữ liệu giả để thử | |
| `build` | Chọn mẫu và dựng manifest từ `plates.json` | `--source <thư mục...>`, `--pool`, `--per-camera 200`, `--blind-dir`, `--blind-per-camera 40`, `--seed` |
| `assign` | Chia việc cho hai người | `--users A B`, `--calibration 50`, `--seed` |
| `serve` | Mở giao diện duyệt | `--user A`, `--port 8765`, `--images-root <thư mục Stage 2>` |
| `fetch` | Lấy `plates.json` hoặc ảnh | `--what meta\|images`, `--from drive\|local`, `--source`, `--dest`, `--shared-with-me`, `--fallback-local` |
| `merge` | Gộp hai người, kiểm tra, xuất dataset | `--stage2-root`, `--force` |
| `report` | Ghi `unsure_report` | `--user A` |
| `suggest` | Gợi ý biển bị detector sót bằng `models/suggest_plate/best.pt` (ghi `suggestions.json`); cũng có nút ở tab Dữ liệu | `--work <video>`, `--user A\|B`, `--weights`, `--limit`, `--conf`, `--eval` |
| `filter [đường dẫn...]` | Bỏ box nhỏ hơn ngưỡng khỏi `dataset_<user>/`; ghi sang `dataset_<user>_filtered/` cạnh bản gốc (hoặc `--out <thư mục>` để chép vào `<thư mục>/<video>/dataset_<user>/`), không sửa bản gốc. Không có đường dẫn thì quét mọi thư mục trong `output/`. Frame hết box bị bỏ (trừ khi `--keep-empty`) | `--min-width`, `--min-height`, `--min-area` (pixel ảnh gốc), `--min-conf` (0-1); cần ít nhất một, `--out`, `--keep-empty`, `--dry-run` |

Chọn mẫu ngẫu nhiên, **không dựa vào quality**. Train/val/test chia theo video (băm tên video) để không rò rỉ. `--blind-dir` là tập không thiên lệch, lấy đều theo thời gian từ `<camera>/*.jpg`, gán không có box nháp.

## 8. Giả định và hạn chế

- **Camera** suy ra từ tiền tố tên video (`17h30_4_9_22_...` thành `17h30`), xem `CAMERA_FROM_NAME` trong `build.py`. Sửa nếu camera nằm chỗ khác; việc này ảnh hưởng chia việc và chia tầng.
- **Loại xe và track:** công cụ đọc `vehicles[].class_name` và `track_id` từ `plates.json`; track của biển lấy qua `vehicle_index`.
- **Gợi ý biển bị sót:** lệnh `suggest` chạy model YOLO một lớp (`models/suggest_plate/best.pt`) trên toàn frame, không phụ thuộc xe, confidence thấp, cắt frame thành ô chồng nhau (`--tile`, mặc định 640 px) để biển nhỏ không bị co, rồi ghi `suggestions.json` (`{sample_id: [[x1,y1,x2,y2], ...]}`) vào thư mục kết quả của video. Chỉ giữ box chưa trùng (IoU < `--iou`) box detector hoặc box bạn đã vẽ. Giao diện đọc lại file khi nó đổi nên không cần mở lại phiên: ở panel bên phải có danh sách G1, G2... với Nhận/Bỏ từng cái, Nhận hết (`L`), Nhận/Bỏ mọi frame cùng vị trí; hoặc chọn gợi ý nét đứt rồi bấm `A`/`Y`. Cần cài `ultralytics`. Chọn `--conf` bằng `--eval` (chấm theo các biển bạn đã tự thêm, không ghi file). Ví dụ: `data/suggest_model/venv/bin/python scripts/review.py suggest --work src/lpr/review/output/<video> --user B --limit 60 --eval` (dùng python của venv có `ultralytics`, không dùng conda: torch và opencv xung đột libomp gây segfault) (không truyền `--weights` thì dùng `models/suggest_plate/best.pt`).
- **Các ngưỡng** (tỷ lệ cạnh, kích thước tối thiểu, xe tối thiểu để cảnh báo...) là giá trị tạm trong `scoring.py` và `schema.py`, chốt lại sau pilot 50 frame.
- **Chưa làm:** tính độ nét/độ sáng, nhất quán theo track, gom frame gần trùng, lệnh đồng bộ lên `dataset_verified/` trên Drive (hiện chép tay), tự chia train/val/test cho dataset.
- **Chưa kiểm chứng với Drive thật:** luồng rclone đã thử với `rclone` giả và thư mục local; cần thử với tài khoản Google thật.
- Ảnh `_blind/` (tập không thiên lệch) phải đặt tay, không lấy từ Stage 2.

## 9. Xử lý lỗi thường gặp

| Triệu chứng | Cách xử lý |
|---|---|
| Lệnh không chạy | Chạy từ thư mục gốc repo: `python scripts/review.py ...` |
| `No module named cv2` | `pip install opencv-python` |
| Ảnh không hiện / lỗi 500 | Kiểm tra `--images-root` và cấu trúc thư mục giống `needed.txt`; xem tab Dữ liệu |
| `manifest/assignments/detections ... không khớp nhau` | Dựng lại bằng `build` rồi `assign` vào thư mục `--work` mới |
| `Đã có server cho người duyệt A` | Mở địa chỉ báo trong thông báo, hoặc `kill <PID>` rồi chạy lại |
| Cổng 8765 bận | Server tự thử cổng kế tiếp; dùng địa chỉ in ra |
| `merge` báo `unsure_left` | Xử lý hết ở tab Unsure rồi chạy lại |
| `merge` báo `source_modified` | `plates.json` gốc đã đổi hoặc `--stage2-root` sai |
| Các tab duyệt bị khóa, ghi "Chưa nạp thư mục" | Chưa chọn thư mục dữ liệu: vào tab Dữ liệu, bấm Chọn thư mục… rồi Nạp thư mục này |
| Nạp thư mục báo "Không thấy video hợp lệ" hoặc "chưa có ảnh nào trong frames/" | Thư mục cần có `plates.json` kèm `done.json`, và ảnh trong `frames/` (cùng cấp). Chọn thư mục video, signature hoặc gốc Stage 2 |
| Tab Dữ liệu báo chưa cài rclone | Làm bước 1 trong hướng dẫn rclone, hoặc dùng nguồn Thư mục local |
| `directory not found` khi lấy từ Drive | Sai đường dẫn hoặc thiếu cờ chia sẻ: dò từng cấp bằng `rclone lsd` |
| Hết hạn đăng nhập Drive | `rclone config reconnect gdrive:` |

## 10. Cấu trúc mã nguồn

```text
scripts/review.py        điểm vào (không cần cài package)
src/lpr/review/
├── __main__.py          giao diện dòng lệnh
├── build.py             chọn mẫu, manifest, phân công
├── session.py           trạng thái phiên duyệt (gộp manifest, phát hiện, quyết định)
├── store.py             lưu quyết định, hoàn tác, nhật ký sự kiện
├── scoring.py           điểm đáng nghi và cờ tự động
├── server.py            HTTP server cục bộ và API
├── export.py            xuất dataset YOLO
├── boxfilter.py         lọc box nhỏ hơn ngưỡng khỏi dataset đã xuất (lệnh filter và tab Lọc box)
├── fetch.py             lấy dữ liệu từ Drive (rclone) hoặc thư mục local
├── merge.py             gộp hai người, kiểm tra, thống kê
├── report.py            báo cáo unsure theo ngày
├── settings.py          cấu hình duyệt nhanh của từng người (đọc, ghi, kiểm tra giá trị)
├── dedupe.py            gom frame gần trùng (theo track, pHash hoặc lấy mẫu) và tìm ảnh trùng hoàn toàn
├── still.py             gom biển đứng yên (cùng vị trí trên nhiều frame gần nhau)
├── fpgroup.py           gom biển giả cùng vị trí (cả video), loại một lần cho cả nhóm
├── refine.py            gợi ý box biển sát hơn bằng OpenCV
├── lock.py              khóa chống chạy hai server cùng người duyệt
├── pick.py              mở hộp thoại chọn thư mục của hệ điều hành
├── workspace.py         nạp một thư mục dữ liệu: lấy các frame đang có ảnh, tạo thư mục kết quả
├── schema.py            hằng số, ID, tiện ích CSV
├── demo.py              dữ liệu giả để thử
├── static/index.html    giao diện web
└── output/              kết quả duyệt (nằm trong .gitignore)
```

## 11. Cấu hình duyệt nhanh

Tab **Cấu hình** gom các tùy chọn giúp giảm số frame phải xem và thời gian vẽ lại box. Cấu hình lưu theo người duyệt ở `src/lpr/review/output/settings_<user>.json` và áp cho mọi thư mục dữ liệu (riêng lựa chọn ảnh trùng hoàn toàn lưu theo từng thư mục dữ liệu). Các mục: gom frame gần trùng, ảnh trùng hoàn toàn, gom biển đứng yên, gom biển giả cùng vị trí, vẽ lại box, bỏ box nhỏ/confidence thấp (xem [mục 12.5](#125-tiêu-chí-mặc-định-trong-tab-cấu-hình)). Bấm **Lưu cấu hình** để áp dụng; **Khôi phục mặc định** đặt lại giá trị ban đầu (chưa lưu cho đến khi bấm Lưu). Không tùy chọn nào xóa hay sửa dữ liệu gốc.

### Gom frame gần trùng

Frame liền nhau trong video thường gần giống nhau, nên duyệt hết là lặp việc. Khi bật, chỉ một phần frame vào hàng đợi; frame còn lại bị **ẩn** (không xóa).

| Chế độ | Cách gom | Khi nào dùng |
|---|---|---|
| **Tắt** (mặc định) | Không gom | Muốn duyệt mọi frame |
| **Theo biển/track** (khuyên dùng) | Chọn ít frame nhất sao cho mỗi biển (track) có đủ frame đại diện đủ rõ (phủ tập hợp tham lam). Biển được chấm theo bề rộng × conf; đại diện phải đạt ít nhất `Độ rõ tối thiểu` % so với frame rõ nhất của biển đó | Video đông xe; không bỏ sót xe mới vì mọi track đều được phủ |
| **Theo ảnh (pHash)** | Ẩn frame có mã băm ảnh (dHash 256 bit) gần giống frame vừa giữ, ngưỡng khác biệt tính bằng bit | Camera tĩnh, ít xe. Có thể ẩn nhầm frame chỉ khác ở một xe nhỏ mới vào cảnh. Lần đầu tính hash, sau đó lưu cache `phash_cache.json` trong thư mục kết quả |
| **Lấy mẫu 1 trong N** | Giữ 1 frame rồi bỏ các frame kế cho đến khi cách đủ N chỉ số | Cách nhanh, không dựa vào nội dung |

Tham số của chế độ theo track: **số frame đại diện mỗi biển** (mặc định 1; một biển ở đây là một xe, tức một `track_id`, và 1 nghĩa là biển đó chỉ còn xuất hiện ở đúng một frame trong hàng đợi; đặt 2 thì giữ hai frame cách nhau ít nhất `cách nhau tối thiểu`), **cách nhau tối thiểu** giữa hai đại diện của cùng một biển (mặc định 10 chỉ số frame), **độ rõ tối thiểu** (mặc định 50%; thấp thì ẩn được nhiều hơn nhưng đại diện có thể mờ hơn). Frame không có biển nào gắn track được lấy mẫu theo khoảng cách tối thiểu.

Quy tắc:
- Chỉ gom **trong cùng một video** và chỉ với **frame chính**; frame hiệu chuẩn và không thiên lệch luôn hiện, để hai người gán giống nhau.
- Frame bạn **đã chấm** (bất kỳ biển, xe hay frame nào) luôn hiện lại dù cấu hình đang ẩn nó.
- Frame ẩn không vào hàng đợi tab Frame, lưới crop, thanh tiến độ, tab Dataset và lần xuất dataset. Số frame ẩn hiện ở thanh trên (**Ẩn N frame trùng**) và tab Dataset.
- Video còn frame ẩn **không được đề nghị xóa ảnh gốc** (chưa verify hết, tránh mất ảnh nếu sau này tắt gom).
- Nút **Xem trước kết quả** cho biết giữ/ẩn bao nhiêu frame và theo từng video, **chưa áp dụng** cho đến khi bấm Lưu. Cần đã nạp thư mục dữ liệu.
- Tắt chế độ (về **Tắt**) rồi Lưu để thấy lại mọi frame.

Ví dụ trên video thử (236 frame, camera đông xe): chế độ track với đại diện mỗi biển 1 và độ rõ 50% giữ 134 frame, ẩn 102 (43%). Số cụ thể thay đổi theo video và cần xem lại ở pilot.

### Ảnh trùng hoàn toàn

Khi nạp thư mục (nút **Nạp**, **Tải về và nạp**, hoặc khi mở lại một bộ đã nạp), tool so nội dung file ảnh (SHA-1) trong toàn bộ thư mục. Nếu có frame giống hệt nhau, hộp thoại hỏi **Bỏ ảnh trùng** (chỉ giữ một frame mỗi nhóm, frame sớm nhất) hay **Giữ hết**; **Để sau** thì lần mở kế tiếp sẽ hỏi lại. Lựa chọn lưu theo từng thư mục dữ liệu (`workspace.json`, giữ nguyên khi nạp lại) và đổi được ở tab **Cấu hình → Ảnh trùng hoàn toàn**, có hiệu lực ngay. Frame bị bỏ được ẩn như ở mục trên (không xóa, đã chấm thì hiện lại, không tính vào hàng đợi và dataset). Chỉ xét frame chính. Hash được cache trong `exact_cache.json` của thư mục kết quả. Gom ảnh trùng chạy **trước** gom theo cấu hình, để frame đại diện không bị ẩn cùng nhóm trùng.

### Gom biển đứng yên

Khi xe dừng (đèn đỏ, đỗ xe), cùng một biển nằm ở cùng chỗ trên nhiều frame gần nhau; duyệt từng frame là lặp việc. Khi bật **Gom biển đứng yên** (mặc định tắt), các biển như vậy thành một nhóm:

- **Điều kiện cùng nhóm:** cùng video; IoU với biển neo (biển sớm nhất của nhóm) đạt ngưỡng (mặc định 85%); trong cửa sổ `window` chỉ số frame (mặc định 30) tính từ frame neo; ngoại hình crop giống biển neo (tương quan ảnh xám 32×16, mặc định 90%); nếu cả hai biển đều có `track_id` thì phải bằng nhau; hai biển cùng một frame không bao giờ chung nhóm.
- **Biển dẫn đầu** là biển rõ nhất nhóm (rộng × conf). Lưới crop chỉ hiện biển dẫn đầu; biển theo sau chưa duyệt bị ẩn khỏi lưới và khỏi thanh tiến độ (thanh trên ghi **Gom N biển đứng yên**).
- **Lan truyền quyết định:** khi biển dẫn đầu được chốt `Y`, `N` hoặc `E` (mơ hồ), các biển theo sau còn chưa duyệt nhận cùng trạng thái, ghi `same_pos:<id biển dẫn đầu>` ở cột `reason` của `review_<user>.csv`. Nếu biển dẫn đầu được **vẽ lại**, biển theo sau dùng luôn box mới (box gốc ghi ở `note`). `F` và `U` **không** lan sang (tránh nhân đôi việc ở hàng đợi vẽ lại); biển theo sau vẫn ẩn cho đến khi biển dẫn đầu chốt xong. Cả lan truyền là một bước hoàn tác: `Z` trả lại cả nhóm.
- Biển theo sau đã có quyết định riêng thì không bị ghi đè. Bật gom sau khi đã chấm, hoặc nạp lại, thì tool tự đưa quyết định của biển dẫn đầu đã chốt xuống các biển theo sau.
- Cân nhắc rủi ro: biển theo sau nhận quyết định mà bạn không nhìn từng cái. Giữ ngưỡng IoU và độ giống cao (hoặc tăng) nếu cảnh đông xe. **Xem trước kết quả** cho biết bao nhiêu biển sẽ theo sau (tính cả cấu hình gom frame đang chọn nhưng chưa lưu, vì biển trong frame đã ẩn không cần gom).
- Ở tab Frame biển theo sau vẫn hiện trong danh sách (trạng thái chưa duyệt cho tới khi nhận quyết định); có thể tự chốt riêng một biển theo sau bất cứ lúc nào.

Trên video thử (2451 biển), với cấu hình mặc định khoảng 27% số biển (672) là biển theo sau của 445 biển dẫn đầu; đối chiếu bằng mắt 24 cặp ngẫu nhiên đều là cùng một biển. Con số cụ thể phụ thuộc video và cần xem lại ở pilot.

### Gom biển giả cùng vị trí

Chữ trên xe, biển hiệu hay logo bị detector bắt nhầm thường lặp lại ở đúng một chỗ qua nhiều frame của cùng video. Khi bật **Gom biển giả cùng vị trí** (mặc định tắt), các biển có confidence ≤ `max_conf`% (mặc định 50), cùng vị trí (IoU ≥ 85%) và giống nhau về ngoại hình (≥ 95%) thành một nhóm; không giới hạn cửa sổ frame. Biển dẫn đầu là biển rộng × conf lớn nhất; lưới crop chỉ hiện biển này kèm nhãn **×N**.

- **Chỉ `N` lan.** Bấm `N` cho biển dẫn đầu thì các biển theo sau còn chưa duyệt cũng thành `N`, ghi `fp_pos:<id biển dẫn đầu>` ở cột `reason`; `Z` hoàn tác cả nhóm. Bấm `Y`, `F` hay `U` thì biển theo sau quay lại lưới để duyệt riêng (biển thật nằm yên là việc của "Gom biển đứng yên").
- Biển đã là biển theo sau của "Gom biển đứng yên" không vào nhóm này; biển đã chấm riêng không bị ghi đè.
- **Rủi ro:** trên video thử, khoảng 95% biển theo sau của biển dẫn đầu bị loại cũng là biển giả (mẫu nhỏ, 20 đến 40 cặp), chưa đạt 98%. Sau khi duyệt xong, lọc `fp_pos` trong `review_<user>.csv` và xem lại 5 đến 10% mẫu để đo tỷ lệ loại nhầm.

### Vẽ lại box nhanh hơn

Phần lớn biển `F` chỉ lệch vài pixel, nên hộp thoại vẽ lại (`D`) mở sẵn **box có sẵn để chỉnh** thay vì bắt vẽ từ đầu.

| Tùy chọn | Mặc định | Tác dụng |
|---|---|---|
| Chỉnh box cũ bằng cạnh/góc và phím mũi tên | Bật | Box hiện 8 tay nắm. Kéo cạnh/góc để đổi cỡ, kéo trong box để dời, kéo ngoài box để vẽ mới. Mũi tên dời box, `Shift`+mũi tên đổi cỡ (đổi đều hai phía), `Alt` dùng bước lớn. Tắt thì chỉ vẽ mới từ đầu như trước |
| Gợi ý box bằng OpenCV | Bật | Tìm hình chữ nhật sáng/tối rõ nhất quanh box cũ, hiện nét cyan và dùng làm điểm bắt đầu. `S` dùng gợi ý, `O` về box cũ |
| Tự sang biển Cần sửa kế tiếp | Bật | Lưu xong tự mở biển `F` kế tiếp. `Tab` bỏ qua (biển vẫn là `F`), `Shift+Tab` quay lại, ảnh biển kế được nạp trước |
| Bước dời mũi tên / bước lớn | 1 px / 5 px | Tính theo pixel ảnh gốc |

**Bỏ biển khỏi hàng đợi mà không vẽ:** nút **N Loại biển** (phím `N`) đánh biển là `N` (không phải biển hoặc không sửa được), nút **Y Giữ box cũ** (phím `Y`) đánh `Y` và giữ nguyên box vì box thực ra đã đúng; cả hai đều bỏ biển khỏi hàng đợi và sang biển kế. `Z` hoàn tác từng bước.

Nút **✎ Vẽ lại N biển F** ở thanh trên mở thẳng cả hàng đợi `F` (mọi frame), không cần mở từng crop. Bấm `D` ở một biển `F` (khi bật "Tự sang biển kế") cũng chạy tiếp hàng đợi từ biển đó.

**Về box gợi ý:** đây là heuristic (ngưỡng Otsu và Canny trong vùng quanh box, chỉ nhận ứng viên có diện tích 0,6 đến 1,4 lần box cũ). Thử trên 389 biển của video mẫu, mỗi box bị làm lệch ngẫu nhiên khoảng 15 đến 20%: tìm được gợi ý cho khoảng một nửa số biển; trong số đó IoU trung bình với box gốc của detector tăng từ 0,73 lên 0,82 (140 tốt hơn, 31 xấu hơn). Đây chỉ là proxy vì box gốc là kết quả detector, không phải nhãn người; **luôn nhìn lại trước khi lưu**. Không có gợi ý thì hộp thoại bắt đầu từ box cũ.

## 12. Lọc box nhỏ (tab Lọc box)

Dùng khi cần bỏ các box quá nhỏ (biển ở xa, khó đọc) hoặc có confidence thấp khỏi dataset đã verify trước khi train. Tab **Lọc box** nạp lại dataset đã xuất, cho xem từng frame với box sẽ bị bỏ, rồi **sao chép** kết quả sang một thư mục mới, sẵn sàng để train YOLO. Box hiển thị trên trang được đọc từ các file nhãn YOLO trong `labels/` của dataset (không lấy từ `review_*.csv`). Dataset gốc không bao giờ bị sửa (Lưu &amp; kiểm tra xuất lại `dataset_<user>/` từ quyết định duyệt, nên lọc tại chỗ sẽ bị ghi đè). Tab chạy độc lập với phiên duyệt: không cần nạp thư mục dữ liệu trước.

### 12.1 Đưa dataset vào

Thêm bộ dữ liệu cần xử lý vào đường dẫn `src/lpr/review/output/` trong repo, theo cấu trúc:

```text
output/
└── <tên video>/              thư mục gốc đặt đúng tên video, vd 12h25_9_9_22_5404a2d45a
    └── dataset_<user>/       vd dataset_B (hoặc tên bất kỳ)
        ├── images/           ảnh .jpg/.png
        └── labels/           nhãn YOLO .txt cùng tên ảnh, mỗi dòng: 0 cx cy w h (chuẩn hóa 0 đến 1)
```

- Dataset do tool xuất (nút **Lưu & kiểm tra**) đã nằm sẵn đúng chỗ.
- Dataset nhận từ người khác hoặc từ Drive: chép cả thư mục video vào `output/`. Tên thư mục video cũng là tên dùng khi sao chép sang thư mục đích.
- Tool tìm mọi thư mục có cả `images/` và `labels/`, sâu tối đa 3 cấp dưới `output/` (kể cả bản `_filtered`). Thư mục ở nơi khác thì chép hoặc tạo symlink vào `output/`.
- `manifest.csv` cạnh `dataset_<user>/` giúp lấy kích thước ảnh nhanh; không có thì tool đọc từ ảnh (chậm hơn). `dataset_index.csv` không bắt buộc.
- Sau khi chép vào, bấm **Làm mới danh sách**.

### 12.2 Cách làm

1. Mở tab **Lọc box**, chọn dataset trong danh sách (mỗi mục kèm số file nhãn).
2. Đặt ngưỡng, đơn vị là pixel của **ảnh gốc**: **rộng tối thiểu**, **cao tối thiểu**, **diện tích tối thiểu** (px²), **confidence tối thiểu** (%). Confidence lấy từ `detections.json` của detector Stage 2 nằm cạnh `dataset_<user>/` (cùng thư mục video): mỗi box trong `labels/` được ghép với box detector có IoU cao nhất (từ 0,3; box đã vẽ lại vẫn khớp được). Box không khớp (vẽ tay, hoặc không có `detections.json`) có confidence "?" và **luôn được giữ** khi lọc theo confidence. Box phải đạt mọi ngưỡng đã đặt mới được giữ; ngưỡng bằng 0 là không dùng. Hai biểu đồ cột cho thấy phân bố chiều rộng và confidence của box để chọn ngưỡng (cột đỏ là nhóm nằm hoàn toàn dưới ngưỡng). Tham khảo: `PLATE_MIN_WIDTH` = 12 px, `PLATE_REQUIRED_WIDTH` = 20 px ([`schema.py`](schema.py)).
3. Xem lại có hai chế độ (nút **Lưới** / **Xem to từng frame**). **Lưới** hiện nhiều frame cùng lúc; **Xem to từng frame** hiện một frame cỡ lớn như tab Frame, kèm danh sách box bên phải (kích thước, confidence, giữ/bỏ và lý do), mỗi box trên ảnh có số thứ tự trùng với dòng `#n` trong danh sách (rê chuột vào một dòng hoặc một box để làm nổi bật cả hai, viền vàng), chuyển frame bằng nút hoặc phím `←` `→`, `Esc` về lưới; bấm "xem to" ở một ô lưới để mở đúng frame đó. Mặc định chỉ hiện frame có box dưới ngưỡng (đổi sang **mọi frame** ở ô Hiện). Khung **đỏ** sẽ bị bỏ, khung **xanh** được giữ; rê chuột vào khung để xem kích thước. Dòng tóm tắt cho biết số frame, số box, số box dưới ngưỡng và số box chọn thủ công.
4. Muốn khác ngưỡng ở một box cụ thể thì **bấm vào khung** để đổi giữ/bỏ (nét đứt = chọn thủ công, thắng ngưỡng; bấm lại để trả về theo ngưỡng). Chọn thủ công mất khi đổi dataset hoặc bấm **Nạp lại từ đĩa**.
5. Ở thẻ **Lưu dataset để train YOLO**: bấm **Chọn thư mục…** (hoặc gõ đường dẫn) chọn thư mục đích, rồi **Lưu dataset để train YOLO**. Xong có popup báo vị trí lưu mới, đường dẫn `data.yaml` và lệnh train mẫu (mỗi dòng có nút Sao chép).

### 12.3 Kết quả

Ảnh được **sao chép thật** (không hardlink) kèm nhãn đã lọc vào `<thư mục đích>/<video>/dataset_<user>/` với `images/`, `labels/`, `data.yaml`, `dataset_index.csv` (cột `n_boxes` đã cập nhật), chia theo video giống thư mục kết quả của verify. Ngoài ra tool ghi `<thư mục đích>/data.yaml` liệt kê `images/` của mọi dataset có trong thư mục đích (kể cả các lần lưu trước), nên train một lần bằng `yolo detect train data=<thư mục đích>/data.yaml model=<weights>`. `val` đang trùng `train` để YOLO chạy được; thay bằng tập val thật khi đã chia.

- **Frame hết box** sau khi lọc bị bỏ khỏi dataset mới. Tick **Giữ frame hết box** nếu muốn giữ với file nhãn rỗng (YOLO coi là ảnh nền; không nên nếu biển vẫn còn trong ảnh).
- **Áp ngưỡng cho tất cả dataset** chép mọi dataset trong `output/` một lần (hỏi xác nhận; bỏ qua chọn thủ công).
- Thư mục đích trùng thư mục nguồn (kể cả chọn chính `output/`) bị từ chối. Nếu thư mục đích đã có cùng đường dẫn `<video>/dataset_<user>/` thì `images/` và `labels/` ở đó bị thay bằng kết quả mới, nên hãy chọn thư mục đích trống hoặc riêng.
- Dòng kết quả cho biết số dataset đã chép, box và frame trước/sau.

### 12.4 Dòng lệnh

```bash
python scripts/review.py filter --min-width 30 --dry-run                 # xem trước trên mọi dataset trong output/
python scripts/review.py filter --min-width 30 --out /đường/dẫn/mới      # chép sang thư mục đích, chia theo video
python scripts/review.py filter <dataset_dir> --min-width 30 --min-conf 0.5 --keep-empty
```

Không có `--out` thì kết quả ghi vào `dataset_<user>_filtered/` cạnh bản gốc.

### 12.5 Tiêu chí mặc định trong tab Cấu hình

Mục **5. Bỏ box nhỏ hoặc confidence thấp khi lọc dataset** của tab **Cấu hình** lưu tiêu chí mặc định theo từng người (`output/settings_<user>.json`, khóa `boxfilter`): rộng, cao, diện tích tối thiểu (pixel ảnh gốc), confidence tối thiểu (%), và có giữ frame hết box hay không. Giá trị 0 là không dùng tiêu chí đó; mặc định rộng tối thiểu 20 px (mức `PLATE_REQUIRED_WIDTH`).

Tùy chọn **Tự loại biển dưới ngưỡng khi nạp dữ liệu** (khóa `boxfilter.auto`, mặc định tắt) áp cùng các ngưỡng này lên hàng đợi duyệt: khi mở bộ dữ liệu và mỗi lần Lưu cấu hình, biển chưa duyệt có box của detector nhỏ hơn ngưỡng (hoặc confidence thấp hơn ngưỡng) được ghi là Loại (N) với lý do `small:size|conf|size+conf` nên biến mất khỏi lưới và không tính vào tiến độ. Cũng áp lên biển **đã duyệt** (Y/F/U/E): quyết định cũ được ghi nhớ trong lý do (`small:size|was:keep`) nên không mất. Mỗi lần Lưu cấu hình, ngưỡng mới được áp lại cho mọi biển: nới ngưỡng hoặc tắt tùy chọn thì biển nay đạt ngưỡng lấy lại đúng quyết định cũ (hoặc chưa duyệt). Không đụng frame đang ẩn, frame không thiên lệch và box vẽ tay. Bấm Y/N/F/U trên biển tự loại thì quyết định của bạn thay lý do tự loại và không bị áp lại nữa.

- Tab **Lọc box** lấy các giá trị này làm ngưỡng ban đầu khi mở lần đầu mỗi phiên. Ở tab Lọc box, nút **Lưu ngưỡng vào Cấu hình** ghi ngược các ngưỡng đang đặt về đây.
- **Xem trước trên dataset của tôi** (không ghi gì) cho biết số box và frame còn lại nếu áp tiêu chí lên mọi dataset `dataset_<user>/` bạn đã xuất. **Mở tab Lọc box với các tiêu chí này** chuyển sang tab Lọc box với đúng các ngưỡng đang nhập (kể cả chưa bấm Lưu cấu hình).
- Các tiêu chí này **không** thay đổi `dataset_<user>/` khi Lưu & kiểm tra và không sửa dữ liệu gốc; dataset đã lọc chỉ được ghi khi bạn bấm **Lưu dataset để train YOLO** ở tab Lọc box.

### 12.6 Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| Danh sách trống | Dataset chưa nằm dưới `output/` hoặc thiếu `images/` hoặc `labels/`; kiểm tra rồi bấm Làm mới danh sách |
| "Thư mục đích trùng thư mục nguồn" | Chọn thư mục đích khác `output/` |
| "Cần ít nhất một ngưỡng..." | Đặt ít nhất một ngưỡng (rộng, cao, diện tích hoặc confidence) lớn hơn 0, hoặc đổi tay ít nhất một box (không áp dụng khi tick tất cả dataset) |
| Nạp chậm lần đầu | Dataset không có `manifest.csv` nên tool đọc kích thước từng ảnh; các lần sau dùng bộ nhớ đệm |
| Số liệu cũ sau khi sửa file ngoài tool | Bấm **Nạp lại từ đĩa** |

---

## 13. Dataset YOLO: xem, lấy/bỏ, sửa biển (tab Dataset YOLO)

Tab liệt kê các dataset `output/<video>/dataset_<user>/` đã xuất (mỗi lần **Lưu & kiểm tra** ghi đè bản của video đang mở).

- **Số liệu mỗi dataset:** ảnh (frame), file nhãn (phải bằng số ảnh), box (tổng biển), có `data.yaml` hay chưa. Cảnh báo "ảnh ≠ nhãn" hoặc "thiếu data.yaml" nghĩa là dataset cũ hoặc lỗi: lưu lại.
- **Lấy / bỏ:** ô tick **Lấy** (mặc định không tick: chỉ dataset bạn tick mới được lấy), nút **Lấy tất cả / Bỏ tất cả**. Đầu trang cộng số frame và box *sẽ lấy* / *sẽ bỏ* theo đánh dấu. Đánh dấu không xoá file, lưu ở `output/dataset_marks_<user>.json` (không commit). Khung **Lọc box nhỏ** của tab này, và tùy chọn "áp cho tất cả dataset" của tab Lọc box, chỉ chạy trên dataset đã tick Lấy. Chỉ dataset do chính bạn xuất mới đánh dấu được; dataset nhận từ nơi khác luôn được lấy.
- **Xem frame:** xem từng frame kèm khung box đánh số và danh sách box (kích thước, confidence); phím `←` `→` đổi frame, `Esc` về danh sách. Chỉ xem.
- **Lọc box:** mở dataset ở tab Lọc box ([mục 12](#12-lọc-box-nhỏ-tab-lọc-box)). Ở chế độ xem to có nút **✎ Sửa biển** mở popup sửa box (xoá, vẽ lại, thêm; Enter lưu) ghi thẳng vào labels/ của dataset trong output/, nhãn gốc giữ ở labels_orig/; chỉ bật khi dataset do bạn xuất. Lưu & kiểm tra sau đó sẽ xuất lại và ghi đè chỉnh sửa (trừ frame đã dọn ảnh gốc). Đóng popup thì trang Lọc box tự nạp lại dataset từ đĩa.
- Dataset nằm trong `output/` nên không commit lên git; trước khi train, gom dataset của hai người về một nơi.
