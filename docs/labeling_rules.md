# Character Labeling Rules (Stage 2, Approach 1)

Hai người thống nhất bằng văn bản, cập nhật khi thử 50 ảnh đầu mà lệch nhiều.

- Mỗi ký tự một bounding box, ôm sát, không chạm ký tự bên cạnh.
- Không label dấu `-` và dấu `.`.
- Bỏ ảnh mờ đến mức người cũng không đọc nổi (ghi lại số lượng đã bỏ).
- Character classlist: xem `configs/classes_char.txt` (một nguồn duy nhất).

## Tooling

Roboflow (kiểm tra điều khoản free tier trước khi upload — có thể yêu cầu dataset công khai, mâu thuẫn với repo private; nếu vậy dùng CVAT hoặc Label Studio chạy local thay thế).

## Quality Check

- [ ] Hai người cùng label thử 50 ảnh, so sánh kết quả.
- [ ] Kiểm tra ngẫu nhiên khoảng 100 ảnh auto-labeled để biết error rate.
- [ ] Test set chỉ gồm ảnh đã kiểm tay.
