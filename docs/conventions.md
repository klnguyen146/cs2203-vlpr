# Conventions

## Git

- `main` luôn chạy được. **Không push thẳng vào `main`, luôn qua Pull Request** (branch protection đã bật: require PR before merging).
- Branch: `feat/<việc>` cho feature, `exp/<mã>` cho experiment (ví dụ `feat/dedup`, `exp/P2-yolo26s`).
- Mở PR xong, người còn lại review rồi mới merge (đây cũng là bước code review).
- Không commit các file do AI/agent sinh ra khi làm việc local (`.claude/`, `CLAUDE.md`, `.cursor/`...) — đã thêm vào `.gitignore`, chỉ giữ trên máy mỗi người.

### Commit Message — Conventional Commits

Format: `type(scope): message`, viết thường, imperative mood ("add", không phải "added"), không chấm cuối câu, dưới ~72 ký tự cho dòng đầu.

| Type | Dùng cho |
|---|---|
| `feat` | thêm feature, thêm script |
| `fix` | sửa bug |
| `data` | thay đổi cách xử lý/chuẩn bị dataset |
| `exp` | kết quả một experiment, ví dụ `exp(plate): yolo26s 640, mAP50-95=0.xx` |
| `docs` | documentation, README, paper |
| `test` | thêm/sửa test |
| `chore` | việc lặt vặt (cập nhật `requirements.txt`...) |
| `refactor` | đổi code structure, không đổi behavior |

`scope` là phần code bị ảnh hưởng, ví dụ `feat(pipeline): add warmup param`. Không thêm attribution của AI/agent vào commit message hay PR description.

## Code Conventions

- Ảnh luôn đọc bằng OpenCV (BGR).
- Padding khi crop biển lúc inference là 8% (`PAD` trong `src/lpr/config.py`), lúc crop để train Stage 2 là random 3–12%.
- Character classlist ở `configs/classes_char.txt`, chỉ một nguồn — chốt trước khi labeling, không đổi giữa chừng.
- Mọi path và threshold nằm trong `src/lpr/config.py`.
- Chuỗi biển được normalize bằng `lpr.eval_utils.norm` (`re.sub(r'[^0-9A-Z]', '', s.upper())`).
- Mọi character reader dùng chung interface `read(crop_bgr) -> (text, confidence)` (`src/lpr/readers.py`), để pipeline đổi approach mà không phải sửa code.
- **Dùng validation set khi so sánh nhiều config/experiment; test set chỉ chạy đúng một lần cho bản được chọn cuối cùng** (tránh data leakage qua test set).
- Comment ngắn gọn nhưng dễ hiểu: chỉ viết khi có lý do không hiển nhiên (ngưỡng/hệ số chọn tuỳ ý, workaround, bẫy dễ nhầm...), không diễn giải lại code đã rõ qua tên biến/hàm; tối đa 1-2 dòng.

## Data & Privacy

- Dataset và weights không đưa lên GitHub (repo private), để trên Google Drive (`MyDrive/lpr/`).
- Trước khi dùng Roboflow để labeling: kiểm tra terms của free tier — có thể yêu cầu dataset công khai, mâu thuẫn với việc giữ ảnh biển số private. Nếu vậy, dùng CVAT hoặc Label Studio chạy local.

## Setup (chạy một lần sau khi clone)

Dùng [uv](https://docs.astral.sh/uv/) để tạo venv — nếu máy không có `uv`, cài theo hướng dẫn ở link trên (cần vì Python trên Windows qua Microsoft Store/launcher thường không cho `pip install` trực tiếp — externally-managed-environment).

```bash
uv venv .venv
source .venv/bin/activate   # hoặc .venv\Scripts\activate trên Windows (PowerShell)
uv pip install -r requirements.txt
nbstripout --install        # tự xoá output notebook trước mỗi commit
```

(chưa có thư mục `tests/` — thêm `pytest tests/ -q` vào bước setup khi có unit test đầu tiên)

`.github/pull_request_template.md` — checklist khi mở PR.
