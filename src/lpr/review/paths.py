"""Đường dẫn ảnh dùng chung cho Mac và Windows: chuẩn hoá rel_path và tìm thư mục gốc Stage 2 trên máy hiện tại."""
import json
import os
from pathlib import Path


def norm_rel(rel):
    """rel_path dạng posix; manifest dựng trên Windows ghi dấu \\, trên Mac sẽ thành một tên file duy nhất."""
    return str(rel).replace("\\", "/")


def find_images_root(cli_root=None, work=None):
    """Thư mục gốc chứa ảnh Stage 2: --images-root, rồi env LPR_STAGE2_ROOT, rồi `stage2` trong workspace.json nếu tồn tại trên máy này.
    Trả None nếu không có cái nào; đường dẫn tuyệt đối của máy khác (vd C:\\...) bị bỏ qua thay vì dùng nhầm."""
    if cli_root:
        return Path(cli_root)
    env = os.environ.get("LPR_STAGE2_ROOT")
    if env:
        return Path(env)
    ws = Path(work) / "workspace.json" if work else None
    if ws and ws.exists():
        try:
            saved = json.loads(ws.read_text(encoding="utf-8")).get("stage2")
        except (OSError, ValueError):
            saved = None
        if saved and Path(saved).is_dir():
            return Path(saved)
    return None


def image_file(images_root, row):
    """Đường dẫn ảnh của một dòng manifest: images_root / rel_path, nếu không có root thì image_path ghi lúc dựng."""
    return str(Path(images_root) / norm_rel(row["rel_path"])) if images_root else row["image_path"]
