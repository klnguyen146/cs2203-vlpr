"""ID, hằng số quy tắc và I/O CSV dùng chung cho cả công cụ duyệt và script gộp."""
import csv
import hashlib
import json
import os
from pathlib import Path

OUTPUT_DIR = Path(os.environ.get("LPR_REVIEW_OUTPUT") or Path(__file__).parent / "output")   # đổi được để chạy thử
SUGGEST_WEIGHTS = Path(os.environ.get("LPR_SUGGEST_WEIGHTS") or Path(__file__).resolve().parents[3] / "models" / "suggest_plate" / "best.pt")   # model gợi ý biển bị sót, lệnh suggest dùng mặc định
DEFAULT_WORK = OUTPUT_DIR / "review_work"   # nơi lưu mọi kết quả duyệt (đã nằm trong .gitignore)
RULE_VERSION = "rules_v0"
PLATE_MIN_WIDTH = 12        # khớp PLATE_MIN_WIDTH của v4.2; dưới mức này không gán
PLATE_REQUIRED_WIDTH = 20   # từ mức này bắt buộc có nhãn
VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck"}
VEHICLE_MIN_WIDTH = 60      # xe nhỏ hơn không cảnh báo thiếu biển (giả định, chốt sau pilot)

PLATE_STATUSES = ("keep", "false_positive", "needs_fix", "unsure", "ambiguous")
VEHICLE_REASONS = ("plate_drawn", "no_plate_visible", "plate_too_small", "ambiguous")
FRAME_STATUSES = ("approved", "needs_fix", "rejected")

# plate/vehicle/frame dùng chung một bảng; x1..y2 chỉ có ở box vẽ tay
REVIEW_COLUMNS = ["kind", "id", "sample_id", "status", "reason", "reviewer", "ts", "rule_version",
                  "resolved_from_unsure", "x1", "y1", "x2", "y2", "source", "note"]


def sample_id(video_id, frame_index):
    return f"{video_id}_f{int(frame_index):09d}"


def plate_id(sid, idx):
    return f"{sid}_p{idx:03d}"


def manual_id(sid, n):
    return f"{sid}_m{n:03d}"


def vehicle_id(sid, idx):
    return f"{sid}_v{idx:03d}"


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def center_in(box, outer, margin=0.0):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    mx, my = (outer[2] - outer[0]) * margin, (outer[3] - outer[1]) * margin
    return outer[0] - mx <= cx <= outer[2] + mx and outer[1] - my <= cy <= outer[3] + my


def match_boxes(a, b, thr=0.5):
    """Ghép tham lam theo IoU giảm dần; trả về danh sách IoU của các cặp khớp."""
    pairs = sorted(((iou(x, y), i, j) for i, x in enumerate(a) for j, y in enumerate(b)), reverse=True)
    ui, uj, out = set(), set(), []
    for v, i, j in pairs:
        if v < thr:
            break
        if i not in ui and j not in uj:
            ui.add(i), uj.add(j), out.append(v)
    return out


def read_csv(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, columns):
    """Ghi nguyên tử để thoát đột ngột không làm hỏng file."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
