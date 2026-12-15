"""Cấu hình duyệt nhanh của từng người (gom frame trùng, gom biển đứng yên, gom biển giả, ngưỡng bỏ box nhỏ/confidence thấp, vẽ lại box), lưu ở thư mục output dùng chung cho mọi bộ dữ liệu."""
import copy
import json

from .schema import OUTPUT_DIR, write_json

DEDUPE_MODES = ("off", "track", "phash", "gap")

DEFAULTS = {
    "dedupe": {"mode": "off", "per_track": 1, "min_gap": 10, "min_quality": 50, "phash_dist": 10, "gap_n": 5},
    "still": {"on": False, "window": 30, "iou": 85, "sim": 90},
    "fpg": {"on": False, "iou": 85, "sim": 95, "max_conf": 50},
    "boxfilter": {"min_w": 20, "min_h": 0, "min_area": 0, "min_conf": 0, "keep_empty": False, "auto": False},
    "redraw": {"handles": True, "suggest": True, "auto_next": True, "step": 1, "big_step": 5},
    "export": {"explicit_only": False},
}
RANGES = {("dedupe", "per_track"): (1, 10), ("dedupe", "min_gap"): (0, 500), ("dedupe", "min_quality"): (0, 100), ("dedupe", "phash_dist"): (0, 128),
          ("dedupe", "gap_n"): (1, 500), ("still", "window"): (1, 500), ("still", "iou"): (50, 100), ("still", "sim"): (0, 100), ("fpg", "iou"): (50, 100), ("fpg", "sim"): (0, 100), ("fpg", "max_conf"): (1, 100),
          ("boxfilter", "min_w"): (0, 2000), ("boxfilter", "min_h"): (0, 2000), ("boxfilter", "min_area"): (0, 4000000), ("boxfilter", "min_conf"): (0, 100),
          ("redraw", "step"): (1, 20), ("redraw", "big_step"): (2, 100)}


def path(user):
    return OUTPUT_DIR / f"settings_{user}.json"


def clean(raw):
    """Chuẩn hóa cấu hình nhận từ file hoặc giao diện: bỏ khóa lạ, ép kiểu, kẹp giá trị vào khoảng hợp lệ, thiếu thì lấy mặc định."""
    raw = raw if isinstance(raw, dict) else {}
    out = copy.deepcopy(DEFAULTS)
    for sec, vals in out.items():
        src = raw.get(sec) if isinstance(raw.get(sec), dict) else {}
        for k, dv in vals.items():
            if k not in src:
                continue
            v = src[k]
            if k == "mode":
                vals[k] = v if v in DEDUPE_MODES else dv
            elif isinstance(dv, bool):
                vals[k] = bool(v)
            else:
                try:
                    lo, hi = RANGES[(sec, k)]
                    vals[k] = min(hi, max(lo, int(v)))
                except (TypeError, ValueError):
                    vals[k] = dv
    return out


def load(user):
    try:
        return clean(json.loads(path(user).read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return clean({})


def save(user, raw):
    cfg = clean(raw)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_json(path(user), cfg)
    return cfg
