"""Điểm đáng nghi của crop (mục 6 của spec). Chỉ dùng để sắp thứ tự xem, không quyết định đúng sai."""
from .schema import PLATE_MIN_WIDTH, VEHICLE_CLASSES, VEHICLE_MIN_WIDTH, center_in, iou

ASPECT_RANGE = (0.8, 7.0)   # biển 1 dòng ~4.5, 2 dòng ~1.3; chốt lại sau pilot
BIG_VS_VEHICLE = 0.5

# cờ -> trọng số; cờ âm = tín hiệu "nhiều khả năng đúng"
WEIGHTS = {"no_vehicle": 3, "aspect": 2, "tiny": 3, "big_vs_vehicle": 2, "overlap": 3, "multi_vehicle": 2,
           "clipped": 1, "low_conf": 2, "mid_conf": 1, "no_chars": 3, "chars_ok": -3}


def plate_flags(p, plates, vehicles, w, h):
    x1, y1, x2, y2 = p["bbox"]
    bw, bh = x2 - x1, y2 - y1
    flags = []
    veh = [v for v in vehicles if v.get("cls", "car") in VEHICLE_CLASSES]
    owners = [v for v in veh if center_in(p["bbox"], v["bbox"], 0.05)]
    if veh and not owners:
        flags.append("no_vehicle")
    if bw < PLATE_MIN_WIDTH:
        flags.append("tiny")
    if bh > 0 and not ASPECT_RANGE[0] <= bw / bh <= ASPECT_RANGE[1]:
        flags.append("aspect")
    for v in owners[:1]:
        va = (v["bbox"][2] - v["bbox"][0]) * (v["bbox"][3] - v["bbox"][1])
        if va > 0 and bw * bh / va > BIG_VS_VEHICLE:
            flags.append("big_vs_vehicle")
    hit = 0
    for v in veh:
        ix = max(0, min(x2, v["bbox"][2]) - max(x1, v["bbox"][0]))
        iy = max(0, min(y2, v["bbox"][3]) - max(y1, v["bbox"][1]))
        hit += bw * bh > 0 and ix * iy / (bw * bh) > 0.3
    if hit >= 2:
        flags.append("multi_vehicle")
    if any(q is not p and iou(p["bbox"], q["bbox"]) > 0.5 for q in plates):
        flags.append("overlap")
    if x1 <= 1 or y1 <= 1 or x2 >= w - 1 or y2 >= h - 1:
        flags.append("clipped")
    conf = p.get("conf")
    if conf is not None:
        if conf < 0.3:
            flags.append("low_conf")
        elif conf < 0.5:
            flags.append("mid_conf")
    n = p.get("n_chars")
    if n is not None:
        if n == 0:
            flags.append("no_chars")
        elif n >= 7:
            flags.append("chars_ok")
    return sum(WEIGHTS[f] for f in flags), flags


def uncovered_vehicles(vehicles, active_plate_boxes):
    """Chỉ số các xe đủ lớn chưa có box biển nào nằm trong vùng xe."""
    out = []
    for i, v in enumerate(vehicles):
        if v.get("cls", "car") not in VEHICLE_CLASSES or v["bbox"][2] - v["bbox"][0] < VEHICLE_MIN_WIDTH:
            continue
        if not any(center_in(b, v["bbox"], 0.05) for b in active_plate_boxes):
            out.append(i)
    return out
