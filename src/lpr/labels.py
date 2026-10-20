"""Chuẩn hoá nhãn YOLO về 1 class (plate=0), dùng chung cho mọi dataset gộp vào
Stage 1 -- bất kể dataset gốc ghi nhãn kiểu box thường hay box xoay (OBB)."""


def obb_to_bbox(coords):
    """coords: 8 số (x1,y1,x2,y2,x3,y3,x4,y4) toạ độ 4 điểm góc, normalize 0-1.
    Trả về (cx, cy, w, h) của bounding box thường ôm quanh 4 điểm đó."""
    xs, ys = coords[0::2], coords[1::2]
    xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
    return (xmin + xmax) / 2, (ymin + ymax) / 2, xmax - xmin, ymax - ymin


def normalize_label_lines(lines, label_format):
    """lines: các dòng thô của 1 file label .txt.
    label_format: 'box' (5 cột: class cx cy w h) hoặc 'obb' (9 cột: class + 4 điểm góc).
    Luôn ép class về 0 -- ở Stage 1 không phân biệt loại biển (BSD/BSV, 1 dòng/2 dòng...),
    chỉ cần vị trí. Một ảnh nhiều dòng = nhiều biển, giữ nguyên tất cả.
    Trả về list dòng đã chuẩn hoá '0 cx cy w h'; dòng sai số cột hoặc không parse được số bị bỏ."""
    out = []
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        try:
            vals = [float(v) for v in parts[1:]]
        except ValueError:
            continue
        if label_format == "obb" and len(vals) == 8:
            cx, cy, w, h = obb_to_bbox(vals)
        elif label_format == "box" and len(vals) == 4:
            cx, cy, w, h = vals
        else:
            continue
        out.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return out
