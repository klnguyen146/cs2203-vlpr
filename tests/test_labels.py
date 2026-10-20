from lpr.labels import normalize_label_lines, obb_to_bbox


def test_obb_to_bbox_axis_aligned_square():
    # hình vuông không xoay từ (0.2,0.2) đến (0.6,0.6)
    coords = [0.2, 0.2, 0.6, 0.2, 0.6, 0.6, 0.2, 0.6]
    cx, cy, w, h = obb_to_bbox(coords)
    assert tuple(round(v, 6) for v in (cx, cy, w, h)) == (0.4, 0.4, 0.4, 0.4)


def test_normalize_box_remaps_class_to_zero():
    lines = ["3 0.5 0.5 0.2 0.1"]
    assert normalize_label_lines(lines, "box") == ["0 0.500000 0.500000 0.200000 0.100000"]


def test_normalize_obb_converts_and_remaps():
    lines = ["1 0.2 0.2 0.6 0.2 0.6 0.6 0.2 0.6"]
    assert normalize_label_lines(lines, "obb") == ["0 0.400000 0.400000 0.400000 0.400000"]


def test_normalize_drops_wrong_column_count():
    # dòng box thường (4 số) đưa vào format 'obb' (cần 8 số) -> bỏ
    lines = ["0 0.5 0.5 0.2 0.1"]
    assert normalize_label_lines(lines, "obb") == []


def test_normalize_keeps_multiple_plates_per_image():
    lines = ["0 0.1 0.1 0.1 0.1", "1 0.8 0.8 0.1 0.1"]
    out = normalize_label_lines(lines, "box")
    assert len(out) == 2
    assert all(l.startswith("0 ") for l in out)
