# CHƯA DÙNG Ở PHASE 1 -- chưa được notebooks/01_phase1_data.ipynb gọi tới, xem lại khi cần gộp bộ này.
"""Chuyển bộ VNLP_detection sang YOLO: bộ này không có file .txt nhãn riêng,
bbox + chuỗi biển số nằm trong tên file (ví dụ 1_1010_1_36A38587_102_344_227_413.jpg).

Theo VNLP_readme: 3 token đầu không liên quan, token kế là chuỗi biển, 4 token
cuối là bbox. README ghi 4 số cuối là "left_top_width_height" nhưng SAI -- đã
kiểm tra thực tế trên nhiều ảnh (kích thước ảnh khác nhau: 640x480 ô tô,
640x352/360 xe máy), cách đó cho toạ độ vượt ngoài ảnh. Cách đúng, verify khớp
100%: 4 số cuối là x1_y1_x2_y2 (toạ độ pixel tuyệt đối, góc trên-trái/dưới-phải).

Chỉ xử lý riêng bộ này (không gộp/dedup chung với phase1_build_pool.py) --
khác hẳn format các bộ khác nên để riêng 1 thư mục trong staging/, dedup chung
để sau. Output nằm cùng staging/ với raw/ của phase1_build_pool.py -- cả hai
đều là hàng chờ, chưa vào pool train cuối cùng (<out>/images, <out>/labels).

Chạy: python scripts/later_vnlp_build_pool.py [--raw-root ...] [--out data/phase1_dataset_raw/staging/VNLP_detection]
"""
import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image

from lpr.config import RAW_PHASE1_DIR

SUBFOLDERS = ("one_row", "two_rows", "two_rows_label_xe_may")


def parse_filename(stem):
    """stem (không đuôi .jpg) -> (plate_text, x1, y1, x2, y2) hoặc None nếu không đúng dạng."""
    parts = stem.split("_")
    if len(parts) < 5:
        return None
    try:
        x1, y1, x2, y2 = (int(v) for v in parts[-4:])
    except ValueError:
        return None
    return parts[-5], x1, y1, x2, y2


def build(raw_root, out_dir):
    images_dir = out_dir / "images"
    labels_dir = out_dir / "labels"
    for d in (images_dir, labels_dir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    plate_rows = []
    for subfolder in SUBFOLDERS:
        src_dir = raw_root / "VNLP_detection" / "detection" / subfolder
        if not src_dir.is_dir():
            print(f"[bỏ qua] không thấy {src_dir}")
            continue
        for img_path in sorted(src_dir.glob("*.jpg")):
            counts["found"] += 1
            parsed = parse_filename(img_path.stem)
            if parsed is None:
                counts["bad_filename"] += 1
                continue
            plate_text, x1, y1, x2, y2 = parsed

            with Image.open(img_path) as im:
                w, h = im.size
            if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                counts["bad_box"] += 1
                continue

            cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            bw, bh = (x2 - x1) / w, (y2 - y1) / h

            stem = f"{subfolder}__{img_path.stem}"
            shutil.copyfile(img_path, images_dir / f"{stem}.jpg")
            (labels_dir / f"{stem}.txt").write_text(
                f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8"
            )
            plate_rows.append((f"{stem}.jpg", plate_text))
            counts["kept"] += 1

    with open(out_dir / "plate_text.csv", "w", newline="", encoding="utf-8") as f:
        # bonus: chuỗi biển đọc từ tên file, dùng được làm ground-truth cho Phase 2
        csv.writer(f).writerows([("image", "plate_text"), *plate_rows])

    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root", default=RAW_PHASE1_DIR)
    ap.add_argument("--out", default="data/phase1_dataset_raw/staging/VNLP_detection")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = repo_root / out_dir

    counts = build(Path(args.raw_root), out_dir)
    print(f"found={counts['found']} kept={counts['kept']} "
          f"bad_filename={counts['bad_filename']} bad_box={counts['bad_box']}")
    print(f"Output: {out_dir / 'images'}, {out_dir / 'labels'}, {out_dir / 'plate_text.csv'}")


if __name__ == "__main__":
    main()
