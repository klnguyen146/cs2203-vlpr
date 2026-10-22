# CHƯA DÙNG Ở PHASE 1 -- thuộc Stage 2, xem lại khi bắt đầu phase đó.
"""Crop biển ra từ ảnh + nhãn Stage 1, padding random + lệch nhẹ vị trí để
model Stage 2 quen với box không hoàn hảo của model Stage 1.

Chia train/val/test theo ảnh gốc (lpr.split.split_groups) trước, rồi mới crop trong từng
tập -- nếu crop xong mới chia thì các bản crop của cùng ảnh gốc có thể rơi
vào cả train lẫn test."""
import glob
import os
import random

import cv2


def _jitter(jitter, size):
    """Lệch ngẫu nhiên trong [-jitter, jitter] * size, dùng cho từng cạnh của box."""
    return random.uniform(-jitter, jitter) * size


def crop_plates(img_dir, lbl_dir, out_dir, pad_range=(0.03, 0.12), jitter=0.03, n_variants=1):
    os.makedirs(out_dir, exist_ok=True)
    for img_path in glob.glob(f"{img_dir}/*"):
        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        name = os.path.basename(img_path).rsplit(".", 1)[0]
        label_path = os.path.join(lbl_dir, f"{name}.txt")
        if not os.path.exists(label_path):
            continue

        for box_idx, line in enumerate(open(label_path)):
            parts = line.split()
            if len(parts) != 5:
                continue
            _, center_x, center_y, width, height = map(float, parts)
            for variant_idx in range(n_variants):
                pad = random.uniform(*pad_range)
                x1 = int((center_x - width / 2 * (1 + 2 * pad) + _jitter(jitter, width)) * w)
                y1 = int((center_y - height / 2 * (1 + 2 * pad) + _jitter(jitter, height)) * h)
                x2 = int((center_x + width / 2 * (1 + 2 * pad) + _jitter(jitter, width)) * w)
                y2 = int((center_y + height / 2 * (1 + 2 * pad) + _jitter(jitter, height)) * h)
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                if x2 - x1 < 20 or y2 - y1 < 10:
                    continue
                cv2.imwrite(f"{out_dir}/{name}_{box_idx}_{variant_idx}.jpg", img[y1:y2, x1:x2])


if __name__ == "__main__":
    for split in ("train", "val", "test"):
        crop_plates(
            f"/content/plate_det/images/{split}",
            f"/content/plate_det/labels/{split}",
            f"/content/char_crops/{split}",
        )
