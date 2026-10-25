import glob
import os
import random

import cv2
import matplotlib.pyplot as plt


def show_samples(img_dir, n=12):
    """Vẽ khung nhãn YOLO lên n ảnh ngẫu nhiên trong img_dir, để kiểm tra nhãn bằng mắt."""
    all_files = glob.glob(f"{img_dir}/*")
    files = random.sample(all_files, min(n, len(all_files)))
    _, axs = plt.subplots(3, 4, figsize=(16, 9))
    for ax in axs.ravel():
        ax.axis("off")
    for ax, f in zip(axs.ravel(), files):
        img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        lbl = f.replace("images", "labels").rsplit(".", 1)[0] + ".txt"
        if os.path.exists(lbl):
            for line in open(lbl):
                p = line.split()
                if len(p) < 5:
                    continue
                _, cx, cy, bw, bh = map(float, p[:5])
                x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
                x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
        ax.imshow(img)
    plt.show()
