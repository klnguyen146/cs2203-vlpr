import glob
import os
import random
import textwrap

import cv2
import matplotlib.pyplot as plt
import numpy as np


def show_samples(img_dir, n=12):
    """Vẽ nhãn YOLO (box 5 cột hoặc OBB 9 cột) lên n ảnh ngẫu nhiên trong img_dir, để kiểm tra nhãn bằng mắt."""
    all_files = glob.glob(f"{img_dir}/*")
    files = random.sample(all_files, min(n, len(all_files)))
    _, axs = plt.subplots(3, 4, figsize=(16, 11), constrained_layout=True)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, f in zip(axs.ravel(), files):
        img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        lbl = f.replace("images", "labels").rsplit(".", 1)[0] + ".txt"
        if os.path.exists(lbl):
            for line in open(lbl):
                p = line.split()
                if len(p) == 9:   # OBB: cls x1 y1 x2 y2 x3 y3 x4 y4
                    pts = (np.array(p[1:], dtype=float).reshape(4, 2) * [w, h]).astype(np.int32)
                    cv2.polylines(img, [pts], True, (0, 255, 0), 3)
                    continue
                if len(p) < 5:
                    continue
                _, cx, cy, bw, bh = map(float, p[:5])
                x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
                x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
        ax.imshow(img)
        # tên file dưới ảnh để đối chiếu; ngắt dòng vì tên Roboflow (.rf.<hash>) rất dài
        ax.text(0.5, -0.02, textwrap.fill(os.path.basename(f), 40), transform=ax.transAxes,
                ha="center", va="top", fontsize=8)
    plt.show()
