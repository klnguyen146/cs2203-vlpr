"""Sinh dữ liệu giả (ảnh tổng hợp + plates.json) để thử công cụ khi chưa có output Stage 2."""
import json
import random
from pathlib import Path

import cv2
import numpy as np


def make_demo(out, cameras=2, videos=3, frames=14, seed=0):
    out, rng = Path(out), random.Random(seed)
    for c in range(cameras):
        for v in range(videos):
            vid = f"cam{c}h_{v}_9_22_abc{v}"
            d = out / "stage2" / vid / "sig0"
            (d / "frames").mkdir(parents=True, exist_ok=True)
            fl = {}
            for fi in range(frames):
                W, H = 960, 540
                img = np.full((H, W, 3), 90, np.uint8)
                cv2.randn(img, (90, 90, 90), (12, 12, 12))
                vehicles, plates = [], []
                for k in range(rng.randint(1, 3)):
                    vw = rng.randint(140, 260)
                    x, y = rng.randint(10, W - vw - 10), rng.randint(60, H - 220)
                    vb = [x, y, x + vw, y + int(vw * 0.7)]
                    cv2.rectangle(img, tuple(vb[:2]), tuple(vb[2:]), (40, 60, 150), -1)
                    vehicles.append({"bbox": vb, "cls": rng.choice(["car", "motorcycle", "truck"]), "track_id": k})
                    if rng.random() < 0.8:      # 20% xe không có biển (để thử cảnh báo)
                        pw = rng.randint(14, 50)
                        px, py = x + vw // 2 - pw // 2, vb[3] - 28
                        pb = [px, py, px + pw, py + int(pw / 3)]
                        cv2.rectangle(img, tuple(pb[:2]), tuple(pb[2:]), (235, 235, 235), -1)
                        plates.append({"bbox": pb, "conf": round(rng.uniform(.3, .95), 2), "quality": round(rng.random(), 2),
                                       "track_id": k, "n_chars": rng.choice([0, 8, 9])})
                if rng.random() < 0.5:   # dương tính giả
                    fx, fy = rng.randint(0, W - 60), rng.randint(0, H - 30)
                    plates.append({"bbox": [fx, fy, fx + 40, fy + 25], "conf": round(rng.uniform(.1, .4), 2), "quality": .2, "n_chars": 0})
                name = f"{vid}_f{fi:09d}.jpg"
                cv2.imwrite(str(d / "frames" / name), img)
                fl[f"{vid}_f{fi:09d}.jpg"] = {"frame_index": fi * 30, "width": W, "height": H, "vehicles": vehicles, "plates": plates}
            (d / "done.json").write_text("{}")
            (d / "plates.json").write_text(json.dumps({"frames": fl}))
    # ảnh cho tập không thiên lệch
    for c in range(cameras):
        d = out / "raw" / f"cam{c}"
        d.mkdir(parents=True, exist_ok=True)
        for i in range(10):
            cv2.imwrite(str(d / f"{i:05d}.jpg"), np.full((540, 960, 3), 70 + i * 5, np.uint8))
    return out
