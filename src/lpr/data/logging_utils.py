import datetime
import glob
import json
import os
import platform
import shutil

import numpy as np


def _dump_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def log_dataset(root, out_path):
    """Stage 1: log dataset trước khi train."""
    info = {"time": datetime.datetime.now().isoformat(), "splits": {}}
    n_cols = set()
    for sp in ("train", "val", "test"):
        ratios = []   # diện tích box / diện tích ảnh (toạ độ đã chuẩn hoá)
        for lbl in glob.glob(f"{root}/labels/{sp}/*.txt"):
            with open(lbl) as f:
                for line in f:
                    p = line.split()
                    if len(p) == 5:
                        ratios.append(float(p[3]) * float(p[4]))
                    elif len(p) == 9:   # OBB: diện tích đa giác bằng công thức shoelace
                        x, y = np.array(p[1::2], dtype=float), np.array(p[2::2], dtype=float)
                        ratios.append(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
                    else:
                        continue
                    n_cols.add(len(p))
        if len(n_cols) > 1:
            raise ValueError(f"{root}: label lẫn box 5 cột và OBB 9 cột")
        info["splits"][sp] = {
            "n_images": len(glob.glob(f"{root}/images/{sp}/*")),
            "n_boxes": len(ratios),
            "box_area_ratio": {
                "mean": float(np.mean(ratios)) if ratios else None,
                "p5": float(np.percentile(ratios, 5)) if ratios else None,
                "p95": float(np.percentile(ratios, 95)) if ratios else None,
            },
        }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    _dump_json(info, out_path)
    return info


def save_run_info(run_dir, extra=None):
    """Log sau khi train: thông tin môi trường."""
    import torch
    import ultralytics

    info = {
        "time": datetime.datetime.now().isoformat(),
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "python": platform.python_version(),
    }
    if extra:
        info.update(extra)
    _dump_json(info, f"{run_dir}/run_info.json")
    return info


def eval_and_log(weights, data_yaml, run_dir, split="test"):
    """Log kết quả eval. split="test" chỉ gọi 1 lần cho bản cuối; so sánh config thì dùng split="val"."""
    from ultralytics import YOLO

    from lpr.device import get_device

    r = YOLO(weights).val(data=data_yaml, split=split, device=get_device())
    res = {
        "split": split,
        "mAP50": float(r.box.map50),
        "mAP50-95": float(r.box.map),
        "precision": float(r.box.mp),
        "recall": float(r.box.mr),
    }
    _dump_json(res, f"{run_dir}/eval_{split}.json")
    return res


def save_report(run_dir, run_name, phase, repo="."):
    """Copy các file nhỏ từ run (trên Drive) về reports/<phase>/<run_name>/ để commit."""
    dst = f"{repo}/reports/{phase}/{run_name}"
    os.makedirs(dst, exist_ok=True)
    for f in ("args.yaml", "results.csv", "run_info.json", "eval_test.json", "confusion_matrix.png"):
        src = f"{run_dir}/{f}"
        if os.path.exists(src):
            shutil.copy(src, dst)
