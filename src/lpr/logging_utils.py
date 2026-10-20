import datetime
import glob
import json
import os
import platform

import numpy as np


def log_dataset(root, out_path):
    """Stage 1: log dataset trước khi train."""
    info = {"time": datetime.datetime.now().isoformat(), "splits": {}}
    for sp in ("train", "val", "test"):
        imgs = glob.glob(f"{root}/images/{sp}/*")
        ratios = []
        n_boxes = 0
        for lbl in glob.glob(f"{root}/labels/{sp}/*.txt"):
            for line in open(lbl):
                p = line.split()
                if len(p) == 5:
                    n_boxes += 1
                    ratios.append(float(p[3]) * float(p[4]))
        info["splits"][sp] = {
            "n_images": len(imgs),
            "n_boxes": n_boxes,
            "box_area_ratio": {
                "mean": float(np.mean(ratios)) if ratios else None,
                "p5": float(np.percentile(ratios, 5)) if ratios else None,
                "p95": float(np.percentile(ratios, 95)) if ratios else None,
            },
        }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(info, open(out_path, "w"), ensure_ascii=False, indent=2)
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
    json.dump(info, open(f"{run_dir}/run_info.json", "w"), ensure_ascii=False, indent=2)
    return info


def eval_and_log(weights, data_yaml, run_dir, split="test"):
    """Log sau khi train: kết quả eval.

    split="test" chỉ nên gọi một lần cho bản cuối cùng được chọn. Khi so sánh
    nhiều config/experiment (yolo26s vs n, imgsz khác nhau...), dùng
    split="val" để tránh leak qua test set.
    """
    from ultralytics import YOLO

    r = YOLO(weights).val(data=data_yaml, split=split)
    res = {
        "split": split,
        "mAP50": float(r.box.map50),
        "mAP50-95": float(r.box.map),
        "precision": float(r.box.mp),
        "recall": float(r.box.mr),
    }
    json.dump(res, open(f"{run_dir}/eval_{split}.json", "w"), indent=2)
    return res


def save_report(run_dir, run_name, phase, repo="."):
    """Copy các file nhỏ từ run (trên Drive) về reports/<phase>/<run_name>/ để commit."""
    import shutil

    dst = f"{repo}/reports/{phase}/{run_name}"
    os.makedirs(dst, exist_ok=True)
    for f in ("args.yaml", "results.csv", "run_info.json", "eval_test.json", "confusion_matrix.png"):
        src = f"{run_dir}/{f}"
        if os.path.exists(src):
            shutil.copy(src, dst)
