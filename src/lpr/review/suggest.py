"""Gợi ý box biển bị detector bỏ sót: chạy một model YOLO một lớp trên toàn frame (không phụ thuộc xe), confidence thấp,
cắt ô để biển nhỏ không bị co; kết quả ghi vào suggestions.json để giao diện hiện nét đứt (chọn rồi bấm A).

Chạy: python -m lpr.review suggest --work <thư mục kết quả> --user B --weights best.pt [--limit 60] [--eval]
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from .paths import find_images_root, image_file
from .schema import iou, read_csv, write_json

EVAL_CONFS = (0.05, 0.1, 0.2, 0.3, 0.5)     # mốc confidence để so recall và gợi ý thừa khi chọn ngưỡng
GT_SOURCES = ("manual", "suggestion")       # biển người duyệt tự thêm = biển detector đã bỏ sót (redrawn chỉ là sửa box có sẵn)


def _starts(n, size, stride):
    """Toạ độ bắt đầu các ô phủ kín đoạn [0, n); ô cuối dịch lùi cho vừa biên thay vì thu nhỏ."""
    if n <= size:
        return [0]
    return list(range(0, n - size, stride)) + [n - size]


def tiles(w, h, size, overlap):
    """[(x0, y0, x1, y1)] các ô vuông cạnh `size` phủ frame, chồng nhau `overlap` (0-1) để biển nằm trên biên ô vẫn trọn ở một ô nào đó."""
    stride = max(1, int(size * (1 - overlap)))
    return [(x, y, min(x + size, w), min(y + size, h)) for y in _starts(h, size, stride) for x in _starts(w, size, stride)]


def nms(dets, thr):
    """dets: [(x1, y1, x2, y2, conf)]; giữ box conf cao hơn khi hai box chồng nhau từ IoU `thr`."""
    keep = []
    for d in sorted(dets, key=lambda d: -d[4]):
        if all(iou(d[:4], k[:4]) < thr for k in keep):
            keep.append(d)
    return keep


def detect_tiled(predict, img, size, overlap, nms_iou=0.5, batch=16):
    """Chạy predict(list ảnh) -> list(list (x1, y1, x2, y2, conf) theo toạ độ ô) trên từng ô rồi đưa về toạ độ frame, NMS chung.
    size = 0 thì chạy cả frame một lần."""
    h, w = img.shape[:2]
    boxes = tiles(w, h, size, overlap) if size else [(0, 0, w, h)]
    dets = []
    for i in range(0, len(boxes), batch):
        part = boxes[i:i + batch]
        for (x0, y0, _, _), res in zip(part, predict([img[b[1]:b[3], b[0]:b[2]] for b in part])):
            dets += [(d[0] + x0, d[1] + y0, d[2] + x0, d[3] + y0, d[4]) for d in res]
    return nms(dets, nms_iou)


def yolo_predict(weights, conf, imgsz, device=None):
    """predict(list ảnh) cho detect_tiled bằng ultralytics; import trong hàm vì thư viện nặng và không bắt buộc cài."""
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("Chưa cài ultralytics. Chạy: pip install ultralytics (hoặc chạy lệnh này ở Colab).")
    if not Path(weights).exists():
        raise SystemExit(f"Không thấy weights {weights} -- truyền đường dẫn file .pt đã train (vd best.pt của Stage 1).")
    model = YOLO(str(weights))

    def predict(imgs):
        out = []
        for r in model.predict(imgs, conf=conf, imgsz=imgsz, device=device, verbose=False):
            xyxy, cf = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
            out.append([(*b, c) for b, c in zip(xyxy.tolist(), cf.tolist())])
        return out
    return predict


def owners(work):
    """Các người dùng được giao frame trong thư mục kết quả (cột owner của assignments.csv), theo thứ tự tên."""
    return sorted({r["owner"] for r in read_csv(Path(work) / "assignments.csv") if r["owner"]})


def run_subprocess(work, user, log, images_root=None):
    """Chạy lệnh `suggest` cho một thư mục kết quả ở tiến trình riêng, đẩy từng dòng in ra vào log; trả số gợi ý (dòng tóm tắt).
    Tiến trình riêng vì torch và opencv cùng nạp libomp dễ segfault trong server; ưu tiên python của venv dự án (env LPR_SUGGEST_PYTHON ghi đè)."""
    root = Path(__file__).resolve().parents[3]
    venv = root / "data" / "suggest_model" / "venv" / "bin" / "python"
    py = os.environ.get("LPR_SUGGEST_PYTHON") or (str(venv) if venv.exists() else sys.executable)
    cmd = [py, "-m", "lpr.review", "suggest", "--work", str(work), "--user", user] + (["--images-root", str(images_root)] if images_root else [])
    env = {**os.environ, "PYTHONPATH": str(root / "src"), "PYTHONIOENCODING": "utf-8"}
    p = subprocess.Popen(cmd, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    first = last = ""
    for line in p.stdout:
        line = line.rstrip()
        if line:
            first, last = first or line, line
            log(line)
    if p.wait():
        hint = " -- cài ultralytics cho python này (pip install ultralytics) hoặc đặt env LPR_SUGGEST_PYTHON tới python đã cài." if "ultralytics" in last else ""
        raise RuntimeError(f"suggest lỗi (mã {p.returncode}): {last or 'tiến trình thoát đột ngột (xem libomp trong README)'}{hint}")
    return first      # dòng đầu của lệnh là tóm tắt "N frame, M gợi ý"


def read_image(path):
    """Ảnh BGR, hoặc None nếu thiếu file (ảnh gốc có thể đã được dọn sau khi verify)."""
    if not Path(path).exists():
        return None
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)     # imdecode vì đường dẫn có ký tự Unicode


def _image_path(work, row, images_root):
    return image_file(find_images_root(images_root, work), row)


def _review_boxes(work, user):
    """{sample_id: {"drawn": [box người duyệt vẽ hoặc sửa], "added": [box tự thêm]}} từ review_<user>.csv."""
    out = {}
    for r in read_csv(Path(work) / f"review_{user}.csv"):
        if r["kind"] != "plate" or r["x1"] == "":
            continue
        box = [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
        e = out.setdefault(r["sample_id"], {"drawn": [], "added": []})
        e["drawn"].append(box)
        if r["source"] in GT_SOURCES:
            e["added"].append(box)
    return out


def evaluate(frames, iou_thr=0.3):
    """frames: [(gt, [(box, conf)])]; với mỗi mốc EVAL_CONFS trả recall của biển bị sót và số gợi ý không khớp biển nào trên mỗi frame."""
    rows = []
    for c in EVAL_CONFS:
        hit = extra = gts = 0
        for gt, sug in frames:
            cur = [b for b, s in sug if s >= c]
            pairs = sorted(((iou(g, b), i, j) for i, g in enumerate(gt) for j, b in enumerate(cur)), reverse=True)
            ug, ub = set(), set()
            for v, i, j in pairs:
                if v < iou_thr:
                    break
                if i not in ug and j not in ub:
                    ug.add(i), ub.add(j)
            gts += len(gt)
            hit += len(ug)
            extra += len(cur) - len(ub)
        rows.append({"conf": c, "recall": hit / gts if gts else 0.0, "gt": gts, "hit": hit, "extra_per_frame": extra / max(len(frames), 1)})
    return rows


def suggest(work, user, detect, images_root=None, limit=None, new_iou=0.3, min_w=6, conf=0.05, evaluate_only=False, dry_run=False, load_image=read_image, offset=0):
    """Gợi ý box bị sót cho các frame của `user` (theo sample_id, bỏ `offset` frame đầu rồi lấy `limit` frame; offset để chấm trên đoạn val của trainset).

    detect(img) -> [(x1, y1, x2, y2, conf)] trên toàn frame (xem detect_tiled). Gợi ý chỉ giữ box chưa trùng (IoU < new_iou) box detector,
    box người duyệt đã vẽ; box dưới min_w px bị bỏ. evaluate_only: không ghi file, chấm theo biển người duyệt đã tự thêm.
    """
    work = Path(work)
    manifest = {r["sample_id"]: r for r in read_csv(work / "manifest.csv")}
    if not manifest:
        raise SystemExit(f"Không thấy manifest.csv trong {work} -- trỏ --work tới thư mục kết quả của một video (output_filtered/<video>).")
    mine = sorted({r["sample_id"] for r in read_csv(work / "assignments.csv") if r["owner"] == user and r["sample_id"] in manifest})     # set: frame hiệu chuẩn giao cho cả hai người
    if not mine:
        raise SystemExit(f"Người dùng {user} không có frame nào trong {work}.")
    sids = mine[offset:][:limit] if limit else mine[offset:]
    det = json.loads((work / "detections.json").read_text(encoding="utf-8"))
    rev = _review_boxes(work, user)
    result, frames, missing, n_sug = {}, [], 0, 0
    for sid in sids:
        img = load_image(_image_path(work, manifest[sid], images_root))
        if img is None:
            missing += 1
            continue
        known = [p["bbox"] for p in det[sid]["plates"]]
        if not evaluate_only:      # khi chấm, box người duyệt đã thêm chính là đáp án nên không được coi là "đã biết"
            known += rev.get(sid, {}).get("drawn", [])
        new = [(list(d[:4]), d[4]) for d in detect(img) if d[2] - d[0] >= min_w and d[4] >= conf and all(iou(d[:4], k) < new_iou for k in known)]
        result[sid] = new
        n_sug += len(new)
        frames.append((rev.get(sid, {}).get("added", []), new))
    if missing == len(sids):
        raise SystemExit(f"Không đọc được ảnh nào (thiếu {missing} frame) -- truyền --images-root là thư mục Stage 2 có ảnh, hoặc nạp ảnh về máy trước.")
    summary = {"frames": len(sids) - missing, "missing_images": missing, "suggestions": n_sug}
    if evaluate_only:
        summary["eval"] = evaluate(frames, new_iou)
        return summary
    if not dry_run:
        f = work / "suggestions.json"
        try:
            cur = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        except ValueError:
            raise SystemExit(f"{f} không phải JSON hợp lệ -- xóa hoặc sửa file rồi chạy lại.")
        for sid, new in result.items():      # chỉ ghi đè frame vừa xử lý, giữ gợi ý của frame khác
            if new:
                cur[sid] = [[round(float(v), 1) for v in b] for b, _ in new]      # float: toạ độ có thể là số numpy, json không ghi được
            else:
                cur.pop(sid, None)
        write_json(f, cur)
        summary["file"] = str(f)
    return summary
