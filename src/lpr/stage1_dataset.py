"""Dựng dataset Stage 1 (detect biển số) V2: gom nguồn đã duyệt, kiểm tra, dedup, chia theo cảnh, thống kê.

Không lọc box theo kích thước: chỉ loại nhãn sai và box trùng cùng một biển (xem SPEC.md).
CLI mỏng: scripts/build_stage1_dataset.py.
"""
import csv
import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

HASH_DIST = 6        # dHash 256 bit: ngưỡng Hamming coi là gần-trùng (chỉ gộp khi bộ box cũng khớp)
BOX_IOU = 0.9        # hai frame gần-trùng chỉ bị gộp khi bộ box khớp nhau ở IoU này
SAME_PLATE_IOU = 0.999   # hai box gần như chồng khít trong một frame = cùng một biển bị vẽ hai lần
SUSPECT_IOU = 0.7    # cặp box chồng nhiều nhưng chưa khít: chỉ báo để người duyệt xem lại, không tự xoá
COORD_TOL = 1e-4     # sai số làm tròn khi xuất nhãn từ CVAT
SIZE_EDGES_PX = (20, 28)   # nhóm báo cáo <20 / 20-27 / >=28 px gốc; chỉ để thống kê, không lọc nhãn
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def size_group(width_px):
    """Nhóm kích thước (px gốc) dùng cho báo cáo."""
    lo, hi = SIZE_EDGES_PX
    return f"<{lo}" if width_px < lo else (f"{lo}-{hi - 1}" if width_px < hi else f">={hi}")


def read_label_rows(path):
    """Đọc file nhãn YOLO -> list (class_id, cx, cy, w, h); dòng sai định dạng ném ValueError."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        p = line.split()
        if len(p) != 5:
            raise ValueError(f"dòng không đủ 5 cột: {line!r}")
        rows.append((p[0], *[float(x) for x in p[1:]]))
    return rows


def source_layout(src):
    """Trả (thư mục ảnh, thư mục nhãn): bố cục images/labels hoặc frames/gt_labels (CVAT pilot)."""
    for img_dir, lab_dir in (("images", "labels"), ("frames", "gt_labels")):
        if (src / img_dir).is_dir() and (src / lab_dir).is_dir():
            return src / img_dir, src / lab_dir
    raise SystemExit(f"{src} không có images/+labels/ hoặc frames/+gt_labels/ -- kiểm tra lại đường dẫn --source")


def group_names(src, stems):
    """Nhóm cảnh của từng frame: cột video_id trong manifest.csv nếu có, không thì bỏ hậu tố _f<số>/_t<số>."""
    manifest = src / "manifest.csv"
    if manifest.exists():
        with manifest.open(encoding="utf-8") as f:
            by_id = {r["sample_id"]: r["video_id"] for r in csv.DictReader(f) if r.get("video_id")}
        if by_id:
            return {s: by_id.get(s, src.name) for s in stems}
    return {s: re.sub(r"_[ft]\d+$", "", s) or src.name for s in stems}


def collect(sources, scene_map=None):
    """Gom ảnh + nhãn từ các thư mục nguồn; thiếu nhãn hoặc trùng id thì dừng sớm."""
    scene_map = scene_map or {}
    recs, seen = [], {}
    for src in map(Path, sources):
        img_dir, lab_dir = source_layout(src)
        images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        groups = group_names(src, [p.stem for p in images])
        for img in images:
            lab = lab_dir / (img.stem + ".txt")
            if not lab.exists():
                raise SystemExit(f"Ảnh {img} chưa có file nhãn {lab.name} -- ảnh chưa duyệt không được vào dataset")
            if img.stem in seen:
                raise SystemExit(f"Trùng sample_id {img.stem} giữa {seen[img.stem]} và {src} -- đổi tên một bên")
            seen[img.stem] = src
            try:
                rows = read_label_rows(lab)
            except ValueError as e:
                raise SystemExit(f"Nhãn lỗi {lab}: {e}")
            g = groups[img.stem]
            recs.append(dict(id=img.stem, img=img, lab=lab, rows=rows, group=scene_map.get(g, g), source=src.name))
    if not recs:
        raise SystemExit("Không thu được ảnh nào -- kiểm tra --source")
    return recs


def check_records(recs):
    """Kiểm tra kỹ thuật: ảnh đọc được, class 0, w/h > 0, mọi mép box nằm trong ảnh; có lỗi thì dừng."""
    problems = []
    for r in recs:
        im = cv2.imdecode(np.frombuffer(r["img"].read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if im is None:
            problems.append(f"{r['img']}: không đọc được ảnh")
            continue
        r["h"], r["w"] = im.shape
        r["gray"] = im
        for cls, cx, cy, w, h in r["rows"]:
            if cls != "0":
                problems.append(f"{r['lab'].name}: class {cls} (chỉ cho phép 0=plate)")
            elif w <= 0 or h <= 0:
                problems.append(f"{r['lab'].name}: box có w/h <= 0")
            elif min(cx - w / 2, cy - h / 2) < -COORD_TOL or max(cx + w / 2, cy + h / 2) > 1 + COORD_TOL:
                problems.append(f"{r['lab'].name}: box vượt mép ảnh ({cx:.4f} {cy:.4f} {w:.4f} {h:.4f})")
    if problems:
        raise SystemExit("Nhãn/ảnh không hợp lệ (sửa rồi chạy lại):\n  " + "\n  ".join(problems[:20])
                         + (f"\n  ... và {len(problems) - 20} lỗi nữa" if len(problems) > 20 else ""))


def iou(a, b):
    """IoU hai box (cx, cy, w, h)."""
    iw = min(a[0] + a[2] / 2, b[0] + b[2] / 2) - max(a[0] - a[2] / 2, b[0] - b[2] / 2)
    ih = min(a[1] + a[3] / 2, b[1] + b[3] / 2) - max(a[1] - a[3] / 2, b[1] - b[3] / 2)
    inter = max(iw, 0) * max(ih, 0)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-12)


def drop_same_plate_boxes(recs):
    """Xoá box vẽ trùng khít cho cùng một biển; đếm cặp chồng nhiều (chưa khít) để báo người duyệt."""
    removed, suspects = 0, []
    for r in recs:
        kept = []
        for row in r["rows"]:
            ious = [iou(row[1:], k[1:]) for k in kept]
            if ious and max(ious) >= SAME_PLATE_IOU:
                removed += 1
                continue
            if ious and max(ious) >= SUSPECT_IOU:
                suspects.append(r["id"])
            kept.append(row)
        r["rows"] = kept
    return removed, sorted(set(suspects))


def dhash(gray):
    """dHash 16x16 (256 bit) của ảnh xám."""
    s = cv2.resize(gray, (17, 16), interpolation=cv2.INTER_AREA)
    return (s[:, 1:] > s[:, :-1]).ravel()


def same_boxes(a, b):
    """Hai bộ box giống nhau: cùng số lượng và mỗi box có box tương ứng IoU >= BOX_IOU."""
    if len(a) != len(b):
        return False
    left = list(b)
    for x in a:
        j = next((k for k, y in enumerate(left) if iou(x[1:], y[1:]) >= BOX_IOU), None)
        if j is None:
            return False
        left.pop(j)
    return True


def dedup(recs):
    """Gộp md5 trùng hoặc gần-trùng (dHash gần + bộ box khớp, cùng cảnh); frame không có biển chỉ gộp khi md5 trùng."""
    n = len(recs)
    md5 = [hashlib.md5(r["img"].read_bytes()).hexdigest() for r in recs]
    hs = np.array([np.packbits(dhash(r["gray"])) for r in recs])
    pop = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first = {}
    for i, m in enumerate(md5):
        if m in first:
            parent[find(i)] = find(first[m])
        else:
            first[m] = i
    for i in range(n):
        if not recs[i]["rows"]:
            continue  # nền: hash gần-trùng không đủ chắc để bỏ ảnh âm tính
        d = pop[hs[i] ^ hs[i + 1:]].sum(1)
        for k in np.where(d <= HASH_DIST)[0]:
            j = i + 1 + int(k)
            if recs[i]["group"] == recs[j]["group"] and same_boxes(recs[i]["rows"], recs[j]["rows"]):
                parent[find(j)] = find(i)
    clusters = defaultdict(list)
    for i in range(n):
        clusters[find(i)].append(i)
    keep = [max(c, key=lambda i: (len(recs[i]["rows"]), -i)) for c in clusters.values()]
    return [recs[i] for i in sorted(keep)], Counter(len(c) for c in clusters.values())


def split_groups(recs, test_sources, seed, target=(0.8, 0.1, 0.1), val_sources=()):
    """Gán nhóm cảnh -> train/val/test sát 8/1/1 theo số ảnh (phụ theo số box); nguồn test độc lập cố định vào test.

    Có val_sources thì val/test do người dùng chỉ định theo nguồn, mọi cảnh còn lại vào train (không tìm cách chia).
    """
    size, boxes = Counter(), Counter()
    for r in recs:
        size[r["group"]] += 1
        boxes[r["group"]] += len(r["rows"])
    forced = {r["group"] for r in recs if r["source"] in test_sources}
    free = sorted(g for g in size if g not in forced)
    assign = {g: "test" for g in forced}
    if val_sources:
        forced_val = {r["group"] for r in recs if r["source"] in val_sources}
        if forced_val & forced:
            raise SystemExit(f"Cảnh {sorted(forced_val & forced)} nằm ở cả nguồn val và nguồn test -- tách lại --val-source/--test-source")
        assign.update({g: "val" for g in forced_val})
        assign.update({g: "train" for g in free if g not in forced_val})
        return assign
    if len(free) < 4:
        print(f"CẢNH BÁO: chỉ có {len(free)} cảnh ngoài test -- chưa đủ để chia train/val, tất cả vào train")
        assign.update({g: "train" for g in free})
        return assign
    n_img, n_box = sum(size.values()), max(sum(boxes.values()), 1)
    min_val = 2 if len(free) >= 6 else 1
    rng = random.Random(seed)
    best, best_cost = None, 1e9
    for _ in range(200000):
        cand = dict(assign)
        for g in free:
            cand[g] = rng.choices(["train", "val", "test"], weights=[8, 1, 1])[0]
        if sum(1 for g in free if cand[g] == "val") < min_val or all(cand[g] != "train" for g in free):
            continue
        cost = 0.0
        for s, t in (("val", target[1]), ("test", target[2])):
            gi = sum(size[g] for g in cand if cand[g] == s) / n_img
            gb = sum(boxes[g] for g in cand if cand[g] == s) / n_box
            cost += (gi - t) ** 2 + 0.5 * (gb - t) ** 2
        if cost < best_cost:
            best, best_cost = cand, cost
    return best


def check_leak(recs, assign):
    """Không cảnh nào và không ảnh md5 nào nằm ở hai split."""
    seen = {}
    for r in recs:
        s = assign[r["group"]]
        m = hashlib.md5(r["img"].read_bytes()).hexdigest()
        if seen.setdefault(m, s) != s:
            raise SystemExit(f"Rò rỉ: ảnh {r['id']} có bản trùng ở split {seen[m]} và {s}")


def box_table(recs, assign, imgsz_list):
    """Một dòng mỗi box: kích thước px gốc, nhóm kích thước, kích thước sau letterbox cho từng imgsz."""
    out = []
    for r in recs:
        for _, cx, cy, w, h in r["rows"]:
            row = dict(sample_id=r["id"], split=assign[r["group"]], group=r["group"], source=r["source"],
                       w_px=round(w * r["w"], 2), h_px=round(h * r["h"], 2), size_group=size_group(w * r["w"]))
            for s in imgsz_list:
                row[f"w_at_{s}"] = round(w * r["w"] * s / max(r["w"], r["h"]), 2)
            out.append(row)
    return out


def summarize(recs, assign, boxes, imgsz_list):
    """Thống kê theo split: ảnh, ảnh nền, box, box/ảnh, cảnh, nguồn, nhóm kích thước, phân vị độ rộng."""
    res = {}
    for s in ("train", "val", "test"):
        rs = [r for r in recs if assign[r["group"]] == s]
        bs = [b for b in boxes if b["split"] == s]
        pct = lambda key: [round(float(np.percentile([b[key] for b in bs], q)), 1) for q in (5, 50, 95)] if bs else []
        res[s] = dict(images=len(rs), empty_images=sum(not r["rows"] for r in rs), boxes=len(bs),
                      boxes_per_image=round(len(bs) / max(len(rs), 1), 2),
                      groups=sorted({r["group"] for r in rs}), by_source=dict(Counter(r["source"] for r in rs)),
                      size_groups_px=dict(Counter(b["size_group"] for b in bs)),
                      w_px_p5_p50_p95=pct("w_px"),
                      **{f"w_at_{i}_p5_p50_p95": pct(f"w_at_{i}") for i in imgsz_list})
    return res


def export(recs, assign, boxes, out, version, imgsz_list):
    """Copy ảnh, ghi nhãn, data.yaml, dataset_index.csv, boxes.csv, dataset_version.json (kèm checksum)."""
    if out.exists():
        raise SystemExit(f"{out} đã tồn tại -- đổi --out để không trộn dữ liệu cũ")
    index, sums = [], []
    for r in recs:
        s = assign[r["group"]]
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)
        shutil.copy2(r["img"], out / "images" / s / (r["id"] + r["img"].suffix.lower()))
        text = "".join(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for _, cx, cy, w, h in r["rows"])
        (out / "labels" / s / (r["id"] + ".txt")).write_text(text, encoding="utf-8")
        sums.append(f"{s}/{r['id']}/{hashlib.md5(r['img'].read_bytes()).hexdigest()}/{hashlib.md5(text.encode()).hexdigest()}")
        index.append(dict(sample_id=r["id"], split=s, group=r["group"], source=r["source"],
                          width=r["w"], height=r["h"], n_boxes=len(r["rows"])))
    (out / "data.yaml").write_text("path: .\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                   "names:\n  0: plate\n", encoding="utf-8")
    for name, rows in (("dataset_index.csv", index), ("boxes.csv", boxes)):
        if rows:
            with (out / name).open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    stats = summarize(recs, assign, boxes, imgsz_list)
    sha = hashlib.sha256("\n".join(sorted(sums)).encode()).hexdigest()
    meta = dict(dataset_version=version, sha256=sha, counts={s: stats[s]["images"] for s in stats})
    (out / "dataset_version.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    return meta, stats
