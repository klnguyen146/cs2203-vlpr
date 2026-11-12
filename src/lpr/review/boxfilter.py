"""Lọc box nhỏ khỏi các dataset YOLO trong output/: box dưới ngưỡng bị bỏ, kết quả ghi sang thư mục mới (không đụng bản gốc).

Ghi riêng vì Lưu/merge xuất lại dataset_<user>/ từ quyết định duyệt và sẽ ghi đè mọi chỉnh sửa tại chỗ.
Dùng chung cho lệnh `filter` và trang Lọc box của giao diện.
"""
import os
import json
import shutil
import unicodedata
from pathlib import Path

import cv2

from .schema import OUTPUT_DIR, iou, read_csv, write_csv
from .export import INDEX_COLUMNS

SUFFIX = "_filtered"
HIST_EDGES = (10, 20, 30, 40, 60, 100)      # biên các nhóm chiều rộng (px) cho biểu đồ chọn ngưỡng
CONF_EDGES = (0.3, 0.5, 0.7, 0.9)           # biên các nhóm confidence
CONF_MATCH_IOU = 0.3                        # box đã verify khớp box detector khi IoU từ mức này (box vẽ lại thường chỉ sát hơn box gốc)
_CACHE = {}


def find_datasets(roots):
    """Mỗi đường dẫn là một dataset (có labels/) hoặc thư mục chứa nhiều <kết quả>/dataset_<user>/ (như output/)."""
    out = []
    for r in roots:
        r = Path(r)
        if (r / "labels").is_dir():
            out.append(r)
        else:
            out += sorted(d for d in r.glob("*/dataset_*") if (d / "labels").is_dir() and not d.name.endswith(SUFFIX))
    return out


def list_datasets(root=None, depth=3):
    """Mọi thư mục có images/ và labels/ trong output/ (sâu tối đa depth cấp), kể cả bản *_filtered."""
    root = Path(root or OUTPUT_DIR)
    out = []

    def walk(d, level):
        try:
            subs = sorted(p for p in d.iterdir() if p.is_dir())
        except OSError:
            return
        for p in subs:
            if (p / "labels").is_dir() and (p / "images").is_dir():
                out.append(p)
            elif level < depth:
                walk(p, level + 1)
    walk(root, 1)
    return out


def resolve(rel, root=None):
    """Đường dẫn tương đối trong output/ -> thư mục dataset; ValueError nếu ra ngoài output/ hoặc không phải dataset."""
    root = Path(root or OUTPUT_DIR).resolve()
    p = (root / str(rel)).resolve()
    if not p.is_relative_to(root) or not (p / "labels").is_dir() or not (p / "images").is_dir():
        raise ValueError("Không phải thư mục dataset trong output/.")
    return p


def same_dir(a, b):
    """So sánh thư mục theo inode và theo Unicode chuẩn hóa: đường dẫn tiếng Việt gõ tay (NFC) khác chuỗi với tên trên đĩa (NFD) của macOS."""
    a, b = Path(a), Path(b)
    if a.exists() and b.exists():
        return os.path.samefile(a, b)
    norm = lambda p: unicodedata.normalize("NFC", str(p.resolve()))
    return norm(a) == norm(b)


def keep_box(w, h, min_w, min_h, min_area):
    return w >= min_w and h >= min_h and w * h >= min_area


def _manifest_sizes(ds):
    return {r["sample_id"]: (int(r["width"]), int(r["height"])) for r in read_csv(ds.parent / "manifest.csv")}


def _match_conf(frame_boxes, w, h, plates):
    """Confidence của detector cho từng box đã verify, ghép tham lam theo IoU; None nếu không khớp (box vẽ tay, thiếu detections.json)."""
    cur = []
    for cx, cy, bw, bh in frame_boxes:
        cur.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    pairs = sorted(((iou(a, p["bbox"]), i, j) for i, a in enumerate(cur) for j, p in enumerate(plates)), reverse=True)
    out, ui, uj = [None] * len(cur), set(), set()
    for v, i, j in pairs:
        if v < CONF_MATCH_IOU:
            break
        if i not in ui and j not in uj:
            ui.add(i), uj.add(j)
            out[i] = plates[j].get("conf")
    return out


def load_dataset(ds, fresh=False):
    """[{sid, img, w, h, boxes: [(cx, cy, bw, bh) chuẩn hóa], lines}] theo sample_id; cache theo thời điểm sửa thư mục labels."""
    ds = Path(ds)
    stamp = (ds / "labels").stat().st_mtime_ns
    hit = _CACHE.get(str(ds))
    if hit and hit[0] == stamp and not fresh:
        return hit[1]
    sizes = _manifest_sizes(ds)
    try:
        det = json.loads((ds.parent / "detections.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        det = {}
    imgs = {p.stem: p for p in (ds / "images").iterdir() if p.is_file()}
    frames = []
    for lab in sorted((ds / "labels").glob("*.txt")):
        img = imgs.get(lab.stem)
        if img is None:
            continue
        wh = sizes.get(lab.stem)
        if wh is None:
            im = cv2.imread(str(img))
            if im is None:
                continue
            wh = (im.shape[1], im.shape[0])
        boxes, lines = [], []
        for ln in lab.read_text(encoding="utf-8").splitlines():
            parts = ln.split()
            if len(parts) == 5:
                boxes.append(tuple(float(v) for v in parts[1:]))
                lines.append(ln.strip())
        conf = _match_conf(boxes, wh[0], wh[1], (det.get(lab.stem) or {}).get("plates", []))
        frames.append({"sid": lab.stem, "img": img, "w": wh[0], "h": wh[1], "boxes": boxes, "lines": lines, "conf": conf})
    _CACHE[str(ds)] = (stamp, frames)
    return frames


def box_px(f, b):
    return b[2] * f["w"], b[3] * f["h"]


def reasons(f, th):
    """Lý do từng box bị bỏ theo ngưỡng: '' (giữ), 'size', 'conf' hoặc 'size+conf'. Box không rõ confidence không bị bỏ vì conf."""
    out = []
    for b, c in zip(f["boxes"], f["conf"]):
        r = []
        if not keep_box(*box_px(f, b), th.get("min_w", 0), th.get("min_h", 0), th.get("min_area", 0)):
            r.append("size")
        if th.get("min_conf") and c is not None and c < th["min_conf"]:
            r.append("conf")
        out.append("+".join(r))
    return out


def decisions(f, th, overrides=None):
    """Danh sách True/False (giữ/bỏ) cho từng box của frame; overrides {chỉ số box: 'keep'|'drop'} thắng ngưỡng."""
    ov = overrides or {}
    out = []
    for i, why in enumerate(reasons(f, th)):
        o = ov.get(str(i))
        out.append(o == "keep" if o in ("keep", "drop") else not why)
    return out


def conf_histogram(frames):
    labels = [f"<{CONF_EDGES[0]}"] + [f"{a}-{b}" for a, b in zip(CONF_EDGES, CONF_EDGES[1:])] + [f"≥{CONF_EDGES[-1]}"] + ["?"]
    counts = [0] * len(labels)
    for f in frames:
        for c in f["conf"]:
            counts[-1 if c is None else sum(c >= e for e in CONF_EDGES)] += 1
    return [{"label": l, "n": n} for l, n in zip(labels, counts)]


def histogram(frames):
    labels = [f"<{HIST_EDGES[0]}"] + [f"{a}-{b}" for a, b in zip(HIST_EDGES, HIST_EDGES[1:])] + [f"≥{HIST_EDGES[-1]}"]
    counts = [0] * len(labels)
    for f in frames:
        for b in f["boxes"]:
            w = box_px(f, b)[0]
            counts[sum(w >= e for e in HIST_EDGES)] += 1
    return [{"label": l, "n": n} for l, n in zip(labels, counts)]


def dest_for(ds, dest_root):
    """Giữ nguyên cấu trúc thư mục như output/ (<video>/dataset_<user>/) bên trong thư mục đích do người dùng chọn."""
    ds = Path(ds).resolve()
    root = OUTPUT_DIR.resolve()
    rel = ds.relative_to(root) if ds.is_relative_to(root) else Path(ds.parent.name) / ds.name
    return Path(dest_root).expanduser().resolve() / rel


def filter_dataset(ds, min_w=0, min_h=0, min_area=0, min_conf=0, keep_empty=False, dry_run=False, out=None, overrides=None):
    """Trả về thống kê; ghi dataset đã lọc (ảnh được sao chép) vào out (mặc định <ds>_filtered) trừ khi dry_run. overrides: {sample_id: {chỉ số box: 'keep'|'drop'}}."""
    ds = Path(ds)
    out = Path(out) if out else ds.with_name(ds.name + SUFFIX)
    if same_dir(out, ds):       # trước mọi thao tác xóa/ghi, kẻo ghi đè chính dataset nguồn
        raise ValueError("Thư mục đích trùng thư mục nguồn.")
    th = {"min_w": min_w, "min_h": min_h, "min_area": min_area, "min_conf": min_conf}
    index = {r["sample_id"]: r for r in read_csv(ds / "dataset_index.csv")}
    stats = {"dataset": str(ds), "out": str(out), "frames_in": 0, "frames_out": 0, "frames_dropped": 0,
             "boxes_in": 0, "boxes_out": 0, "boxes_removed": 0}
    if not dry_run:
        for sub in ("images", "labels"):
            if (out / sub).exists():
                shutil.rmtree(out / sub)      # ghi lại đúng kết quả của ngưỡng hiện tại, không để sót lần chạy trước
            (out / sub).mkdir(parents=True, exist_ok=True)
    rows = []
    for f in load_dataset(ds, fresh=True):
        keep = decisions(f, th, (overrides or {}).get(f["sid"]))
        kept = [ln for ln, k in zip(f["lines"], keep) if k]
        total = len(f["lines"])
        stats["frames_in"] += 1
        stats["boxes_in"] += total
        if not kept and not keep_empty:
            stats["frames_dropped"] += 1
            stats["boxes_removed"] += total
            continue
        stats["frames_out"] += 1
        stats["boxes_out"] += len(kept)
        stats["boxes_removed"] += total - len(kept)
        if dry_run:
            continue
        img = f["img"]
        (out / "labels" / f"{f['sid']}.txt").write_text("".join(k + "\n" for k in kept), encoding="utf-8")
        dst = out / "images" / img.name
        shutil.copy2(img, dst)      # sao chép thật: thư mục đích do người dùng chọn, có thể ở ổ khác hoặc đem đi nơi khác
        base = index.get(f["sid"], {})
        rows.append({"sample_id": f["sid"], "image": f"images/{img.name}", "label": f"labels/{f['sid']}.txt",
                     "split_source": base.get("split_source", ""), "camera": base.get("camera", ""),
                     "exclude_from_test": base.get("exclude_from_test", 0), "n_boxes": len(kept)})
    if not dry_run:
        write_csv(out / "dataset_index.csv", rows, INDEX_COLUMNS)
        (out / "data.yaml").write_text("train: images\nval: images\nnames:\n  0: plate\n", encoding="utf-8")
    return stats


def run(roots=None, dest=None, **kw):
    dss = find_datasets(roots or [OUTPUT_DIR])
    return [filter_dataset(d, out=dest_for(d, dest) if dest else None, **kw) for d in dss]


def thumb_bytes(path, width=800):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError("Không đọc được ảnh.")
    h, w = img.shape[:2]
    if w > width:
        img = cv2.resize(img, (width, max(1, int(h * width / w))), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


def frames_page(ds, th, only="small", page=0, size=24, fresh=False):
    """Một trang frame kèm box (toạ độ chuẩn hóa x1,y1,x2,y2), confidence và lý do bị bỏ theo ngưỡng; tổng hợp cho cả dataset."""
    frames = load_dataset(ds, fresh=fresh)
    rows, n_boxes, n_drop, n_noconf = [], 0, 0, 0
    for f in frames:
        why = reasons(f, th)
        n_boxes += len(why)
        n_drop += sum(1 for w in why if w)
        n_noconf += sum(1 for c in f["conf"] if c is None)
        if only == "small" and not any(why):
            continue
        rows.append((f, why))
    items = []
    for f, why in rows[page * size:(page + 1) * size]:
        items.append({"sid": f["sid"], "w": f["w"], "h": f["h"], "boxes": [
            {"x1": b[0] - b[2] / 2, "y1": b[1] - b[3] / 2, "x2": b[0] + b[2] / 2, "y2": b[1] + b[3] / 2,
             "w": round(b[2] * f["w"], 1), "h": round(b[3] * f["h"], 1), "conf": None if c is None else round(c, 3),
             "drop": bool(y), "why": y} for b, c, y in zip(f["boxes"], f["conf"], why)]})
    return {"frames_total": len(frames), "boxes_total": n_boxes, "boxes_drop": n_drop, "boxes_noconf": n_noconf,
            "frames_listed": len(rows), "page": page, "size": size, "hist": histogram(frames), "conf_hist": conf_histogram(frames), "items": items}


def write_train_yaml(dest):
    """data.yaml ở gốc thư mục đích trỏ tới mọi dataset (<video>/dataset_<user>/images) trong đó, để train YOLO một lần bằng `data=<đích>/data.yaml`.

    Ultralytics suy ra thư mục nhãn bằng cách thay /images/ thành /labels/ nên cấu trúc images/ + labels/ cạnh nhau là đủ.
    """
    dest = Path(dest).expanduser().resolve()
    dirs = [d / "images" for d in list_datasets(dest)]
    lines = ["train:"] + [f"  - {json.dumps(str(d), ensure_ascii=False)}" for d in dirs]
    lines += ["val:"] + [f"  - {json.dumps(str(d), ensure_ascii=False)}" for d in dirs]
    lines += ["names:", "  0: plate", ""]
    # val trùng train để YOLO chạy được; thay bằng tập val thật khi đã chia
    (dest / "data.yaml").write_text("\n".join(lines), encoding="utf-8")
    return {"yaml": str(dest / "data.yaml"), "datasets": len(dirs)}


def overwrite_dataset(ds, **kw):
    """Lọc và thay thẳng thư mục dataset trong output/: ghi ra thư mục tạm cạnh nó rồi đổi chỗ, nên lỗi giữa chừng không làm hỏng bản cũ."""
    ds = Path(ds)
    tmp = ds.with_name(ds.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    stats = filter_dataset(ds, out=tmp, **kw)
    shutil.rmtree(ds)
    tmp.rename(ds)
    _CACHE.pop(str(ds), None)      # frame/box đã nạp của dataset này không còn đúng
    stats["out"] = str(ds)
    return stats


def edit_frame(ds, sid, boxes):
    """Ghi lại nhãn một frame trong dataset (boxes: [[x1,y1,x2,y2]] pixel ảnh gốc). Nhãn cũ được giữ một lần ở <ds>/labels_orig/."""
    ds = Path(ds)
    f = next((f for f in load_dataset(ds, fresh=True) if f["sid"] == sid), None)
    if f is None:
        raise ValueError("Không thấy frame trong dataset.")
    w, h = f["w"], f["h"]
    lines = []
    for b in boxes:
        x1, y1, x2, y2 = (float(v) for v in b)
        x1, x2 = sorted((min(max(x1, 0), w), min(max(x2, 0), w)))
        y1, y2 = sorted((min(max(y1, 0), h), min(max(y2, 0), h)))
        if x2 - x1 < 2 or y2 - y1 < 2:
            raise ValueError("Có box nhỏ hơn 2 px.")
        lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    lab = ds / "labels" / f"{sid}.txt"
    bak = ds / "labels_orig" / f"{sid}.txt"
    if not bak.exists():
        bak.parent.mkdir(exist_ok=True)
        shutil.copy2(lab, bak)
    lab.write_text("".join(ln + "\n" for ln in lines), encoding="utf-8")
    rows = read_csv(ds / "dataset_index.csv")
    for r in rows:
        if r["sample_id"] == sid:
            r["n_boxes"] = len(lines)
    write_csv(ds / "dataset_index.csv", rows, INDEX_COLUMNS)
    _CACHE.pop(str(ds), None)
    return {"sid": sid, "boxes": len(lines)}


DUP_IOU = 0.999      # "trùng 100%": hai box trong cùng frame chồng khít nhau (sai khác chỉ do làm tròn nhãn)


def dedupe_dataset(ds):
    """Bỏ box trùng 100% trong từng frame, ghi đè labels/ tại chỗ (nhãn cũ giữ một lần ở labels_orig/). Giữ box có confidence cao hơn, hoặc box đứng trước."""
    ds = Path(ds)
    stats = {"dataset": str(ds), "frames": 0, "frames_changed": 0, "boxes_in": 0, "boxes_removed": 0}
    rows = read_csv(ds / "dataset_index.csv")
    by = {r["sample_id"]: r for r in rows}
    for f in load_dataset(ds, fresh=True):
        stats["frames"] += 1
        stats["boxes_in"] += len(f["lines"])
        px = [(b[0] * f["w"] - b[2] * f["w"] / 2, b[1] * f["h"] - b[3] * f["h"] / 2,
               b[0] * f["w"] + b[2] * f["w"] / 2, b[1] * f["h"] + b[3] * f["h"] / 2) for b in f["boxes"]]
        order = sorted(range(len(px)), key=lambda i: -(f["conf"][i] if f["conf"][i] is not None else -1))      # box có conf cao được xét trước
        kept = []
        for i in order:
            if not any(iou(px[i], px[j]) >= DUP_IOU for j in kept):
                kept.append(i)
        if len(kept) == len(px):
            continue
        kept.sort()
        lab = ds / "labels" / f"{f['sid']}.txt"
        bak = ds / "labels_orig" / f"{f['sid']}.txt"
        if not bak.exists():
            bak.parent.mkdir(exist_ok=True)
            shutil.copy2(lab, bak)
        lab.write_text("".join(f["lines"][i] + "\n" for i in kept), encoding="utf-8")
        if f["sid"] in by:
            by[f["sid"]]["n_boxes"] = len(kept)
        stats["frames_changed"] += 1
        stats["boxes_removed"] += len(px) - len(kept)
    if stats["frames_changed"]:
        write_csv(ds / "dataset_index.csv", rows, INDEX_COLUMNS)
    _CACHE.pop(str(ds), None)
    return stats
