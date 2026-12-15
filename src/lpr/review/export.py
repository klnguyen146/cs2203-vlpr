"""Xuất dataset YOLO (images/ + labels/ + data.yaml + dataset_index.csv) từ quyết định duyệt; dùng chung cho nút Lưu và merge.

Hiện gộp chung một tập (không chia train/val/test). Thông tin để chia sau (split_source, camera, cờ
exclude_from_test) nằm trong dataset_index.csv.
"""
import os
import shutil
from pathlib import Path

from .schema import write_csv

INDEX_COLUMNS = ["sample_id", "image", "label", "split_source", "camera", "exclude_from_test", "n_boxes"]


def frame_outcome(i, explicit_only=False):
    """'' nếu frame được đưa vào tập, ngược lại là lý do loại."""
    if i["frame"] == "rejected":
        return "rejected"
    if i["unres"]:
        return "unresolved"
    if i["frame"] == "needs_fix" or i["fix"]:
        return "needs_fix"
    if explicit_only and i["frame"] != "approved":
        return "auto_only"
    if not i["kept"]:
        return "no_plates_left"
    return ""


def exclude_from_test(i):
    """Frame nhãn mơ hồ hoặc nhiều biển quá nhỏ: không nên dùng làm test khi chia tập sau này."""
    small_heavy = i["veh_reasons"] > 0 and i["small"] / i["veh_reasons"] >= 0.5
    return bool(i["ambiguous"] or small_heavy)


def yolo_lines(boxes, w, h):
    lines = []
    for b in boxes:
        x1, y1, x2, y2 = max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3])
        lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return "\n".join(lines) + "\n"


def _place(src, dst):
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)           # hardlink: không tốn thêm dung lượng
    except OSError:
        shutil.copy2(src, dst)


def export_dataset(out, items):
    """items: [{sid, src, boxes, w, h, split_source, camera, exclude_from_test}]. Ghi đúng tập hiện tại, xóa file thừa."""
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    wanted, index, missing, n_boxes = set(), [], [], 0
    for it in items:
        src = Path(it["src"])
        img, lab = out / "images" / f"{it['sid']}{src.suffix}", out / "labels" / f"{it['sid']}.txt"
        if not src.exists():
            if img.exists() and lab.exists():     # ảnh gốc đã được dọn sau khi verify: giữ bản đã xuất, không xóa như file thừa
                wanted |= {img, lab}
                nb = sum(1 for ln in lab.read_text(encoding="utf-8").splitlines() if ln.strip())
                n_boxes += nb
                index.append({"sample_id": it["sid"], "image": f"images/{img.name}", "label": f"labels/{lab.name}",
                              "split_source": it.get("split_source", ""), "camera": it.get("camera", ""),
                              "exclude_from_test": int(bool(it.get("exclude_from_test"))), "n_boxes": nb})
            else:
                missing.append(it["sid"])
            continue
        _place(src, img)
        text = yolo_lines(it["boxes"], it["w"], it["h"])
        if not lab.exists() or lab.read_text(encoding="utf-8") != text:
            lab.write_text(text, encoding="utf-8")
        wanted |= {img, lab}
        n_boxes += len(it["boxes"])
        index.append({"sample_id": it["sid"], "image": f"images/{img.name}", "label": f"labels/{lab.name}",
                      "split_source": it.get("split_source", ""), "camera": it.get("camera", ""),
                      "exclude_from_test": int(bool(it.get("exclude_from_test"))), "n_boxes": len(it["boxes"])})
    for f in sorted(list((out / "images").rglob("*")) + list((out / "labels").rglob("*")), reverse=True):
        if f.is_file() and f not in wanted:
            f.unlink()
        elif f.is_dir() and not any(f.iterdir()):      # thư mục con trống của lần xuất cũ (train/val/test)
            f.rmdir()
    write_csv(out / "dataset_index.csv", index, INDEX_COLUMNS)
    # val trỏ cùng thư mục với train để YOLO chạy được; thay bằng tập val thật khi đã chia
    (out / "data.yaml").write_text("train: images\nval: images\nnames:\n  0: plate\n", encoding="utf-8")
    return {"path": str(out), "images": len(index), "boxes": n_boxes, "missing_images": missing}
