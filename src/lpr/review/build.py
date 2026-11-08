"""Bước 1: dựng manifest từ plates.json, chọn mẫu, phân công hai người.

Layout Stage 2 trên Drive: <root>/<video_id>/<signature>/{frames/, plate_crops/, done.json, plates.json}
plates.json: {"frames": {"<file>.jpg": {"frame_index", "width", "height",
              "plates": [{"bbox": [x1,y1,x2,y2], "conf", "quality", "crop_file", "plate_id", "vehicle_index"}]}}}
Không có bbox xe trong plates.json (nằm ở progress.json); nếu frame có khóa "vehicles" thì công cụ dùng, không thì
chế độ frame không cảnh báo xe thiếu biển. Camera suy ra từ tiền tố tên video (CAMERA_FROM_NAME).
"""
import hashlib
import json
import random
from pathlib import Path

import cv2
import numpy as np

from .schema import read_csv, sample_id, sha256, write_csv, write_json

MANIFEST_COLUMNS = ["sample_id", "video_id", "frame_index", "frame_file", "camera", "image_path", "rel_path", "width", "height",
                    "sample_source", "split_source", "quality", "n_plates", "blind", "source_json"]
ASSIGN_COLUMNS = ["sample_id", "camera", "owner", "role", "split_source"]


def CAMERA_FROM_NAME(video_id):
    return video_id.split("_")[0]       # "17h30_4_9_22_fac9.." -> "17h30"; giả định, sửa nếu camera nằm chỗ khác


def load_plates_json(path):
    path = Path(path)
    d = json.loads(path.read_text(encoding="utf-8"))
    video_id = path.parent.parent.name
    frames = [{"frame_file": name, **f, "image_path": str((path.parent / "frames" / name).resolve())}
              for name, f in d["frames"].items()]
    return {"video_id": video_id, "camera": CAMERA_FROM_NAME(video_id)}, frames


def _bucket(key, n=100):
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % n


def _split_of(video_id, pool):
    b = _bucket(video_id)          # chia theo video để không rò rỉ giữa train/val/test
    if pool:
        return "val" if b < 50 else "test"
    return "train" if b < 80 else "val" if b < 90 else "test"


def _find_sources(dirs):
    """Mỗi video_id giữ plates.json mới nhất (nhiều signature). Trả về {video_id: (path, root)}."""
    best = {}
    for d in dirs:
        for p in Path(d).rglob("plates.json"):
            if not (p.parent / "done.json").exists():      # chỉ lấy video Stage 2 đã chạy xong
                continue
            vid = p.parent.parent.name
            if vid not in best or p.stat().st_mtime > best[vid][0].stat().st_mtime:
                best[vid] = (p, Path(d))
    return best


def build(out, sources, pools=(), per_camera=200, blind_dir=None, blind_per_camera=40, seed=0, only_existing=False, keep_videos=()):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    manifest, dets, hashes, needed = [], {}, {}, []

    for label, dirs in (("train_selected", sources), ("stage1_pool", pools)):
        by_cam = {}
        for vid, (p, root) in sorted(_find_sources(dirs).items()):
            d, frames = load_plates_json(p)
            hashes[str(p.resolve().relative_to(root.resolve()))] = sha256(p)
            for f in frames:
                if f.get("plates") and (not only_existing or vid in keep_videos or Path(f["image_path"]).exists()):     # only_existing: chỉ frame đã có ảnh
                    by_cam.setdefault(d["camera"], []).append((vid, p, root, f))
        for cam, items in sorted(by_cam.items()):
            # chọn ngẫu nhiên, không dựa vào quality (mục 8.5)
            chosen = items if per_camera is None else rng.sample(items, min(per_camera, len(items)))   # None: lấy tất cả
            for vid, p, root, f in chosen:
                sid = sample_id(vid, f["frame_index"])
                q = [x.get("quality") for x in f["plates"] if x.get("quality") is not None]
                manifest.append({"sample_id": sid, "video_id": vid, "frame_index": f["frame_index"], "frame_file": f["frame_file"], "camera": cam,
                                 "image_path": f["image_path"], "rel_path": str(Path(f["image_path"]).relative_to(root.resolve())), "width": f["width"], "height": f["height"],
                                 "sample_source": label, "split_source": _split_of(vid, label == "stage1_pool"),
                                 "quality": round(sum(q) / len(q), 3) if q else "", "n_plates": len(f["plates"]),
                                 "blind": 0, "source_json": str(p.resolve().relative_to(root.resolve()))})
                dets[sid] = {"vehicles": f.get("vehicles", []), "plates": f["plates"]}
                needed.append(str(Path(f["image_path"]).relative_to(root.resolve())))

    if blind_dir:   # tập không thiên lệch: ảnh lấy đều theo thời gian, không pre-annotation
        for cam_dir in sorted(x for x in Path(blind_dir).iterdir() if x.is_dir()):
            imgs = sorted(p for p in cam_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
            if not imgs:
                continue
            pick = np.linspace(0, len(imgs) - 1, min(blind_per_camera, len(imgs))).round().astype(int)
            vid = f"raw_{cam_dir.name}"
            for i in sorted(set(pick)):
                img = cv2.imdecode(np.fromfile(str(imgs[i]), np.uint8), cv2.IMREAD_COLOR)
                h, w = img.shape[:2]
                sid = sample_id(vid, i)
                manifest.append({"sample_id": sid, "video_id": vid, "frame_index": i, "frame_file": imgs[i].name, "camera": cam_dir.name,
                                 "image_path": str(imgs[i].resolve()), "rel_path": f"_blind/{cam_dir.name}/{imgs[i].name}", "width": w, "height": h,
                                 "sample_source": "raw_video", "split_source": "unbiased", "quality": "",
                                 "n_plates": 0, "blind": 1, "source_json": ""})
                dets[sid] = {"vehicles": [], "plates": []}

    if not any(r["sample_id"] and not int(r["blind"]) for r in manifest):
        raise SystemExit("Không chọn được frame nào từ --source (cần <video>/<signature>/plates.json kèm done.json cạnh nó).")
    manifest.sort(key=lambda r: r["sample_id"])
    write_csv(out / "manifest.csv", manifest, MANIFEST_COLUMNS)
    write_json(out / "detections.json", dets)
    write_json(out / "source_hashes.json", hashes)
    # đường dẫn tương đối so với thư mục gốc Stage 2, dùng cho rclone --files-from
    (out / "needed.txt").write_text("\n".join(sorted(needed)) + "\n", encoding="utf-8")
    return manifest


def assign(out, users=("A", "B"), cross_train=0.15, calibration=50, seed=0):
    out = Path(out)
    manifest = read_csv(out / "manifest.csv")
    rng = random.Random(seed)
    users = list(users)

    calib = {r["sample_id"] for r in rng.sample([r for r in manifest if not int(r["blind"])],
                                               min(calibration, len(manifest)))}
    # chia theo video, cân tải theo số biển dự đoán; video lớn trước
    load = {u: 0 for u in users}
    video_owner, videos = {}, {}
    for r in manifest:
        if r["sample_id"] not in calib and not int(r["blind"]):
            v = videos.setdefault(r["video_id"], [0, r["camera"]])
            v[0] += int(r["n_plates"])
    for vid, (n, _) in sorted(videos.items(), key=lambda kv: (-kv[1][0], _bucket(kv[0]))):
        u = min(users, key=lambda x: (load[x], _bucket(vid + x)))
        video_owner[vid], load[u] = u, load[u] + n

    rows, blind_i = [], 0
    for r in manifest:
        sid, base = r["sample_id"], {"camera": r["camera"], "split_source": r["split_source"]}
        if sid in calib:
            rows += [{"sample_id": sid, "owner": u, "role": "calibration", **base} for u in users]
            continue
        if int(r["blind"]):
            owner, blind_i = users[blind_i % len(users)], blind_i + 1
        else:
            owner = video_owner[r["video_id"]]
        rows.append({"sample_id": sid, "owner": owner, "role": "primary", **base})
        other = [u for u in users if u != owner]
        cross = r["split_source"] in ("val", "test") or _bucket(sid) < cross_train * 100
        if other and cross and not int(r["blind"]):
            rows.append({"sample_id": sid, "owner": other[0], "role": "cross", **base})
    write_csv(out / "assignments.csv", rows, ASSIGN_COLUMNS)
    return rows
