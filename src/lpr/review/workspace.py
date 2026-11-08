"""Kết quả theo từng thư mục dữ liệu: mỗi thư mục được nạp có một thư mục riêng trong output/ (manifest, phân công, kết quả duyệt).

Số frame không cố định: đúng những frame đang có ảnh trong thư mục người dùng chọn.
"""
import hashlib
import json
import re
import time
from pathlib import Path

from .build import _find_sources, assign, build
from .schema import OUTPUT_DIR, write_json

OUTPUT = OUTPUT_DIR
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,60}$")


def _read_info(d):
    f = Path(d) / "workspace.json"
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    except (OSError, ValueError):
        return {}


def _count_rows(path):
    try:
        with open(path, encoding="utf-8") as f:
            return max(0, sum(1 for _ in f) - 1)
    except OSError:
        return 0


def list_workspaces(user):
    out = []
    if OUTPUT.exists():
        for d in sorted(OUTPUT.iterdir()):
            if d.is_dir() and (d / "manifest.csv").exists():
                info = _read_info(d)
                out.append({"name": d.name, "frames": _count_rows(d / "manifest.csv"), "stage2": info.get("stage2", ""),
                            "created": info.get("created", ""), "per_camera": info.get("per_camera"),
                            "people": info.get("people"), "reviewed": _count_rows(d / f"review_{user}.csv")})
    return out


def count_frames(root):
    """Số video (có done.json), frame có biển trong plates.json và số frame đã có ảnh trong frames/."""
    found = _find_sources([root])
    in_json = with_image = 0
    for _, (p, _) in found.items():
        for name, f in json.loads(p.read_text(encoding="utf-8")).get("frames", {}).items():
            if f.get("plates"):
                in_json += 1
                with_image += (p.parent / "frames" / name).exists()
    return {"videos": len(found), "in_json": in_json, "with_image": with_image}


def from_folder(folder, user, log):
    """Nạp một thư mục (thư mục video, thư mục signature hoặc thư mục gốc Stage 2): lấy đúng các frame đã có ảnh trong
    frames/ (cùng cấp plates.json, done.json, plate_crops). Không lấy mẫu, không giới hạn số frame.

    Nạp lại cùng thư mục thì giữ nguyên kết quả đã duyệt: ID frame ổn định, chỉ thêm frame mới có ảnh.
    """
    root = Path(folder).expanduser()
    if not root.is_dir():
        raise ValueError(f"Không thấy thư mục: {root}")
    base = re.sub(r"[^A-Za-z0-9_.-]+", "_", root.resolve().name).strip("_")[:50] or "du_lieu"
    name = f"{base}-{hashlib.md5(str(root.resolve()).encode()).hexdigest()[:6]}"     # hai thư mục khác nơi trùng tên không dùng chung kết quả
    dest = OUTPUT / name
    if (dest / "manifest.csv").exists() and not (dest / "workspace.json").exists():
        raise ValueError(f"Đã có kết quả duyệt '{name}' dựng bằng dòng lệnh trùng tên; đổi tên thư mục dữ liệu rồi nạp lại.")
    log("Đang đọc plates.json...")
    cnt = count_frames(root)
    if not cnt["videos"]:
        raise ValueError("Không thấy video hợp lệ: cần thư mục có plates.json kèm done.json (thư mục video, signature hoặc gốc Stage 2).")
    if not cnt["with_image"]:
        raise ValueError(f"Thư mục có {cnt['in_json']} frame trong plates.json nhưng chưa có ảnh nào trong frames/.")
    purged = set(_read_info(dest).get("purged", []))     # video đã dọn ảnh gốc: vẫn giữ trong bộ dữ liệu
    manifest = build(dest, [root], per_camera=None, only_existing=True, keep_videos=purged)
    assign(dest, [user], calibration=0)
    write_json(dest / "workspace.json", {"stage2": str(root.resolve()), "mode": "existing_frames", "people": 1, "frames": len(manifest),
                                         "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "purged": sorted(purged)})
    log(f"Đã nạp {len(manifest)} frame có ảnh từ {cnt['videos']} video.")
    return {"name": name, "path": str(dest), "frames": len(manifest), "videos": cnt["videos"],
            "skipped_no_image": cnt["in_json"] - cnt["with_image"]}
