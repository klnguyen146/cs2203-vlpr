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


def remember(user, name):
    """Ghi thư mục kết quả người duyệt đang làm, để lần khởi động sau tự mở lại."""
    try:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        write_json(OUTPUT / f"last_{user}.json", {"name": name, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
    except OSError:
        pass


def resume_target(user):
    """(đường dẫn thư mục kết quả cần mở lại, ghi chú). Ưu tiên thư mục mở lần cuối; chưa có ghi nhận thì lấy thư mục có
    kết quả duyệt của `user` sửa gần nhất. Bỏ qua (kèm ghi chú) nếu thư mục ảnh đã nhớ không còn trên máy này."""
    if not OUTPUT.exists():
        return None, ""
    name = None
    try:
        name = json.loads((OUTPUT / f"last_{user}.json").read_text(encoding="utf-8")).get("name")
    except (OSError, ValueError):
        pass
    if not (name and (OUTPUT / name / "manifest.csv").exists()):
        best = 0.0
        for d in OUTPUT.iterdir():
            f = d / f"review_{user}.csv"
            if (d / "manifest.csv").exists() and f.exists() and _count_rows(f) > 0 and f.stat().st_mtime > best:
                name, best = d.name, f.stat().st_mtime
    if not name:
        return None, ""
    d = OUTPUT / name
    info = _read_info(d)
    if not info:        # bộ dựng bằng dòng lệnh: cần --work và --images-root, không tự mở
        return None, ""
    if info.get("stage2") and not Path(info["stage2"]).is_dir():
        return None, f"Không tự mở lại '{name}': thư mục ảnh {info['stage2']} không còn trên máy này. Nạp lại ở tab Dữ liệu."
    return d, ""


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

    Thư mục chứa nhiều video (gốc Stage 2, tải nhiều thư mục từ Drive) được tách: mỗi video một thư mục kết quả riêng đặt theo tên video,
    nên kết quả từng video độc lập và không bị trộn vào một bộ lớn. Nạp lại thì giữ nguyên kết quả đã duyệt.
    """
    root = Path(folder).expanduser()
    if root.is_dir():
        vids = sorted({src[0].parent.parent for src in _find_sources([root]).values()})
        vids = [v for v in vids if v.parent == root]
        if len(vids) > 1:
            return _split(root, vids, user, log)
    return _from_one(root, user, log)


def _split(root, vids, user, log):
    done, skipped = [], 0
    for i, v in enumerate(vids, 1):
        log(f"[{i}/{len(vids)}] {v.name}")
        try:
            done.append(_from_one(v, user, lambda m: None))
        except ValueError as e:      # video chưa có ảnh nào trong frames/: bỏ qua, không dừng cả lô
            skipped += 1
            log(f"  bỏ qua: {e}")
    if not done:
        raise ValueError("Không video nào có ảnh trong frames/ để nạp.")
    first = next((d for d in done if not _count_rows(OUTPUT / d["name"] / f"review_{user}.csv")), done[0])     # mở video chưa duyệt đầu tiên
    log(f"Đã nạp {len(done)} video thành {len(done)} thư mục kết quả riêng ({sum(d['frames'] for d in done)} frame).")
    return {**first, "frames": sum(d["frames"] for d in done), "videos": len(done), "skipped_no_image": skipped,
            "workspaces": [d["name"] for d in done]}


def _from_one(root, user, log):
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
    prev = _read_info(dest)
    purged = set(prev.get("purged", []))     # video đã dọn ảnh gốc: vẫn giữ trong bộ dữ liệu
    manifest = build(dest, [root], per_camera=None, only_existing=True, keep_videos=purged)
    assign(dest, [user], calibration=0)
    write_json(dest / "workspace.json", {"stage2": str(root.resolve()), "mode": "existing_frames", "people": 1, "frames": len(manifest),
                                         "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "purged": sorted(purged),
                                         **({"exact_dups": prev["exact_dups"]} if prev.get("exact_dups") else {})})
    log(f"Đã nạp {len(manifest)} frame có ảnh từ {cnt['videos']} video.")
    return {"name": name, "path": str(dest), "frames": len(manifest), "videos": cnt["videos"],
            "skipped_no_image": cnt["in_json"] - cnt["with_image"]}
