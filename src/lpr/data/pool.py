"""Dedup pool ảnh+label YOLO đã gộp sẵn: mỗi nhóm trùng giữ 1 ảnh (file lớn nhất)."""
import shutil
from pathlib import Path

from lpr.data.dedup import phash_groups


def dedup_pool(raw_images_dir, raw_labels_dir, out_images_dir, out_labels_dir, thr_bits=4):
    for out_dir in (out_images_dir, out_labels_dir):   # xoá kết quả lần chạy trước, tránh file rác
        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(raw_images_dir.iterdir())
    groups, unreadable = phash_groups([str(f) for f in files], thr_bits=thr_bits)

    group_rows = []
    for gid, members in groups.items():
        members = [Path(m) for m in members]
        rep = max(members, key=lambda p: (p.stat().st_size, p.name))
        shutil.copyfile(rep, out_images_dir / rep.name)
        lbl_src = raw_labels_dir / f"{rep.stem}.txt"
        if lbl_src.is_file():
            shutil.copyfile(lbl_src, out_labels_dir / lbl_src.name)
        group_rows += [(gid, m.name, m == rep) for m in members]

    stats = {
        "n_before": len(files),
        "n_unreadable": len(unreadable),                       # bỏ qua, không vào pool
        "n_after": len(groups),
        "n_duplicates_removed": len(files) - len(unreadable) - len(groups),
    }
    return stats, group_rows


def format_stats(stats):
    return (
        f"Trước dedup: {stats['n_before']} ảnh | Sau dedup: {stats['n_after']} ảnh "
        f"(loại {stats['n_duplicates_removed']} trùng/gần trùng, {stats['n_unreadable']} không đọc được)"
    )
