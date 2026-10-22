"""Dedup 1 pool ảnh+label YOLO (class plate=0, box 5 cột) đã được gộp sẵn từ
nhiều dataset khác nguồn -- loại ảnh trùng/gần trùng bằng phash, mỗi nhóm giữ
1 ảnh đại diện (file lớn nhất). Input đã chuẩn hoá từ trước (merge + OBB->box
không còn là việc ở đây). Không chia train/val/test -- xem lpr.split."""
import shutil
from pathlib import Path

from lpr.dedup import phash_groups


def dedup_pool(raw_images_dir, raw_labels_dir, out_images_dir, out_labels_dir, thr_bits=4):
    for out_dir in (out_images_dir, out_labels_dir):   # xoá kết quả lần chạy trước, tránh file rác
        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(raw_images_dir.iterdir())
    groups = phash_groups([str(f) for f in files], thr_bits=thr_bits)

    group_rows = []
    n_duplicates_removed = 0
    for gid, members in groups.items():
        members = [Path(m) for m in members]
        rep = max(members, key=lambda p: (p.stat().st_size, p.name))
        shutil.copyfile(rep, out_images_dir / rep.name)
        lbl_src = raw_labels_dir / f"{rep.stem}.txt"
        if lbl_src.is_file():
            shutil.copyfile(lbl_src, out_labels_dir / lbl_src.name)

        n_duplicates_removed += len(members) - 1
        for m in members:
            group_rows.append((gid, m.name, m == rep))

    return {
        "n_before": len(files),
        "n_groups": len(groups),
        "n_duplicates_removed": n_duplicates_removed,
    }, group_rows
