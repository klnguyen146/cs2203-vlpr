"""Dựng dataset Stage 1 V2 từ các thư mục nguồn đã duyệt toàn frame (không lọc box theo kích thước).

Chạy: PYTHONPATH=src python scripts/build_stage1_dataset.py --source <dir> [--source <dir> ...] --test-source <dir> --out data/stage1_v2
"""
import argparse
import json
from pathlib import Path

from lpr import stage1_dataset as sd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", action="append", required=True, help="thư mục nguồn (images/+labels/ hoặc frames/+gt_labels/), lặp lại được")
    ap.add_argument("--test-source", action="append", default=[], help="tên thư mục nguồn cố định vào test (GT độc lập)")
    ap.add_argument("--val-source", action="append", default=[], help="tên thư mục nguồn cố định vào val; có cờ này thì val/test chỉ gồm các nguồn chỉ định, còn lại vào train")
    ap.add_argument("--out", help="thư mục dataset đầu ra (chưa tồn tại); bắt buộc trừ khi --dry-run")
    ap.add_argument("--version", default="v2", help="nhãn phiên bản ghi vào dataset_version.json")
    ap.add_argument("--imgsz", type=int, nargs="+", default=[960, 1280, 1920], help="cỡ letterbox để thống kê kích thước box")
    ap.add_argument("--scene-map", help="file JSON {nhóm: cảnh} để gộp các video quay cùng một cảnh")
    ap.add_argument("--seed", type=int, default=2203, help="seed tìm cách chia train/val/test")
    ap.add_argument("--dry-run", action="store_true", help="chỉ in thống kê, không ghi dataset")
    a = ap.parse_args()

    if not a.dry_run and not a.out:
        raise SystemExit("Thiếu --out (hoặc dùng --dry-run để chỉ xem thống kê)")
    names = {Path(s).name for s in a.source}
    missing = [t for t in a.test_source + a.val_source if t not in names]
    if missing:
        raise SystemExit(f"--test-source/--val-source {missing} không khớp tên thư mục nào trong --source ({sorted(names)})")
    scene_map = json.loads(Path(a.scene_map).read_text(encoding="utf-8")) if a.scene_map else None

    recs = sd.collect(a.source, scene_map)
    sd.check_records(recs)
    print(f"Thu thập: {len(recs)} ảnh, {sum(len(r['rows']) for r in recs)} box, "
          f"{sum(not r['rows'] for r in recs)} ảnh nhãn rỗng (coi là nền đã xác minh)")
    removed, suspects = sd.drop_same_plate_boxes(recs)
    print(f"Box trùng khít cùng một biển đã xoá: {removed}; frame có cặp box chồng nhiều cần xem lại: {len(suspects)}")
    recs, sizes = sd.dedup(recs)
    print(f"Sau dedup: {len(recs)} ảnh (cụm theo kích thước: {dict(sorted(sizes.items()))})")
    assign = sd.split_groups(recs, set(a.test_source), a.seed, val_sources=set(a.val_source))
    sd.check_leak(recs, assign)
    boxes = sd.box_table(recs, assign, a.imgsz)
    stats = sd.summarize(recs, assign, boxes, a.imgsz)
    if a.dry_run:
        print(json.dumps(stats, indent=1, ensure_ascii=False))
        return
    meta, stats = sd.export(recs, assign, boxes, Path(a.out), a.version, a.imgsz)
    print(json.dumps(stats, indent=1, ensure_ascii=False))
    print(f"Đã ghi {a.out} -- version={meta['dataset_version']} sha256={meta['sha256'][:12]}")


if __name__ == "__main__":
    main()
