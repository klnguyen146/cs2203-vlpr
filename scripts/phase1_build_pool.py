"""Dedup 1 pool ảnh+label YOLO (class plate=0, box 5 cột) đã được gộp sẵn từ
nhiều dataset khác nguồn -- loại ảnh trùng/gần trùng bằng phash, mỗi nhóm giữ
1 ảnh đại diện (file lớn nhất). Input đã chuẩn hoá từ trước (merge + OBB->box
không còn là việc của script này). Không chia train/val/test -- xem lpr.split.split_groups.

Chạy: python scripts/phase1_build_pool.py --raw-root <folder gộp> [--out data/phase1_pool]
"""
import argparse
import csv
import json
from pathlib import Path

from lpr.config import RAW_PHASE1_DIR
from lpr.pool import dedup_pool


def update_dataset_audit_doc(doc_path, dedup_stats):
    text = doc_path.read_text(encoding="utf-8")
    marker = "## Deduplication"
    head, _, _ = text.partition(marker)
    body = (
        f"{marker}\n\n"
        f"Số ảnh trước / sau khi dedup: {dedup_stats['n_before']} / {dedup_stats['n_groups']} "
        f"(loại {dedup_stats['n_duplicates_removed']} ảnh trùng/gần trùng, phash hamming <= 4 bit).\n"
    )
    doc_path.write_text(head + body, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root", default=RAW_PHASE1_DIR, help="folder ảnh+label đã gộp sẵn (images/, labels/)")
    ap.add_argument("--out", default="data/phase1_dataset_raw", help="thư mục output (images/, labels/)")
    ap.add_argument("--thr-bits", type=int, default=4, help="ngưỡng Hamming distance coi là trùng")
    args = ap.parse_args()

    raw_root = Path(args.raw_root)
    if not raw_root.is_dir():
        raise SystemExit(f"Không thấy {raw_root} -- kiểm tra lại --raw-root hoặc env LPR_RAW_PHASE1")

    out_dir = Path(args.out)
    repo_root = Path(__file__).resolve().parents[1]
    if not out_dir.is_absolute():
        out_dir = repo_root / out_dir

    dedup_stats, group_rows = dedup_pool(
        raw_root / "images", raw_root / "labels",
        out_dir / "images", out_dir / "labels", thr_bits=args.thr_bits,
    )
    print(f"Trước dedup: {dedup_stats['n_before']} ảnh | "
          f"Sau dedup: {dedup_stats['n_groups']} ảnh "
          f"(loại {dedup_stats['n_duplicates_removed']} ảnh trùng/gần trùng)")

    (out_dir / "report.json").write_text(json.dumps(dedup_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out_dir / "duplicate_groups.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group_id", "file", "is_representative"])
        w.writerows(group_rows)

    doc_path = repo_root / "docs" / "dataset_audit.md"
    update_dataset_audit_doc(doc_path, dedup_stats)
    print(f"Đã ghi {out_dir / 'report.json'}, {out_dir / 'duplicate_groups.csv'}, và cập nhật {doc_path}")
    print("Bước tiếp theo: gọi lpr.split.split_groups trên pool này để chia train/val/test.")


if __name__ == "__main__":
    main()
