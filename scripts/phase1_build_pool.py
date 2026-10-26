"""Dedup folder ảnh+label đã gộp sẵn, ghi report + cập nhật docs/dataset_audit.md.

Chạy: python scripts/phase1_build_pool.py [--raw-root <folder>] [--out data/phase1_dataset_sample/staging]
"""
import argparse
import csv
import json
from pathlib import Path

from lpr.data.paths import RAW_PHASE1_DIR, REPO_ROOT
from lpr.data.pool import dedup_pool, format_stats


def update_dataset_audit_doc(doc_path, stats):
    marker = "## Deduplication"
    head = doc_path.read_text(encoding="utf-8").partition(marker)[0]
    doc_path.write_text(f"{head}{marker}\n\n{format_stats(stats)}; phash hamming <= 4 bit.\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root", type=Path, default=RAW_PHASE1_DIR, help="folder ảnh+label đã gộp sẵn (images/, labels/)")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "phase1_dataset_sample" / "staging")
    ap.add_argument("--thr-bits", type=int, default=4, help="ngưỡng Hamming distance coi là trùng")
    args = ap.parse_args()

    if not args.raw_root.is_dir():
        raise SystemExit(f"Không thấy {args.raw_root} -- kiểm tra --raw-root hoặc env LPR_RAW_PHASE1")

    out = args.out
    stats, group_rows = dedup_pool(
        args.raw_root / "images", args.raw_root / "labels",
        out / "images", out / "labels", thr_bits=args.thr_bits,
    )
    print(format_stats(stats))

    (out / "report.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out / "duplicate_groups.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group_id", "file", "is_representative"])
        w.writerows(group_rows)

    update_dataset_audit_doc(REPO_ROOT / "docs" / "dataset_audit.md", stats)
    print(f"Đã ghi report.json, duplicate_groups.csv vào {out} và cập nhật docs/dataset_audit.md")


if __name__ == "__main__":
    main()
