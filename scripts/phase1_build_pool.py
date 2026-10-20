"""Gộp 5 bộ dataset Phase 1 (plate detection) đã giải nén cục bộ thành 1 pool
ảnh+label chuẩn YOLO, rồi loại ảnh trùng bằng perceptual hash.

Thứ tự xử lý (ngược lại thứ tự gọi tên "dedup rồi normalize" cho dễ nói, nhưng
cần normalize trước để có label đi kèm khi copy vào pool, rồi mới hash):
  1. Với mỗi bộ, với mỗi ảnh có label hợp lệ: chuẩn hoá label về 1 class (plate=0),
     convert OBB -> bbox thường nếu cần (lpr.labels), copy ảnh+label vào
     <out>/raw/images,labels (hàng thô, chưa dedup, để ngoài staging/) với tên có
     prefix <tên_bộ>__ (tránh đè file trùng tên giữa các bộ, ví dụ nghiaphm20 và
     ngkhtr có nhiều file tên giống nhau).
  2. Gộp TẤT CẢ ảnh mọi split (train/val/test/valid) của mọi bộ vào chung 1 pool
     trước khi dedup -- vì ảnh trùng có thể nằm ở train bộ này, test bộ khác.
  3. Hash toàn bộ pool bằng phash (lpr.dedup), gom nhóm ảnh trùng/gần trùng.
  4. Mỗi nhóm chỉ giữ 1 ảnh đại diện (file ảnh lớn nhất trong nhóm, coi là bản
     nét nhất) + label của ảnh đó, ghi vào <out>/staging/images, <out>/staging/labels
     -- staging/ chứa các bộ ĐÃ sẵn dạng YOLO, chờ gộp/dedup chung với
     staging/VNLP_detection (xem scripts/later_vnlp_build_pool.py) trước khi dùng train
     thật.
  5. Ghi báo cáo (<out>/report.json, <out>/duplicate_groups.csv) và tự điền vào
     mục "Deduplication" của docs/dataset_audit.md.

Chạy: python scripts/phase1_build_pool.py [--raw-root ...] [--out data/phase1_pool]
Output KHÔNG chia train/val/test -- đó là việc của scripts/04_split.py, chạy
sau, trên kết quả của script này (để tránh leak giữa các tập).
"""
import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from lpr.config import RAW_PHASE1_DIR
from lpr.dedup import phash_groups
from lpr.labels import normalize_label_lines

IMG_EXTS = (".jpg", ".jpeg", ".png")

# tên bộ -> (tên thư mục trong RAW_PHASE1_DIR, split chuẩn -> tên split thật của bộ đó, format label)
DATASETS = [
    dict(name="congtuu", dir="congtuu_vietnamese-license-plate-obb",
         splits={"train": "train", "val": "valid"}, label_format="obb"),
    dict(name="nghiaphm20", dir="nghiaphm20_vietnamese-license-plate-1class",
         splits={"train": "train", "val": "val"}, label_format="box"),
    dict(name="ngkhtr", dir="ngkhtr_vietnamese-number-plate-detection-for-yolo",
         splits={"train": "train", "val": "val", "test": "test"}, label_format="box"),
    dict(name="phatphat9blht", dir="phatphat9blht_vietnamese-license-plate-yolov26",
         splits={"train": "train", "val": "valid", "test": "test"}, label_format="box"),
    dict(name="tanhphp", dir="tanhphp_vietnamese-license-plates",
         splits={"train": "train", "val": "val", "test": "test"}, label_format="box"),
    # nằm ngoài RAW_PHASE1_DIR (cùng cấp với "phase 1"), nên dir trỏ ra ngoài bằng ".."
    dict(name="baocaovan", dir="../baocaovan_number-plate-vietnamese/working/data_training",
         splits={"train": "train", "val": "val"}, label_format="box"),
    # không chia train/val/test, ảnh+label nằm chung 1 thư mục phẳng (xem find_split_dirs)
    # có lẫn biển ngoại giao/quân đội (out of scope, xem docs/scope.md) -> loại theo tên file
    dict(name="tranhaiquan", dir="tranhaiquan_yolo-plate-dataset", splits={"train": "yolo_plate_dataset"},
         label_format="box", exclude_substrings=["ngoaigiao", "quandoi"]),
]


def find_split_dirs(dataset_dir, split_aliases):
    """Mỗi bộ bố trí images/labels theo 1 trong 3 kiểu: <split>/images,<split>/labels;
    images/<split>,labels/<split>; hoặc phẳng (ảnh+label cùng 1 thư mục <split>).
    Trả về {split_chuẩn: (img_dir, lbl_dir)} chỉ với split thực sự có trên đĩa."""
    out = {}
    for std_split, real_split in split_aliases.items():
        for img_dir, lbl_dir in (
            (dataset_dir / real_split / "images", dataset_dir / real_split / "labels"),
            (dataset_dir / "images" / real_split, dataset_dir / "labels" / real_split),
            (dataset_dir / real_split, dataset_dir / real_split),
        ):
            if img_dir.is_dir():
                out[std_split] = (img_dir, lbl_dir)
                break
    return out


def iter_images(img_dir):
    return sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)


def build_raw_pool(raw_root, out_raw_images, out_raw_labels, limit_per_dataset=None):
    """Bước 1+2: chuẩn hoá label, gộp mọi split của mọi bộ vào 1 pool chung.
    limit_per_dataset: chỉ lấy N ảnh đầu mỗi bộ -- dùng để test nhanh pipeline, bỏ
    trống (None) để chạy full như bình thường.
    Trả về {tên_bộ: {"found", "no_label", "invalid_label", "kept"}}."""
    for out_dir in (out_raw_images, out_raw_labels):   # xoá kết quả lần chạy trước, tránh file rác
        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}

    for dataset in DATASETS:
        dataset_dir = raw_root / dataset["dir"]
        counts = Counter()
        if not dataset_dir.is_dir():
            print(f"[bỏ qua] không thấy {dataset_dir}")
            stats[dataset["name"]] = dict(counts)
            continue

        exclude_substrings = [s.lower() for s in dataset.get("exclude_substrings", [])]
        for img_dir, lbl_dir in find_split_dirs(dataset_dir, dataset["splits"]).values():
            images = iter_images(img_dir)
            if limit_per_dataset is not None:
                images = images[:limit_per_dataset]
            for img_path in images:
                counts["found"] += 1
                if exclude_substrings and any(s in img_path.stem.lower() for s in exclude_substrings):
                    counts["excluded_out_of_scope"] += 1
                    continue
                lbl_path = lbl_dir / f"{img_path.stem}.txt"
                if not lbl_path.is_file():
                    counts["no_label"] += 1
                    continue
                lines = normalize_label_lines(
                    lbl_path.read_text(encoding="utf-8").splitlines(), dataset["label_format"]
                )
                if not lines:
                    counts["invalid_label"] += 1
                    continue
                stem = f"{dataset['name']}__{img_path.stem}"
                shutil.copyfile(img_path, out_raw_images / f"{stem}{img_path.suffix.lower()}")
                (out_raw_labels / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                counts["kept"] += 1

        print(f"[{dataset['name']}] found={counts['found']} kept={counts['kept']} "
              f"no_label={counts['no_label']} invalid_label={counts['invalid_label']} "
              f"excluded_out_of_scope={counts['excluded_out_of_scope']}")
        stats[dataset["name"]] = dict(counts)
    return stats


def dataset_of(path):
    return path.stem.split("__", 1)[0]


def dedup_pool(raw_images_dir, raw_labels_dir, out_images_dir, out_labels_dir, thr_bits=4):
    """Bước 3+4: hash, gom nhóm, mỗi nhóm giữ 1 ảnh đại diện (file lớn nhất)."""
    for out_dir in (out_images_dir, out_labels_dir):   # xoá kết quả lần chạy trước, tránh file rác
        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(raw_images_dir.iterdir())
    groups = phash_groups([str(f) for f in files], thr_bits=thr_bits)

    overlap_pairs = Counter()
    group_rows = []
    n_duplicates_removed = 0

    for gid, members in groups.items():
        members = [Path(m) for m in members]
        rep = max(members, key=lambda p: (p.stat().st_size, p.name))
        shutil.copyfile(rep, out_images_dir / rep.name)
        lbl_src = raw_labels_dir / f"{rep.stem}.txt"
        if lbl_src.is_file():
            shutil.copyfile(lbl_src, out_labels_dir / lbl_src.name)

        ds_in_group = sorted({dataset_of(m) for m in members})
        for i in range(len(ds_in_group)):
            for j in range(i + 1, len(ds_in_group)):
                overlap_pairs[(ds_in_group[i], ds_in_group[j])] += len(members)

        n_duplicates_removed += len(members) - 1
        for m in members:
            group_rows.append((gid, m.name, m == rep))

    return {
        "n_before": len(files),
        "n_groups": len(groups),
        "n_duplicates_removed": n_duplicates_removed,
        "top_overlap_pairs": overlap_pairs.most_common(10),
    }, group_rows


def update_dataset_audit_doc(doc_path, dedup_stats):
    text = doc_path.read_text(encoding="utf-8")
    marker = "## Deduplication"
    head, _, _ = text.partition(marker)
    lines = [
        marker,
        "",
        f"Số ảnh trước / sau khi dedup: {dedup_stats['n_before']} / {dedup_stats['n_groups']} "
        f"(loại {dedup_stats['n_duplicates_removed']} ảnh trùng/gần trùng, phash hamming <= 4 bit).",
        "Dataset nào trùng với dataset nào nhiều nhất (số ảnh chung trong các nhóm trùng):",
        "",
    ]
    if dedup_stats["top_overlap_pairs"]:
        for (a, b), n in dedup_stats["top_overlap_pairs"]:
            lines.append(f"- `{a}` <-> `{b}`: {n} ảnh")
    else:
        lines.append("- (không phát hiện trùng giữa các bộ)")
    doc_path.write_text(head + "\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root", default=RAW_PHASE1_DIR, help="thư mục chứa 5 bộ dataset đã giải nén")
    ap.add_argument("--out", default="data/phase1_dataset_raw", help="thư mục output (images/, labels/)")
    ap.add_argument("--thr-bits", type=int, default=4, help="ngưỡng Hamming distance coi là trùng")
    args = ap.parse_args()

    raw_root = Path(args.raw_root)
    out_dir = Path(args.out)
    repo_root = Path(__file__).resolve().parents[1]
    if not out_dir.is_absolute():
        out_dir = repo_root / out_dir

    print(f"raw_root = {raw_root}")
    if not raw_root.is_dir():
        raise SystemExit(f"Không thấy {raw_root} -- kiểm tra lại --raw-root hoặc env LPR_RAW_PHASE1")

    raw_dir = out_dir / "raw"
    staging_dir = out_dir / "staging"
    build_stats = build_raw_pool(raw_root, raw_dir / "images", raw_dir / "labels")
    dedup_stats, group_rows = dedup_pool(
        raw_dir / "images", raw_dir / "labels",
        staging_dir / "images", staging_dir / "labels", thr_bits=args.thr_bits,
    )

    print(f"\nTrước dedup: {dedup_stats['n_before']} ảnh")
    print(f"Sau dedup:   {dedup_stats['n_groups']} ảnh "
          f"(loại {dedup_stats['n_duplicates_removed']} ảnh trùng/gần trùng)")
    for (a, b), n in dedup_stats["top_overlap_pairs"][:5]:
        print(f"  trùng nhiều nhất: {a} <-> {b} ({n} ảnh)")

    report = {"per_dataset": build_stats, "dedup": {
        "n_before": dedup_stats["n_before"],
        "n_groups": dedup_stats["n_groups"],
        "n_duplicates_removed": dedup_stats["n_duplicates_removed"],
        "top_overlap_pairs": [[list(pair), n] for pair, n in dedup_stats["top_overlap_pairs"]],
    }}
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    with open(out_dir / "duplicate_groups.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group_id", "file", "is_representative"])
        w.writerows(group_rows)

    doc_path = repo_root / "docs" / "dataset_audit.md"
    update_dataset_audit_doc(doc_path, dedup_stats)
    print(f"\nĐã ghi {out_dir / 'report.json'}, {out_dir / 'duplicate_groups.csv'}, và cập nhật {doc_path}")
    print(f"Output dùng để train YOLO: {staging_dir / 'images'}, {staging_dir / 'labels'} "
          f"(cộng {staging_dir / 'VNLP_detection'} -- chưa gộp/dedup chung)")
    print("Bước tiếp theo: chạy scripts/04_split.py trên pool này để chia train/val/test.")


if __name__ == "__main__":
    main()
