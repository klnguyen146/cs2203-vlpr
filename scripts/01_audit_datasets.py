"""Kiểm kê 10 bộ dataset: số ảnh, loại nhãn, số class. Điền kết quả vào docs/dataset_audit.md.
Chạy trên Colab sau khi giải nén raw_zips/ ra /content/raw/<tên bộ>."""
import collections
import glob
import os

import yaml

ROOT = "/content/raw"
IMG_EXTS = ("jpg", "jpeg", "png")


def _count_images(dataset_dir):
    return [f for ext in IMG_EXTS for f in glob.glob(f"{dataset_dir}/**/*.{ext}", recursive=True)]


def _count_label_classes(dataset_dir, max_files=2000):
    """Đọc tối đa max_files file nhãn, đếm: class nào dùng bao nhiều lần,
    mỗi dòng nhãn có bao nhiêu cột (5 = khung thường, 9 = khung xoay OBB)."""
    label_files = glob.glob(f"{dataset_dir}/**/labels/**/*.txt", recursive=True)
    class_counts, col_counts = collections.Counter(), collections.Counter()
    for label_file in label_files[:max_files]:
        for line in open(label_file):
            parts = line.split()
            if parts:
                class_counts[parts[0]] += 1
                col_counts[len(parts)] += 1
    return label_files, class_counts, col_counts


def _read_class_names(dataset_dir):
    yaml_files = glob.glob(f"{dataset_dir}/**/*.yaml", recursive=True)
    if not yaml_files:
        return None
    return yaml.safe_load(open(yaml_files[0])).get("names")


def audit(root=ROOT):
    for dataset_name in sorted(os.listdir(root)):
        dataset_dir = os.path.join(root, dataset_name)
        images = _count_images(dataset_dir)
        label_files, class_counts, col_counts = _count_label_classes(dataset_dir)
        names = _read_class_names(dataset_dir)

        print(f"\n== {dataset_name}")
        print(f" ảnh: {len(images)} | file nhãn: {len(label_files)}")
        print(" số cột/dòng nhãn (5 = khung thường, 9 = khung xoay OBB):", dict(col_counts))
        print(" số class dùng:", len(class_counts),
              "| names:", names if not names or len(names) < 40 else f"{len(names)} classes")


if __name__ == "__main__":
    audit()
