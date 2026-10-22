# CHƯA DÙNG Ở PHASE 1 -- thuộc Stage 2, xem lại khi bắt đầu phase đó.
# Import lpr.readers bên dưới sẽ lỗi vì module này đã bị xoá cùng lượt dọn Phase 1 -- viết lại khi cần.
"""Chuẩn bị cặp (ảnh biển crop, text label) cho approach 2 và 3.
Dùng build_rec_labels, prepare_rec_images, log_rec_dataset trong lpr.readers."""
from lpr.readers import build_rec_labels, log_rec_dataset, prepare_rec_images

CLASSES_PATH = "configs/classes_char.txt"


def build(rows_by_split, out_dir):
    """rows_by_split: {'train': [(path, text), ...], 'val': [...], 'test': [...]}.
    Chia theo nhóm ảnh gốc (dùng lại nhóm từ lpr.split.split_groups) trước khi gọi hàm này."""
    classes = [line.strip() for line in open(CLASSES_PATH) if line.strip()]
    label_files = {}
    for split_name, rows in rows_by_split.items():
        kept, dropped = build_rec_labels(rows, classes, f"{out_dir}/{split_name}_raw.txt")
        print(f"{split_name}: giữ {len(kept)}, loại {len(dropped)}")
        prepared = prepare_rec_images(kept, f"{out_dir}/images_{split_name}")
        out_path = f"{out_dir}/{split_name}.txt"
        with open(out_path, "w", encoding="utf-8") as f:
            for path, text in prepared:
                f.write(f"{path}\t{text}\n")
        label_files[split_name] = out_path
    log_rec_dataset(label_files, "logs/phase2_rec_dataset_log.json")
