"""Đường dẫn dữ liệu (chuẩn bị data/train). Colab: dữ liệu ở /content. Local: fixture trong repo
(data/phase1_raw); trỏ sang dataset thật bằng env LPR_RAW_PHASE1."""
import os
from pathlib import Path

from lpr.device import in_colab

REPO_ROOT = Path(__file__).resolve().parents[3]

DRIVE_ROOT = Path(os.environ.get("LPR_DRIVE", "/content/drive/MyDrive/cs2203-vlpr"))   # thư mục dự án trên Drive: CV_dataset/raw.zip, dedup.zip, stage1_plate_dataset.zip, runs/
DATA_ROOT = Path(os.environ.get("LPR_DATA", "/content" if in_colab() else REPO_ROOT / "data"))   # nơi ghi dataset YOLO

# folder Phase 1 đã gộp+normalize sẵn (images/, labels/ -- class=0, box 5 cột)
STAGE1_DATASET_DIR = DATA_ROOT / "stage1_plate_dataset"   # dataset YOLO Stage 1 sau khi chia train/val/test
RAW_PHASE1_DIR = Path(os.environ.get("LPR_RAW_PHASE1", DATA_ROOT / "phase1_raw"))
