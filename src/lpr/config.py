"""Đường dẫn dùng chung. Colab: dữ liệu ở /content. Local: fixture trong repo
(data/phase1_raw); trỏ sang dataset thật bằng env LPR_RAW_PHASE1."""
import os
from pathlib import Path

from lpr.device import in_colab

REPO_ROOT = Path(__file__).resolve().parents[2]

DRIVE_ROOT = Path(os.environ.get("LPR_DRIVE", "/content/drive/MyDrive/lpr"))   # nơi giữ dữ liệu nặng
DATA_ROOT = Path(os.environ.get("LPR_DATA", "/content" if in_colab() else REPO_ROOT / "data"))   # nơi ghi dataset YOLO

# folder Phase 1 đã gộp+normalize sẵn (images/, labels/ -- class=0, box 5 cột)
RAW_PHASE1_DIR = Path(os.environ.get("LPR_RAW_PHASE1", DATA_ROOT / "phase1_raw"))
