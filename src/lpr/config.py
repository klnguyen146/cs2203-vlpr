import os

DRIVE_ROOT = os.environ.get("LPR_DRIVE", "/content/drive/MyDrive/lpr")   # nơi giữ dữ liệu nặng
DATA_ROOT  = os.environ.get("LPR_DATA", "/content")                       # nơi giải nén khi train

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# dataset Kaggle Phase 1 đã giải nén cục bộ (ngoài repo, cùng cấp projects/), trước khi lên Drive
RAW_PHASE1_DIR = os.environ.get("LPR_RAW_PHASE1", os.path.normpath(os.path.join(_REPO_ROOT, "..", "datatset", "phase 1")))
