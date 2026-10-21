import os

DRIVE_ROOT = os.environ.get("LPR_DRIVE", "/content/drive/MyDrive/lpr")   # nơi giữ dữ liệu nặng
DATA_ROOT  = os.environ.get("LPR_DATA", "/content")                       # nơi giải nén khi train

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# folder Phase 1 đã gộp+normalize sẵn (images/, labels/ -- class=0, box 5 cột), ngoài repo
RAW_PHASE1_DIR = os.environ.get("LPR_RAW_PHASE1", os.path.normpath(os.path.join(_REPO_ROOT, "..", "datatset", "phase 1")))
