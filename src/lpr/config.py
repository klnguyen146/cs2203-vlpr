"""Cấu hình đường dẫn và ngưỡng của project; đổi bằng biến môi trường LPR_* khi chạy local/Colab."""
import os
from pathlib import Path

# thư mục run Stage 1 (chứa best.pt và summary.json)
ROOT = Path(__file__).resolve().parents[2]
STAGE1_RUN_DIR = Path(os.environ.get("LPR_STAGE1_RUN_DIR", ROOT / "weights" / "stage1"))

# demo localhost
DEMO_HOST = os.environ.get("LPR_DEMO_HOST", "127.0.0.1")
DEMO_PORT = int(os.environ.get("LPR_DEMO_PORT", "7860"))
