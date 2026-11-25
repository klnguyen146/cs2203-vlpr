"""Chạy công cụ duyệt nhãn không cần cài package: python scripts/review.py {demo,build,assign,serve,merge,report,filter,suggest}.

Chỉ cần opencv-python và numpy (không kéo ultralytics/torch như `pip install -e .`).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lpr.review.__main__ import main  # noqa: E402

main()
