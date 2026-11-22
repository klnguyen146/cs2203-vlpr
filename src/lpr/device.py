"""Chọn device cho YOLO train/val/predict (xem lpr.config)."""
import os
import sys


def get_device():
    """Colab -> GPU Colab; local -> CUDA/MPS nếu có, không thì CPU; LPR_DEVICE ghi đè."""
    forced = os.environ.get("LPR_DEVICE")
    if forced:
        return forced
    import torch  # import trong hàm để module nhẹ khi chưa cài torch

    if torch.cuda.is_available():
        return 0
    # Colab không có MPS; nhánh này chỉ chạy trên Mac local
    if "google.colab" not in sys.modules and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
