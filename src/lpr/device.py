"""Chọn device cho ultralytics: Colab -> GPU Colab, local -> GPU máy (CUDA/MPS) nếu có, không thì CPU."""
import os
import sys


def in_colab():
    return "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ


def get_device():
    """Trả về giá trị truyền thẳng vào `device=` của YOLO.train/val/predict. Env LPR_DEVICE ghi đè (vd "cpu", "0")."""
    forced = os.environ.get("LPR_DEVICE")
    if forced:
        return forced

    import torch

    if torch.cuda.is_available():
        return 0
    if torch.backends.mps.is_available():
        return "mps"
    if in_colab():
        # runtime Colab chưa bật GPU -- báo sớm thay vì lặng lẽ train CPU hàng giờ
        raise RuntimeError("Colab chưa bật GPU: Runtime > Change runtime type > T4 GPU")
    return "cpu"
