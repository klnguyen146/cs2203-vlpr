"""Chọn device cho ultralytics: GPU (CUDA/MPS) nếu có, không thì CPU."""
import os
import sys
import warnings


def in_colab():
    return "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ


def get_device(require_gpu=False):
    """Giá trị truyền thẳng vào `device=` của YOLO.train/val/predict. Env LPR_DEVICE ghi đè (vd "cpu", "0").

    require_gpu=True (dùng khi train): báo lỗi nếu không có GPU thay vì lặng lẽ train CPU hàng giờ.
    Mặc định (suy luận, demo): rơi về CPU.
    """
    forced = os.environ.get("LPR_DEVICE")
    if forced:
        return forced

    import torch

    if torch.cuda.is_available():
        return 0
    if torch.backends.mps.is_available():
        return "mps"
    if require_gpu:
        hint = " (Runtime > Change runtime type > T4 GPU)" if in_colab() else ""
        raise RuntimeError("Không tìm thấy GPU" + hint)
    warnings.warn("Không có GPU, chạy bằng CPU")
    return "cpu"
