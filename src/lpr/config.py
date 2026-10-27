"""Cấu hình suy luận (inference) -- tách khỏi đường dẫn dữ liệu (lpr.data.paths)."""
from dataclasses import dataclass


@dataclass(frozen=True)
class InferenceConfig:
    plate_weights: str = "weights/plate_obb_best.pt"
    plate_conf: float = 0.25        # ngưỡng confidence của Stage 1 (mặc định Ultralytics)
    crop_pad: float = 0.08          # padding khi nắn biển trước Stage 2, theo từng chiều của biển
    device: str | int | None = None  # None -> lpr.device.get_device()
