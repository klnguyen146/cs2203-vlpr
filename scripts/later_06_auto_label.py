# CHƯA DÙNG Ở PHASE 1 -- thuộc Stage 2, xem lại khi bắt đầu phase đó.
# Import lpr.postprocess bên dưới sẽ lỗi vì module này đã bị xoá cùng lượt dọn Phase 1 -- viết lại khi cần.
"""Semi-auto labeling cho character detection (approach 1): model thử predict
label, chỉ nhận ảnh khớp đủ điều kiện (số box = độ dài chuỗi, chuỗi ghép khớp
ground truth, mọi box đủ confidence). Ảnh không đạt để riêng vào can_gan_tay/,
không auto-accept."""
import os
from collections import namedtuple

from lpr.postprocess import group_lines, dedup

# Thứ tự field phải khớp với tuple mà lpr.postprocess.group_lines/dedup mong đợi
# (truy cập theo chỉ số: xyxy, conf, rồi ký tự -- xem lpr/postprocess.py).
CharBox = namedtuple("CharBox", "x1 y1 x2 y2 conf char cls_id xywhn")


def auto_label(model, crop_paths, texts, out_lbl_dir, conf_thr=0.6):
    """texts: dict {đường_dẫn_ảnh: chuỗi_đúng_đã_chuẩn_hoá}. Chỉ dùng được khi có sẵn chuỗi.
    Trả về (ảnh_nhận, ảnh_để_riêng)."""
    os.makedirs(out_lbl_dir, exist_ok=True)
    accepted, rejected = [], []
    for crop_path in crop_paths:
        result = model(crop_path, conf=0.25, verbose=False)[0]
        chars = [
            CharBox(
                *box.xyxy[0].tolist(),
                conf=float(box.conf[0]),
                char=result.names[int(box.cls[0])],
                cls_id=int(box.cls[0]),
                xywhn=[float(v) for v in box.xywhn[0]],
            )
            for box in result.boxes
        ]
        ordered = [c for line in (dedup(l) for l in group_lines(chars)) for c in line]
        pred = "".join(c.char for c in ordered)

        if pred == texts.get(crop_path) and all(c.conf >= conf_thr for c in ordered):
            name = os.path.basename(crop_path).rsplit(".", 1)[0]
            with open(f"{out_lbl_dir}/{name}.txt", "w") as f:
                for c in ordered:
                    f.write(f"{c.cls_id} {c.xywhn[0]:.6f} {c.xywhn[1]:.6f} {c.xywhn[2]:.6f} {c.xywhn[3]:.6f}\n")
            accepted.append(crop_path)
        else:
            rejected.append(crop_path)
    return accepted, rejected
