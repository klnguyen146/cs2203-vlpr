"""Stage 1: detect biển (YOLO26-OBB) và nắn thẳng vùng biển thành crop cho Stage 2."""
import cv2
import numpy as np

from lpr.device import get_device


def order_points(polygon):
    """4 đỉnh -> TL, TR, BR, BL; cặp cạnh "nằm ngang hơn" làm cạnh trên/dưới (giả định biển nghiêng < 45°)."""
    pts = np.asarray(polygon, dtype=np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]   # trục y hướng xuống -> thứ tự theo chiều kim đồng hồ
    dx = np.abs(np.roll(pts, -1, axis=0) - pts)[:, 0]
    if dx[1] + dx[3] > dx[0] + dx[2]:
        pts = np.roll(pts, -1, axis=0)
    if pts[2:, 1].mean() < pts[:2, 1].mean():
        pts = np.roll(pts, -2, axis=0)
    return pts


def rectify(img, polygon, pad=0.08, out_long=320):
    """Warp vùng biển về hình chữ nhật thẳng, giữ tỉ lệ khung hình, chỉ nội suy một lần.

    Đây là input của Stage 2. out_long nên bằng imgsz của model Stage 2 để YOLO không resize thêm lần nữa.
    OBB dự đoán là hình chữ nhật xoay nên chỉ khử được độ nghiêng, không khử méo phối cảnh.
    """
    tl, tr, br, bl = order_points(polygon)
    w = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    h = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    scale = out_long / (max(w, h) * (1 + 2 * pad))
    dw, dh = w * scale, h * scale
    px, py = pad * dw, pad * dh   # padding theo trục của biển, không theo trục ảnh
    dst = np.float32([[px, py], [px + dw, py], [px + dw, py + dh], [px, py + dh]])
    M = cv2.getPerspectiveTransform(np.float32([tl, tr, br, bl]), dst)
    size = (round(dw + 2 * px), round(dh + 2 * py))
    # warpPerspective không hỗ trợ INTER_AREA nên thu nhỏ dùng LINEAR
    interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_LINEAR
    return cv2.warpPerspective(img, M, size, flags=interp, borderMode=cv2.BORDER_REPLICATE)


class PlateDetector:
    """Trả về list[(polygon (4, 2) pixel, conf)] cho mọi biển trong ảnh."""

    def __init__(self, weights, conf=0.25, device=None):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.conf = conf
        self.device = get_device() if device is None else device

    def __call__(self, img):
        r = self.model.predict(img, conf=self.conf, device=self.device, verbose=False)[0]
        polys, confs = r.obb.xyxyxyxy.cpu().numpy(), r.obb.conf.cpu().numpy()
        return [(p, float(c)) for p, c in zip(polys, confs)]
