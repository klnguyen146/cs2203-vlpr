"""Gợi ý box biển sát hơn bằng OpenCV: tìm vùng hình chữ nhật sáng/tối rõ nhất quanh box cũ. Chỉ là gợi ý, người duyệt xác nhận bằng mắt."""
import cv2
import numpy as np

from .schema import iou

MIN_IOU = 0.4       # ứng viên phải chồng đủ với box cũ, tránh nhảy sang vật khác
MIN_FILL = 0.6      # contour phải lấp đầy phần lớn hình chữ nhật bao
ASPECT = (1.0, 6.5)
RATIO = (0.6, 1.4)  # diện tích ứng viên so với box cũ: box F lệch nhẹ, ứng viên to hơn nhiều thường là cả thân xe
MIN_CHANGE = 0.02   # gợi ý gần như trùng box cũ thì bỏ (IoU với box cũ > 1 - MIN_CHANGE)


def _candidates(mask, off):
    k = max(3, int(mask.shape[1] * 0.04)) | 1
    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, max(3, k // 2) | 1)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w < 4 or h < 3:
            continue
        yield (x + off[0], y + off[1], x + w + off[0], y + h + off[1]), cv2.contourArea(c) / float(w * h)


def refine_box(img, bbox, pad=0.35):
    """Trả về [x1, y1, x2, y2] gợi ý (tọa độ ảnh gốc) hoặc None nếu không tìm được ứng viên đủ tin cậy."""
    ih, iw = img.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    if bw < 6 or bh < 4:
        return None
    px, py = bw * pad, bh * pad * 1.5
    X0, Y0 = max(0, int(x1 - px)), max(0, int(y1 - py))
    X1, Y1 = min(iw, int(x2 + px) + 1), min(ih, int(y2 + py) + 1)
    roi = img[Y0:Y1, X0:X1]
    if roi.size == 0:
        return None
    s = max(1.0, 160.0 / roi.shape[1])     # phóng biển nhỏ để phép hình thái ổn định
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    if s > 1:
        gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    old = [(x1 - X0) * s, (y1 - Y0) * s, (x2 - X0) * s, (y2 - Y0) * s]
    masks = [cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
             cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]]
    med = float(np.median(gray))
    edges = cv2.Canny(gray, max(10, 0.66 * med), min(250, 1.33 * med + 30))
    masks.append(cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))))
    best, best_score = None, 0.0
    for m in masks:
        for b, fill in _candidates(m, (0, 0)):
            w, h = b[2] - b[0], b[3] - b[1]
            ratio = (w * h) / max(1.0, (old[2] - old[0]) * (old[3] - old[1]))
            if fill < MIN_FILL or not (RATIO[0] <= ratio <= RATIO[1]) or not (ASPECT[0] <= w / h <= ASPECT[1]):
                continue
            ov = iou(b, old)
            if ov < MIN_IOU:
                continue
            score = ov * fill
            if score > best_score:
                best, best_score = b, score
    if best is None:
        return None
    res = [best[0] / s + X0, best[1] / s + Y0, best[2] / s + X0, best[3] / s + Y0]
    res = [min(max(res[0], 0), iw), min(max(res[1], 0), ih), min(max(res[2], 0), iw), min(max(res[3], 0), ih)]
    if res[2] - res[0] < 3 or res[3] - res[1] < 3 or iou(res, bbox) > 1 - MIN_CHANGE:
        return None
    return [round(v, 1) for v in res]
