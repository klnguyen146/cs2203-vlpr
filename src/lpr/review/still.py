"""Gom biển đứng yên: cùng một biển nằm ở cùng vị trí trên nhiều frame gần nhau (xe dừng đèn đỏ, đỗ xe) chỉ cần duyệt một lần."""
from collections import deque

import cv2
import numpy as np

from .dedupe import _by_video, _fi, _plate_score
from .schema import iou, plate_id

_CELL = 64


def _vec(img, bbox):
    """Vector đặc trưng ngoại hình của crop: xám, 32x16, trừ trung bình, chuẩn hóa. None nếu crop rỗng hoặc phẳng (ảnh gốc đã dọn)."""
    if img is None:
        return None
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in bbox)
    c = img[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if c.size == 0:
        return None
    gray = c if c.ndim == 2 else cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(gray, (32, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    g -= g.mean()
    n = float(np.linalg.norm(g))
    return g / n if n > 1e-3 else None


def _same_look(a, b, sim):
    return a is not None and b is not None and float(a @ b) >= sim


def _cells(bb):
    return int(bb[0] // _CELL), int(bb[1] // _CELL), int(bb[2] // _CELL), int(bb[3] // _CELL)


def _iou_ok(bb, cb, thr):
    if bb[0] >= cb[2] or cb[0] >= bb[2] or bb[1] >= cb[3] or cb[1] >= bb[3]:
        return False
    return iou(bb, cb) >= thr


def plan(sids, manifest, det, cfg, get_img, get_vec=None):
    """{id biển theo sau: id biển dẫn đầu}. Chỉ gom trong một video, trong cửa sổ `window` chỉ số frame tính từ frame neo của nhóm.

    Hai biển cùng nhóm khi: IoU với biển neo >= iou%, không khác track (khi cả hai có track), ngoại hình crop giống nhau >= sim%
    và không nằm cùng một frame. Biển dẫn đầu là biển rõ nhất nhóm (rộng x conf)."""
    thr, sim, window = cfg["iou"] / 100.0, cfg["sim"] / 100.0, cfg["window"]
    out = {}
    for sids_v in _by_video(sids, manifest).values():
        groups, grid, active_start = [], {}, 0
        for s in sids_v:
            fi, img = _fi(manifest, s), None
            while active_start < len(groups) and fi - groups[active_start]["fi"] > window:
                active_start += 1
            for i, p in enumerate(det[s]["plates"]):
                bb, tid, hit, v = p["bbox"], p.get("track_id"), None, None
                valid = bb[2] > bb[0] and bb[3] > bb[1]
                if valid:
                    gx1, gy1, gx2, gy2 = _cells(bb)
                    cands = set()
                    for gx in range(gx1, gx2 + 1):
                        for gy in range(gy1, gy2 + 1):
                            dq = grid.get((gx, gy))
                            if dq:
                                while dq and dq[0] < active_start:
                                    dq.popleft()
                                if dq:
                                    cands.update(dq)
                    for idx in (sorted(cands) if len(cands) > 1 else cands):
                        c = groups[idx]
                        if s in c["frames"]:
                            continue
                        if tid is not None and c["tid"] is not None and tid != c["tid"]:
                            continue
                        if not _iou_ok(bb, c["bbox"], thr):
                            continue
                        if v is None:
                            if get_vec is not None:
                                v = get_vec(s, bb)
                            else:
                                if img is None:
                                    img = get_img(s)
                                v = _vec(img, bb)
                        if c["vec"] is False:
                            c["vec"] = get_vec(c["sid"], c["bbox"]) if get_vec is not None else _vec(get_img(c["sid"]), c["bbox"])
                        if _same_look(v, c["vec"], sim):
                            hit = c
                            break
                pid = plate_id(s, i)
                if hit:
                    hit["members"].append((_plate_score(p), pid))
                    hit["frames"].add(s)
                else:
                    idx = len(groups)
                    groups.append({"fi": fi, "sid": s, "bbox": bb, "tid": tid, "vec": False, "frames": {s},
                                   "members": [(_plate_score(p), pid)]})
                    if valid:
                        for gx in range(gx1, gx2 + 1):
                            for gy in range(gy1, gy2 + 1):
                                grid.setdefault((gx, gy), deque()).append(idx)
        for c in groups:
            if len(c["members"]) > 1:
                lead = max(c["members"], key=lambda m: (m[0], m[1]))[1]
                out.update({pid: lead for _, pid in c["members"] if pid != lead})
    return out
