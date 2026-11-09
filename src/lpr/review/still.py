"""Gom biển đứng yên: cùng một biển nằm ở cùng vị trí trên nhiều frame gần nhau (xe dừng đèn đỏ, đỗ xe) chỉ cần duyệt một lần."""
import cv2
import numpy as np

from .dedupe import _by_video, _fi, _plate_score
from .schema import iou, plate_id


def _vec(img, bbox):
    """Vector đặc trưng ngoại hình của crop: xám, 32x16, trừ trung bình, chuẩn hóa. None nếu crop rỗng hoặc phẳng (ảnh gốc đã dọn)."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in bbox)
    c = img[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if c.size == 0:
        return None
    g = cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), (32, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    g -= g.mean()
    n = float(np.linalg.norm(g))
    return g / n if n > 1e-3 else None


def _same_look(a, b, sim):
    return a is not None and b is not None and float(a @ b) >= sim


def plan(sids, manifest, det, cfg, get_img):
    """{id biển theo sau: id biển dẫn đầu}. Chỉ gom trong một video, trong cửa sổ `window` chỉ số frame tính từ frame neo của nhóm.

    Hai biển cùng nhóm khi: IoU với biển neo >= iou%, không khác track (khi cả hai có track), ngoại hình crop giống nhau >= sim%
    và không nằm cùng một frame. Biển dẫn đầu là biển rõ nhất nhóm (rộng x conf)."""
    thr, sim, window = cfg["iou"] / 100.0, cfg["sim"] / 100.0, cfg["window"]
    out = {}
    for sids_v in _by_video(sids, manifest).values():
        live, done = [], []
        for s in sids_v:
            fi, img = _fi(manifest, s), None
            done += [c for c in live if fi - c["fi"] > window]
            live = [c for c in live if fi - c["fi"] <= window]
            for i, p in enumerate(det[s]["plates"]):
                bb, tid, hit, v = p["bbox"], p.get("track_id"), None, None
                for c in live:
                    if s in c["frames"] or iou(bb, c["bbox"]) < thr:
                        continue
                    if tid is not None and c["tid"] is not None and tid != c["tid"]:
                        continue
                    if img is None:
                        img = get_img(s)
                    if v is None:
                        v = _vec(img, bb)
                    if c["vec"] is False:
                        c["vec"] = _vec(get_img(c["sid"]), c["bbox"])      # nạp chậm: chỉ khi có ứng viên trùng vị trí
                    if _same_look(v, c["vec"], sim):
                        hit = c
                        break
                pid = plate_id(s, i)
                if hit:
                    hit["members"].append((_plate_score(p), pid))
                    hit["frames"].add(s)
                else:
                    live.append({"fi": fi, "sid": s, "bbox": bb, "tid": tid, "vec": False, "frames": {s},
                                 "members": [(_plate_score(p), pid)]})
        for c in done + live:
            if len(c["members"]) > 1:
                lead = max(c["members"], key=lambda m: (m[0], m[1]))[1]
                out.update({pid: lead for _, pid in c["members"] if pid != lead})
    return out
