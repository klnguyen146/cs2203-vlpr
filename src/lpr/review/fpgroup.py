"""Gom biển giả theo vị trí: vật thể cố định (chữ trên xe, biển hiệu, logo) bị detector bắt nhầm ở cùng chỗ trên nhiều frame, loại một lần cho cả nhóm."""
from .dedupe import _by_video, _fi, _plate_score
from .schema import iou, plate_id
from .still import _same_look, _vec


def plan(sids, manifest, det, cfg, get_img, skip=()):
    """{id biển theo sau: id biển dẫn đầu}. Chỉ xét biển có conf <= max_conf% (biển chắc đúng nằm yên là chuyện của gom biển đứng yên), bỏ qua `skip`.

    Khác gom biển đứng yên: không giới hạn cửa sổ frame, vì vật thể cố định lặp lại cả video. Cùng nhóm khi IoU với biển neo >= iou% và ngoại hình
    crop giống >= sim%. Biển dẫn đầu là biển giống biển thật nhất nhóm (rộng x conf): nếu nó bị loại thì các biển kém hơn chắc chắn cũng loại."""
    thr, sim, max_conf = cfg["iou"] / 100.0, cfg["sim"] / 100.0, cfg["max_conf"] / 100.0
    out = {}
    for sids_v in _by_video(sids, manifest).values():
        groups = []
        for s in sids_v:
            img = None
            for i, p in enumerate(det[s]["plates"]):
                pid = plate_id(s, i)
                if pid in skip or p.get("conf") is None or p["conf"] > max_conf:
                    continue
                bb, hit, v = p["bbox"], None, None
                for g in groups:
                    if s in g["frames"] or iou(bb, g["bbox"]) < thr:
                        continue
                    if img is None:
                        img = get_img(s)
                    if v is None:
                        v = _vec(img, bb)
                    if g["vec"] is False:
                        g["vec"] = _vec(get_img(g["sid"]), g["bbox"])      # nạp chậm: chỉ khi có ứng viên trùng vị trí
                    if _same_look(v, g["vec"], sim):
                        hit = g
                        break
                if hit:
                    hit["members"].append((_plate_score(p), pid))
                    hit["frames"].add(s)
                else:
                    groups.append({"sid": s, "bbox": bb, "vec": False, "frames": {s}, "members": [(_plate_score(p), pid)]})
        for g in groups:
            if len(g["members"]) > 1:
                lead = max(g["members"], key=lambda m: (m[0], m[1]))[1]
                out.update({pid: lead for _, pid in g["members"] if pid != lead})
    return out
