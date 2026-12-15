"""Gom biển giả theo vị trí: vật thể cố định (chữ trên xe, biển hiệu, logo) bị detector bắt nhầm ở cùng chỗ trên nhiều frame, loại một lần cho cả nhóm."""
from .dedupe import _by_video, _plate_score
from .schema import plate_id
from .still import _cells, _iou_ok, _same_look, _vec


def plan(sids, manifest, det, cfg, get_img, skip=(), get_vec=None):
    """{id biển theo sau: id biển dẫn đầu}. Chỉ xét biển có conf <= max_conf% (biển chắc đúng nằm yên là chuyện của gom biển đứng yên), bỏ qua `skip`.

    Khác gom biển đứng yên: không giới hạn cửa sổ frame, vì vật thể cố định lặp lại cả video. Cùng nhóm khi IoU với biển neo >= iou% và ngoại hình
    crop giống >= sim%. Biển dẫn đầu là biển giống biển thật nhất nhóm (rộng x conf): nếu nó bị loại thì các biển kém hơn chắc chắn cũng loại."""
    thr, sim, max_conf = cfg["iou"] / 100.0, cfg["sim"] / 100.0, cfg["max_conf"] / 100.0
    out = {}
    for sids_v in _by_video(sids, manifest).values():
        groups, grid = [], {}
        for s in sids_v:
            img = None
            for i, p in enumerate(det[s]["plates"]):
                pid = plate_id(s, i)
                if pid in skip or p.get("conf") is None or p["conf"] > max_conf:
                    continue
                bb, hit, v = p["bbox"], None, None
                valid = bb[2] > bb[0] and bb[3] > bb[1]
                if valid:
                    gx1, gy1, gx2, gy2 = _cells(bb)
                    cands = set()
                    for gx in range(gx1, gx2 + 1):
                        for gy in range(gy1, gy2 + 1):
                            bucket = grid.get((gx, gy))
                            if bucket:
                                cands.update(bucket)
                    for idx in (sorted(cands) if len(cands) > 1 else cands):
                        g = groups[idx]
                        if s in g["frames"] or not _iou_ok(bb, g["bbox"], thr):
                            continue
                        if v is None:
                            if get_vec is not None:
                                v = get_vec(s, bb)
                            else:
                                if img is None:
                                    img = get_img(s)
                                v = _vec(img, bb)
                        if g["vec"] is False:
                            g["vec"] = get_vec(g["sid"], g["bbox"]) if get_vec is not None else _vec(get_img(g["sid"]), g["bbox"])
                        if _same_look(v, g["vec"], sim):
                            hit = g
                            break
                if hit:
                    hit["members"].append((_plate_score(p), pid))
                    hit["frames"].add(s)
                else:
                    idx = len(groups)
                    groups.append({"sid": s, "bbox": bb, "vec": False, "frames": {s}, "members": [(_plate_score(p), pid)]})
                    if valid:
                        for gx in range(gx1, gx2 + 1):
                            for gy in range(gy1, gy2 + 1):
                                grid.setdefault((gx, gy), []).append(idx)
        for g in groups:
            if len(g["members"]) > 1:
                lead = max(g["members"], key=lambda m: (m[0], m[1]))[1]
                out.update({pid: lead for _, pid in g["members"] if pid != lead})
    return out
