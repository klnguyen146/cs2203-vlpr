"""Gom frame gần trùng trong cùng một video để người duyệt chỉ xem đại diện. Không xóa gì: frame bị ẩn chỉ không vào hàng đợi."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def _fi(manifest, sid):
    return int(manifest[sid]["frame_index"])


def _by_video(sids, manifest):
    out = {}
    for s in sids:
        out.setdefault(manifest[s]["video_id"], []).append(s)
    for v in out.values():
        v.sort(key=lambda s: _fi(manifest, s))
    return out


def _thin(sids, manifest, gap):
    """Giữ frame đầu, rồi mỗi frame cách frame vừa giữ ít nhất `gap` chỉ số."""
    keep, last = set(), None
    for s in sids:
        f = _fi(manifest, s)
        if last is None or f - last >= max(1, gap):
            keep.add(s)
            last = f
    return keep


def _plate_score(p):
    x1, y1, x2, y2 = p["bbox"]
    return (x2 - x1) * (p.get("conf") or 0.5)      # biển to và chắc nhất làm đại diện


def _plan_track(vids, manifest, det, cfg):
    """Phủ tập hợp tham lam: chọn ít frame nhất sao cho mỗi track có `per_track` frame đại diện đủ tốt
    (biển rộng x conf >= min_quality% của frame tốt nhất của track đó), các đại diện cùng track cách nhau >= min_gap."""
    hidden = {}
    q = cfg["min_quality"] / 100.0
    for video, sids in vids.items():
        score, loose = {}, []       # score[s] = {track: điểm}; loose = frame không có biển nào gắn track
        best = {}
        for s in sids:
            sc = {}
            for p in det[s]["plates"]:
                t = p.get("track_id")
                if t is not None:
                    sc[t] = max(sc.get(t, 0.0), _plate_score(p))
            if not sc:
                loose.append(s)
            score[s] = sc
            for t, v in sc.items():
                best[t] = max(best.get(t, 0.0), v)
        elig = {s: {t for t, v in sc.items() if v >= q * best[t]} for s, sc in score.items()}
        need = {t: cfg["per_track"] for t in best}
        got = {t: [] for t in best}
        keep = set()
        while any(need.values()):
            def gain(s):
                return sum(1 for t in elig[s] if need[t] > 0 and all(abs(_fi(manifest, s) - g) >= cfg["min_gap"] for g in got[t]))
            cand = max((s for s in sids if s not in keep), key=lambda s: (gain(s), sum(score[s][t] / best[t] for t in elig[s]),
                                                                          -_fi(manifest, s)), default=None)
            if cand is None or gain(cand) == 0:
                break       # còn track chưa đủ đại diện nhưng không xếp thêm được (vướng min_gap): chấp nhận thiếu
            keep.add(cand)
            for t in elig[cand]:
                if need[t] > 0 and all(abs(_fi(manifest, cand) - g) >= cfg["min_gap"] for g in got[t]):
                    got[t].append(_fi(manifest, cand))
                    need[t] -= 1
        keep |= _thin(loose, manifest, cfg["min_gap"])
        for s in sids:
            if s not in keep:
                hidden[s] = "trùng track"
    return hidden


def _dhash(path):
    """dHash 16x16 (256 bit) dạng số nguyên; None nếu không đọc được ảnh."""
    try:
        data = np.fromfile(path, np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_REDUCED_GRAYSCALE_8)      # giải mã JPEG thu nhỏ, nhanh hơn nhiều
    except (OSError, cv2.error):
        return None
    if img is None:
        return None
    img = cv2.resize(img, (17, 16), interpolation=cv2.INTER_AREA)
    bits = (img[:, 1:] > img[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def _hashes(sids, image_path, cache_path):
    cache = {}
    if cache_path and Path(cache_path).exists():
        try:
            cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cache = {}
    dirty, out = False, {}
    for s in sids:
        p = Path(image_path(s))
        try:
            mt = p.stat().st_mtime
        except OSError:
            out[s] = None       # ảnh đã dọn hoặc chưa tải: không so được, giữ lại
            continue
        c = cache.get(s)
        if c and c[0] == mt:
            out[s] = int(c[1], 16)
            continue
        h = _dhash(p)
        out[s] = h
        if h is not None:
            cache[s] = [mt, format(h, "x")]
            dirty = True
    if dirty and cache_path:
        tmp = Path(cache_path).with_suffix(".tmp")
        tmp.write_text(json.dumps(cache), encoding="utf-8")
        tmp.replace(cache_path)
    return out


def _plan_phash(vids, manifest, image_path, cfg, cache_path):
    hidden = {}
    hs = _hashes([s for v in vids.values() for s in v], image_path, cache_path)
    for sids in vids.values():
        last = None
        for s in sids:
            h = hs[s]
            if h is None or last is None or bin(h ^ last).count("1") > cfg["phash_dist"]:
                if h is not None:
                    last = h
                continue
            hidden[s] = "ảnh gần trùng"
    return hidden


def plan(sids, manifest, det, cfg, image_path=None, cache_path=None):
    """{sid: lý do ẩn} cho các frame bị gom. `sids` chỉ gồm frame được phép ẩn (frame chính, không phải hiệu chuẩn hay không thiên lệch)."""
    mode = cfg["mode"]
    if mode == "off" or not sids:
        return {}
    vids = _by_video(sids, manifest)
    if mode == "track":
        return _plan_track(vids, manifest, det, cfg)
    if mode == "phash":
        return _plan_phash(vids, manifest, image_path, cfg, cache_path)
    hidden = {}
    for sids_v in vids.values():
        keep = _thin(sids_v, manifest, cfg["gap_n"])
        hidden.update({s: "lấy mẫu 1/N" for s in sids_v if s not in keep})
    return hidden


def exact_groups(sids, manifest, image_path, cache_path=None):
    """Nhóm frame có nội dung file ảnh giống hệt nhau (SHA-1), mỗi nhóm sắp theo (video, chỉ số frame). Ảnh thiếu thì bỏ qua."""
    cache = {}
    if cache_path and Path(cache_path).exists():
        try:
            cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cache = {}
    by_hash, dirty = {}, False
    for s in sids:
        p = Path(image_path(s))
        try:
            st = p.stat()
        except OSError:
            continue
        c = cache.get(s)
        if not (c and c[0] == st.st_mtime and c[1] == st.st_size):
            h = hashlib.sha1()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            c = cache[s] = [st.st_mtime, st.st_size, h.hexdigest()]
            dirty = True
        by_hash.setdefault(c[2], []).append(s)
    if dirty and cache_path:
        tmp = Path(cache_path).with_suffix(".tmp")
        tmp.write_text(json.dumps(cache), encoding="utf-8")
        tmp.replace(cache_path)
    key = lambda s: (manifest[s]["video_id"], _fi(manifest, s))
    return sorted(sorted(g, key=key) for g in by_hash.values() if len(g) > 1)
