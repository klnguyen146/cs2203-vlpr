"""Trạng thái phiên duyệt của một người: gộp manifest, detections, phân công và quyết định."""
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import dedupe, fpgroup, refine, settings, still
from .boxfilter import keep_box
from .schema import (FRAME_STATUSES, PLATE_STATUSES, VEHICLE_REASONS, iou, manual_id, plate_id, read_csv, vehicle_id, write_json)
from .export import exclude_from_test, export_dataset, frame_outcome, yolo_lines
from .scoring import plate_flags, uncovered_vehicles
from .store import ReviewStore

ACTIVE = ("pending", "keep", "needs_fix", "unsure", "ambiguous")
PROPAGATE = ("keep", "false_positive", "ambiguous")     # trạng thái cuối mới lan sang biển theo sau; F/U còn chờ xử lý nên không lan


class Session:
    def __init__(self, work, user, images_root=None):
        self.work, self.user = Path(work), user
        if not images_root:     # bộ dữ liệu tạo từ giao diện nhớ sẵn thư mục Stage 2
            ws = self.work / "workspace.json"
            images_root = json.loads(ws.read_text(encoding="utf-8")).get("stage2") if ws.exists() else None
        self.images_root = Path(images_root) if images_root else None
        self.det = json.loads((self.work / "detections.json").read_text(encoding="utf-8"))
        for d in self.det.values():     # chuẩn hóa schema Stage 2: loại xe từ class_name, track của biển từ vehicle_index
            vs = d.get("vehicles", [])
            for v in vs:
                v.setdefault("cls", v.get("class_name", "car"))
            for p in d["plates"]:
                vi = p.get("vehicle_index")
                if p.get("track_id") is None and vi is not None and 0 <= vi < len(vs):
                    p["track_id"] = vs[vi].get("track_id")
        self.manifest = {r["sample_id"]: r for r in read_csv(self.work / "manifest.csv")}
        self.role = {r["sample_id"]: r["role"] for r in read_csv(self.work / "assignments.csv") if r["owner"] == user}
        stale = sorted(set(self.role) - set(self.manifest))[:3] + sorted(set(self.manifest) - set(self.det))[:3]
        if stale:
            raise SystemExit(f"manifest/assignments/detections trong {self.work} không khớp nhau (vd {stale[0]}). "
                             "Dựng lại bằng build rồi assign vào một thư mục --work mới.")
        self._sug = (None, {})      # (thời điểm sửa suggestions.json, nội dung); xem suggestions_for
        self.store = ReviewStore(self.work / f"review_{user}.csv", user)
        self._flags, self._img, self._gray, self._vecs = {}, {}, {}, {}
        self.settings, self._hidden_base, self._exact = settings.load(user), None, None
        self._still = self._still_by_lead = self._fpg = self._fpg_by_lead = None
        self.sync_small()

    # ---- gom frame trùng ----
    def _eligible(self):
        """Chỉ ẩn frame chính; frame hiệu chuẩn và không thiên lệch phải giữ nguyên để hai người gán giống nhau."""
        return [s for s in self.samples() if self.role[s] == "primary" and not self.blind(s)]

    def _ws_info(self):
        f = self.work / "workspace.json"
        try:
            return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        except (OSError, ValueError):
            return {}

    def exact_info(self):
        """Các nhóm frame có file ảnh giống hệt nhau (tính một lần, cache hash trong thư mục kết quả)."""
        if self._exact is None:
            self._exact = dedupe.exact_groups(self._eligible(), self.manifest, self.image_path, self.work / "exact_cache.json")
        return self._exact

    def exact_state(self):
        g = self.exact_info()
        return {"groups": len(g), "extra": sum(len(x) - 1 for x in g), "decision": self._ws_info().get("exact_dups", ""),
                "examples": [x[:4] for x in g[:3]]}

    def set_exact(self, decision):
        assert decision in ("drop", "keep"), decision
        info = self._ws_info()
        info["exact_dups"] = decision
        tmp = (self.work / "workspace.json").with_suffix(".tmp")
        tmp.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.work / "workspace.json")
        self._hidden_base = self._still = self._still_by_lead = self._fpg = self._fpg_by_lead = None

    def _plan_hidden(self, dcfg):
        """{sid: lý do}: ảnh trùng hoàn toàn (nếu đã chọn bỏ) rồi mới gom theo cấu hình, để đại diện không bị ẩn cùng nhóm trùng."""
        base = {}
        if self._ws_info().get("exact_dups") == "drop":
            for g in self.exact_info():
                base.update({s: "ảnh trùng hoàn toàn" for s in g[1:]})
        rest = [s for s in self._eligible() if s not in base]
        base.update(dedupe.plan(rest, self.manifest, self.det, dcfg, self.image_path, self.work / "phash_cache.json"))
        return base

    def _base(self):
        if self._hidden_base is None:
            self._hidden_base = self._plan_hidden(self.settings["dedupe"])
        return self._hidden_base

    def hidden(self):
        """{sid: lý do} frame đang bị ẩn khỏi hàng đợi. Frame đã có quyết định nào đó luôn hiện lại."""
        base = self._base()
        if not base:
            return {}
        touched = {r["sample_id"] for r in self.store.rows.values()}
        return {s: why for s, why in base.items() if s not in touched}

    def set_settings(self, cfg):
        old, new = self.settings, settings.clean(cfg)
        self.settings = new
        if new["dedupe"] != old["dedupe"]:
            self._hidden_base = self._still = self._still_by_lead = self._fpg = self._fpg_by_lead = None
        else:
            if new["still"] != old["still"]:
                self._still = self._still_by_lead = self._fpg = self._fpg_by_lead = None
            elif new["fpg"] != old["fpg"]:
                self._fpg = self._fpg_by_lead = None
        if self.settings["still"]["on"]:
            self.sync_still()
        if self.settings["fpg"]["on"]:
            self.sync_fpg()
        return self.sync_small()

    # ---- biển dưới ngưỡng (mục 5 của cấu hình): tự loại để không phải duyệt ----
    def small_why(self, p, bbox, redrawn):
        """Lý do box dưới ngưỡng boxfilter ('' nếu đạt hoặc không bật). Box vẽ lại không xét confidence (đó là box của người duyệt)."""
        cfg = self.settings["boxfilter"]
        if not cfg["auto"]:
            return ""
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        small = not keep_box(w, h, cfg["min_w"], cfg["min_h"], cfg["min_area"])
        low = bool(cfg["min_conf"]) and not redrawn and p.get("conf") is not None and p["conf"] * 100 < cfg["min_conf"]
        return "size+conf" if small and low else "size" if small else "conf" if low else ""

    def sync_small(self):
        """Áp ngưỡng lên mọi biển của detector, kể cả biển đã duyệt: dưới ngưỡng -> false_positive với reason `small:<lý do>` (kèm
        `|was:<trạng thái cũ>` nếu đã có quyết định); biển tự loại mà nay đạt ngưỡng hoặc đã tắt -> trả lại quyết định cũ (hoặc chưa duyệt).
        Không đụng biển vẽ tay, frame đang ẩn, frame không thiên lệch. Trả về số biển đã loại, đã loại trong số đã duyệt, đã trả lại."""
        hid, ch, marked, reviewed, restored = self.hidden(), [], 0, 0, 0
        for sid in self.samples():
            if self.blind(sid) or sid in hid:
                continue
            for i, p in enumerate(self.det[sid]["plates"]):
                pid = plate_id(sid, i)
                row = self.store.get("plate", pid)
                red = bool(row and row["source"] == "redrawn" and row["x1"] != "")
                bbox = [float(row[k]) for k in ("x1", "y1", "x2", "y2")] if red else p["bbox"]
                why, st = self.small_why(p, bbox, red), self.store.status("plate", pid)
                if row and row["reason"].startswith("small:"):
                    if st == "false_positive" and not why:
                        was = row["reason"].partition("|was:")[2]
                        ch.append(("plate", pid, {"status": was, "reason": ""} if was else None))
                        restored += 1
                    elif st == "false_positive" and why != row["reason"][6:].partition("|was:")[0]:
                        ch.append(("plate", pid, {"reason": "small:" + why + row["reason"].partition("|was:")[1] + row["reason"].partition("|was:")[2]}))
                elif why and st != "false_positive":
                    was = "" if st == "pending" else "|was:" + st
                    keep_flag = {"resolved_from_unsure": row["resolved_from_unsure"]} if row else {}     # tự loại không tính là đã giải quyết biển chưa chắc
                    ch.append(("plate", pid, {"sample_id": sid, "status": "false_positive", "reason": "small:" + why + was, **keep_flag}))
                    marked += 1
                    reviewed += bool(was)
        if ch:
            self.store.apply(ch, "small_sync")
        return {"marked": marked, "reviewed": reviewed, "restored": restored}

    def dedupe_preview(self, dcfg):
        """Số frame giữ/ẩn nếu áp cấu hình gom `dcfg` (không áp dụng thật), kèm theo từng video."""
        cfg = settings.clean({"dedupe": dcfg})["dedupe"]
        base = self._plan_hidden(cfg)
        per = {}
        for s in self.samples():
            if self.role[s] != "primary":
                continue
            v = per.setdefault(self.manifest[s]["video_id"], {"video": self.manifest[s]["video_id"], "total": 0, "hidden": 0})
            v["total"] += 1
            v["hidden"] += s in base
        total = sum(v["total"] for v in per.values())
        return {"total": total, "hidden": len(base), "kept": total - len(base), "videos": sorted(per.values(), key=lambda v: v["video"])}

    # ---- cache vector ngoại hình và kết quả gom ----
    def _frame_gray(self, sid):
        if sid in self._img:
            return self._img[sid]
        if sid in self._gray:
            img = self._gray.pop(sid)
            self._gray[sid] = img
            return img
        path = Path(self.image_path(sid))
        if path.exists():
            data = np.fromfile(path, np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        else:
            img = self._frame_img(sid)
        if len(self._gray) >= 32:
            self._gray.pop(next(iter(self._gray)))
        self._gray[sid] = img
        return img

    def _plate_vec(self, sid, bbox):
        key = (sid, bbox[0], bbox[1], bbox[2], bbox[3])
        if key not in self._vecs:
            self._vecs[key] = still._vec(self._frame_gray(sid), bbox)
        return self._vecs[key]

    def _plan_cache_file(self):
        return self.work / f"plan_cache_{self.user}.json"

    def _plan_cache_key(self, kind):
        ws = self._ws_info()
        files = []
        for fn in ("manifest.csv", "assignments.csv", "detections.json"):
            try:
                st = (self.work / fn).stat()
                files.append([st.st_mtime_ns, st.st_size])
            except OSError:
                files.append(None)
        key = {"exact_dups": ws.get("exact_dups", ""), "purged": ws.get("purged", []),
               "images_root": str(self.images_root or ""), "files": files,
               "dedupe": self.settings["dedupe"], "still": self.settings["still"]}
        if kind == "fpg":
            key["fpg"] = self.settings["fpg"]
        return key

    def _read_plan_cache(self):
        p = self._plan_cache_file()
        try:
            return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        except (OSError, ValueError):
            return {}

    def _load_cached_plan(self, kind):
        entry = self._read_plan_cache().get(kind)
        if isinstance(entry, dict) and entry.get("key") == self._plan_cache_key(kind):
            data = entry.get("map")
            if isinstance(data, dict):
                return data
        return None

    def _save_cached_plan(self, kind, mapping):
        try:
            cache = self._read_plan_cache()
            cache[kind] = {"key": self._plan_cache_key(kind), "map": mapping}
            write_json(self._plan_cache_file(), cache)
        except OSError:
            pass

    # ---- gom biển đứng yên: duyệt biển dẫn đầu, các biển theo sau nhận cùng quyết định ----
    def _still_plan(self, cfg, base=None):
        base = self._base() if base is None else base
        sids = [s for s in self._eligible() if s not in base]
        try:
            return still.plan(sids, self.manifest, self.det, cfg, self._frame_img, get_vec=self._plate_vec)
        finally:
            self._gray.clear()

    def still_map(self):
        """{id biển theo sau: id biển dẫn đầu}; rỗng khi tắt."""
        cfg = self.settings["still"]
        if not cfg["on"]:
            return {}
        if self._still is None:
            cached = self._load_cached_plan("still")
            if cached is None:
                cached = self._still_plan(cfg)
                self._save_cached_plan("still", cached)
            self._still = cached
            self._still_by_lead = {}
            for f, lead in self._still.items():
                self._still_by_lead.setdefault(lead, []).append(f)
            self.sync_still()       # biển dẫn đầu đã chốt từ trước (nạp lại, hoặc vừa bật gom): đưa quyết định xuống biển theo sau
        return self._still

    def still_preview(self, scfg, dcfg=None):
        """Số biển theo sau nếu áp `scfg`; `dcfg` là cấu hình gom frame chưa lưu (biển trong frame đã ẩn không cần gom)."""
        cfg = settings.clean({"still": scfg})["still"]
        m = self._still_plan(cfg, self._plan_hidden(settings.clean({"dedupe": dcfg})["dedupe"]) if dcfg else None)
        return {"followers": len(m), "leaders": len(set(m.values())), "plates": sum(len(self.det[s]["plates"]) for s in self._eligible())}

    # ---- gom biển giả theo vị trí: loại biển dẫn đầu thì các biển giống nó ở cùng chỗ cũng bị loại; chỉ N lan, Y/F/U thì biển theo sau quay lại lưới ----
    def _fpg_plan(self, cfg, base=None):
        base = self._base() if base is None else base
        sids = [s for s in self._eligible() if s not in base]
        try:
            return fpgroup.plan(sids, self.manifest, self.det, cfg, self._frame_img, skip=set(self.still_map()), get_vec=self._plate_vec)
        finally:
            self._gray.clear()

    def fpg_map(self):
        """{id biển theo sau: id biển dẫn đầu}; rỗng khi tắt."""
        cfg = self.settings["fpg"]
        if not cfg["on"]:
            return {}
        if self._fpg is None:
            cached = self._load_cached_plan("fpg")
            if cached is None:
                cached = self._fpg_plan(cfg)
                self._save_cached_plan("fpg", cached)
            self._fpg = cached
            self._fpg_by_lead = {}
            for f, lead in self._fpg.items():
                self._fpg_by_lead.setdefault(lead, []).append(f)
            self.sync_fpg()
        return self._fpg

    def fpg_preview(self, fcfg, dcfg=None):
        cfg = settings.clean({"fpg": fcfg})["fpg"]
        m = self._fpg_plan(cfg, self._plan_hidden(settings.clean({"dedupe": dcfg})["dedupe"]) if dcfg else None)
        return {"followers": len(m), "leaders": len(set(m.values())), "plates": sum(len(self.det[s]["plates"]) for s in self._eligible())}

    def _fpg_changes(self, leader):
        """Các biển theo sau còn chưa duyệt của `leader` bị loại cùng, kèm biển đứng yên theo sau chúng."""
        out = []
        self.fpg_map()
        for f in (self._fpg_by_lead or {}).get(leader, []):
            if self.store.status("plate", f) != "pending":
                continue
            out.append(("plate", f, {"sample_id": self._sid_of(f), "status": "false_positive", "reason": f"fp_pos:{leader}"}))
            out += self._follow_changes(f, "false_positive")
        return out

    def sync_fpg(self):
        """Đưa quyết định loại của biển dẫn đầu xuống biển theo sau còn chưa duyệt (vừa bật gom, hoặc nạp lại)."""
        if not self.settings["fpg"]["on"]:
            return 0
        self.fpg_map()
        ch = []
        for lead in sorted(self._fpg_by_lead or {}):
            if self.store.status("plate", lead) == "false_positive":
                ch += self._fpg_changes(lead)
        if ch:
            self.store.apply(ch, "fpg_sync")
        return len(ch)

    def _orig_bbox(self, pid):
        return self.det[self._sid_of(pid)]["plates"][int(pid.rsplit("_p", 1)[1])]["bbox"]

    def _follow_changes(self, leader, status, bbox=None):
        """Thay đổi cho các biển theo sau còn chưa duyệt của `leader`: cùng trạng thái, và cùng box nếu leader được vẽ lại."""
        out = []
        self.still_map()
        for f in (self._still_by_lead or {}).get(leader, []):
            if self.store.status("plate", f) != "pending":
                continue
            row = {"sample_id": self._sid_of(f), "status": status, "reason": f"same_pos:{leader}"}
            if bbox:
                row.update(source="redrawn", x1=bbox[0], y1=bbox[1], x2=bbox[2], y2=bbox[3],
                           note="orig=" + ",".join(str(round(v)) for v in self._orig_bbox(f)))
            out.append(("plate", f, row))
        return out

    def sync_still(self):
        """Đưa quyết định của biển dẫn đầu đã chốt xuống các biển theo sau còn chưa duyệt (khi vừa bật gom, hoặc nạp lại)."""
        ch = []
        for lead in sorted(set(self.still_map().values())):
            row = self.store.get("plate", lead)
            if row and row["status"] in PROPAGATE:
                box = [float(row[k]) for k in ("x1", "y1", "x2", "y2")] if row["source"] == "redrawn" and row["x1"] != "" else None
                ch += self._follow_changes(lead, row["status"], box)
        if ch:
            self.store.apply(ch, "still_sync")
        return len(ch)

    def image_path(self, sid):
        m = self.manifest[sid]
        return str(self.images_root / m["rel_path"]) if self.images_root else m["image_path"]

    def samples(self):
        return sorted(self.role)

    def blind(self, sid):
        return bool(int(self.manifest[sid]["blind"])) or self.role[sid] == "calibration"

    def flags(self, sid):
        if sid not in self._flags:
            m, d = self.manifest[sid], self.det[sid]
            w, h = int(m["width"]), int(m["height"])
            self._flags[sid] = [plate_flags(p, d["plates"], d["vehicles"], w, h) for p in d["plates"]]
        return self._flags[sid]

    def plates(self, sid):
        out = []
        if not self.blind(sid):
            for i, p in enumerate(self.det[sid]["plates"]):
                pid = plate_id(sid, i)
                score, fl = self.flags(sid)[i]
                row = self.store.get("plate", pid)
                bbox, redrawn = p["bbox"], False
                if row and row["source"] == "redrawn" and row["x1"] != "":      # box do người duyệt vẽ lại thay box của detector
                    bbox, redrawn = [float(row[k]) for k in ("x1", "y1", "x2", "y2")], True
                out.append({"id": pid, "bbox": bbox, "orig_bbox": p["bbox"], "redrawn": redrawn, "conf": p.get("conf"),
                            "n_chars": p.get("n_chars"), "track_id": p.get("track_id"),
                            "status": self.store.status("plate", pid), "why": (row or {}).get("reason", ""), "score": score, "flags": fl, "source": "auto",
                            "still": self.still_map().get(pid, ""), "fpg": self._fpg_wait(pid),
                            "fpg_n": len((self._fpg_by_lead or {}).get(pid, [])) if self.fpg_map() else 0})
        for r in self.store.by_sample(sid, "plate"):
            if r["source"] in ("manual", "suggestion"):
                out.append({"id": r["id"], "bbox": [float(r[k]) for k in ("x1", "y1", "x2", "y2")], "conf": None,
                            "n_chars": None, "track_id": None, "status": r["status"] or "keep", "score": 0,
                            "flags": [], "source": r["source"]})
        return out

    def _fpg_wait(self, pid):
        """Biển dẫn đầu nếu `pid` là biển theo sau và biển dẫn đầu còn chưa chốt (biển theo sau chờ); rỗng nếu không."""
        lead = self.fpg_map().get(pid, "")
        return lead if lead and self.store.status("plate", lead) == "pending" else ""

    def _auto_done(self, sid, plates=None):
        """Frame có biển và mọi biển đã chốt Y, N hoặc E: coi như đã duyệt."""
        if self.blind(sid):      # frame ẩn box nháp: phải tự duyệt, vì chưa vẽ đủ biển thì chưa xong
            return False
        pl = self.plates(sid) if plates is None else plates
        return bool(pl) and all(p["status"] in ("keep", "false_positive", "ambiguous") for p in pl)

    def frame_state(self, sid, plates=None):
        """(status, reason, ts, auto). Dòng frame đã lưu luôn thắng (kể cả dòng mở lại có status rỗng); chưa có thì tự suy ra.
        Chỉ dùng để hiển thị và tính tiến độ: xuất dataset và merge vẫn chỉ đọc trạng thái đã lưu."""
        fr = self.store.get("frame", sid)
        if fr:
            return fr["status"], fr["reason"], fr["ts"], False
        if self._auto_done(sid, plates):
            return "approved", "", "", True
        return "", "", "", False

    def suggestions_for(self, sid):
        """Gợi ý box biển bị sót của frame, từ suggestions.json (lệnh `suggest`); đọc lại khi file đổi nên không cần mở lại phiên."""
        f = self.work / "suggestions.json"
        try:
            stamp = f.stat().st_mtime_ns
        except OSError:
            stamp = None
        if stamp != self._sug[0]:
            try:
                self._sug = (stamp, json.loads(f.read_text(encoding="utf-8")) if stamp else {})
            except (OSError, ValueError):
                self._sug = (stamp, {})
        return self._sug[1].get(sid, [])

    def frame_view(self, sid):
        m, d = self.manifest[sid], self.det[sid]
        plates = self.plates(sid)
        active = [p["bbox"] for p in plates if p["status"] in ACTIVE]
        unc = set(uncovered_vehicles(d["vehicles"], active))
        vehicles = []
        for i, v in enumerate(d["vehicles"]):
            vid = vehicle_id(sid, i)
            vehicles.append({"id": vid, "bbox": v["bbox"], "cls": v.get("cls", "car"), "warn": i in unc,
                             "reason": self.store.get("vehicle", vid) and self.store.get("vehicle", vid)["status"] or ""})
        fst, frs, _, fauto = self.frame_state(sid, plates)
        sug = self.suggestions_for(sid)
        return {"sample_id": sid, "w": int(m["width"]), "h": int(m["height"]), "camera": m["camera"],
                "role": self.role[sid], "blind": self.blind(sid), "plates": plates, "vehicles": vehicles,
                "suggestions": sug, "frame_status": fst, "frame_reason": frs, "frame_auto": fauto,
                "blockers": self.blockers(sid, plates, vehicles)}

    def blockers(self, sid, plates=None, vehicles=None):
        plates = self.plates(sid) if plates is None else plates
        if vehicles is None:
            vehicles = self.frame_view(sid)["vehicles"]
        out = []
        for p in plates:
            if p["status"] in ("pending", "unsure", "needs_fix"):
                out.append(f"{p['id']}: {p['status']}")
        out += [f"{v['id']}: xe chưa có box biển, chưa có lý do" for v in vehicles if v["warn"] and not v["reason"]]
        return out

    def grid(self, page, size, order, mode="pending", status=""):
        """mode: pending (chưa duyệt) | done (đã có quyết định) | all; status lọc thêm theo một trạng thái."""
        items, hid = [], self.hidden()
        for sid in self.samples():
            if self.blind(sid) or sid in hid:
                continue
            for p in self.plates(sid):
                if p["source"] != "auto" or ((p["still"] or p["fpg"]) and p["status"] == "pending"):      # biển theo sau chờ biển dẫn đầu
                    continue
                st = p["status"]
                if mode == "pending" and st != "pending" or mode == "done" and st == "pending" or status and st != status:
                    continue
                items.append({**p, "sample_id": sid})
        if order in ("wide", "narrow"):     # box rộng trước: biển giả conf thấp thường là mảng xe to, nên các trang đầu gần như toàn biển giả
            items.sort(key=lambda p: (p["bbox"][2] - p["bbox"][0], p["id"]), reverse=(order == "wide"))
        else:
            items.sort(key=lambda p: (p["score"], -(p["conf"] or 0)), reverse=(order == "desc"))
        return {"total": len(items), "items": items[page * size:(page + 1) * size]}

    def fix_queue(self):
        """Mọi biển đang ở trạng thái Cần sửa (F), theo thứ tự frame, để vẽ lại liền mạch."""
        out = []
        for sid in self.samples():
            for p in self.plates(sid):
                if p["status"] == "needs_fix":
                    out.append({"id": p["id"], "sample_id": sid, "bbox": p["bbox"]})
        return out

    def suggest_box(self, pid):
        """Box gợi ý bằng OpenCV cho biển `pid` (None nếu không tìm được)."""
        sid = self._sid_of(pid)
        p = next((p for p in self.plates(sid) if p["id"] == pid), None)
        if p is None:
            raise ValueError("Không thấy biển này.")
        return {"bbox": refine.refine_box(self._frame_img(sid), p["bbox"]), "old": p["bbox"]}

    def unsure_queue(self):
        return [r["id"] for r in sorted(self.store.rows.values(), key=lambda r: r["id"])
                if r["kind"] == "plate" and r["status"] == "unsure"]

    def plate_detail(self, pid):
        row = next(p for sid in [self._sid_of(pid)] for p in self.plates(sid) if p["id"] == pid)
        sid = self._sid_of(pid)
        view = self.frame_view(sid)
        same_track = []
        if row["track_id"] is not None:
            for s in self.samples():
                if s != sid and self.manifest[s]["video_id"] == self.manifest[sid]["video_id"] and not self.blind(s):
                    same_track += [p["id"] for p in self.plates(s) if p["track_id"] == row["track_id"]]
        return {"plate": row, "frame": view, "same_frame": [p["id"] for p in view["plates"] if p["id"] != pid],
                "same_track": same_track[:8]}

    def _sid_of(self, pid):
        return pid.rsplit("_", 1)[0]

    # ---- hành động ----
    def set_plates(self, ids, status):
        assert status in PLATE_STATUSES, status
        ch = [("plate", i, {"sample_id": self._sid_of(i), "status": status, **({"reason": ""} if (self.store.get("plate", i) or {}).get("reason", "").startswith("small:") else {})})
              for i in ids]       # quyết định của người duyệt thay lý do tự loại
        if status in PROPAGATE:
            for i in ids:
                row = self.store.get("plate", i)
                box = [float(row[k]) for k in ("x1", "y1", "x2", "y2")] if row and row["source"] == "redrawn" and row["x1"] != "" else None
                ch += self._follow_changes(i, status, box)
        if status == "false_positive":
            for i in ids:
                ch += self._fpg_changes(i)
        self.store.apply(ch, "plate")

    def set_vehicle(self, vid, reason):
        assert reason in VEHICLE_REASONS + ("",), reason
        sid = self._sid_of(vid)
        self.store.apply([("vehicle", vid, {"sample_id": sid, "status": reason})], "vehicle")

    def add_manual(self, sid, bbox, source="manual"):
        n = 1 + max([0] + [int(r["id"].rsplit("_m", 1)[1]) for r in self.store.by_sample(sid, "plate") if "_m" in r["id"]])
        x1, y1, x2, y2 = (float(v) for v in bbox)
        row = {"sample_id": sid, "status": "keep", "source": source, "x1": min(x1, x2), "y1": min(y1, y2),
               "x2": max(x1, x2), "y2": max(y1, y2)}
        mid = manual_id(sid, n)
        self.store.apply([("plate", mid, row)], "manual")
        return mid

    def _next_manual_n(self, sid):
        return 1 + max([0] + [int(r["id"].rsplit("_m", 1)[1]) for r in self.store.by_sample(sid, "plate") if "_m" in r["id"]])

    def propagate_manual(self, sid, pid=None, sim=0.78, pad=6):
        """Lan truyền biển vẽ tay (hoặc một biển chỉ định) từ frame `sid` sang mọi frame cùng video có vùng ảnh khớp >= sim
        và chưa có box biển tại vị trí đó. Tất cả gộp chung 1 bước hoàn tác (Z)."""
        if sid not in self.manifest:
            raise ValueError("Không thấy frame này.")
        ref_path = Path(self.image_path(sid))
        if not ref_path.exists():
            raise ValueError("Không thấy ảnh gốc của frame này để so khớp.")
        ref_gray = cv2.imdecode(np.fromfile(ref_path, np.uint8), cv2.IMREAD_GRAYSCALE)
        if ref_gray is None:
            raise ValueError("Không đọc được ảnh gốc của frame này.")
        rh, rw = ref_gray.shape[:2]

        plates = self.plates(sid)
        if pid:
            targets = [p for p in plates if p["id"] == pid]
        else:
            targets = [p for p in plates if p["source"] != "auto" and p["status"] == "keep"]
        if not targets:
            raise ValueError("Chưa có biển vẽ tay ( trạng thái Giữ ) nào trong frame này để lan truyền.")

        tpls = []
        for p in targets:
            x1, y1, x2, y2 = (int(round(v)) for v in p["bbox"])
            x1, x2 = max(0, min(x1, rw)), max(0, min(x2, rw))
            y1, y2 = max(0, min(y1, rh)), max(0, min(y2, rh))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            crop = ref_gray[y1:y2, x1:x2]
            if float(np.std(crop)) < 2.0:
                continue
            tpls.append((p["id"], (x1, y1, x2, y2), crop))
        if not tpls:
            raise ValueError("Box vẽ tay quá nhỏ hoặc ảnh phẳng, không thể so khớp.")

        vid = self.manifest[sid]["video_id"]
        hid = self.hidden()
        cand_sids = [s for s in self.samples() if s != sid and s not in hid and self.manifest[s]["video_id"] == vid]

        # Lọc trước các frame và template chưa có box trùng vị trí (IoU >= 0.35)
        todo = []
        for s in cand_sids:
            existing = [p["bbox"] for p in self.plates(s) if p["status"] in ("pending", "keep", "needs_fix", "unsure", "ambiguous")]
            need_idx = [i for i, (_, bb, _) in enumerate(tpls) if all(iou(bb, eb) < 0.35 for eb in existing)]
            if need_idx:
                p = Path(self.image_path(s))
                if p.exists():
                    todo.append((s, p, existing, need_idx))

        def match_one(item):
            s, path, existing, need_idx = item
            img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is None:
                return s, []
            ih, iw = img.shape[:2]
            hits = []
            cur_boxes = list(existing)
            for idx in need_idx:
                src_id, (x1, y1, x2, y2), tpl = tpls[idx]
                th, tw = tpl.shape[:2]
                rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
                rx2, ry2 = min(iw, x2 + pad), min(ih, y2 + pad)
                roi = img[ry1:ry2, rx1:rx2]
                if roi.shape[0] < th or roi.shape[1] < tw:
                    continue
                res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                if max_val >= sim:
                    nx1, ny1 = float(rx1 + max_loc[0]), float(ry1 + max_loc[1])
                    nbox = [nx1, ny1, nx1 + tw, ny1 + th]
                    if all(iou(nbox, eb) < 0.35 for eb in cur_boxes):
                        cur_boxes.append(nbox)
                        hits.append((src_id, nbox))
            return s, hits

        changes, matched_frames = [], 0
        if todo:
            with ThreadPoolExecutor(max_workers=8) as ex:
                for s, hits in ex.map(match_one, todo):
                    if not hits:
                        continue
                    matched_frames += 1
                    n = self._next_manual_n(s)
                    for src_id, (nx1, ny1, nx2, ny2) in hits:
                        mid = manual_id(s, n)
                        n += 1
                        changes.append(("plate", mid, {
                            "sample_id": s, "status": "keep", "source": "manual",
                            "x1": nx1, "y1": ny1, "x2": nx2, "y2": ny2,
                            "reason": f"prop:{src_id}",
                        }))
        if changes:
            self.store.apply(changes, "propagate_manual")
        return {"added": len(changes), "frames": matched_frames, "plates": len(tpls)}

    def copy_manual_from(self, sid, from_sid=None, pad=4):
        """Chép các biển vẽ tay (Giữ) từ `from_sid` (hoặc frame gần nhất cùng video có biển vẽ tay) sang `sid`."""
        if sid not in self.manifest:
            raise ValueError("Không thấy frame này.")
        vid = self.manifest[sid]["video_id"]
        if not from_sid or from_sid not in self.manifest or from_sid == sid:
            # Tìm frame gần nhất trước đó (hoặc sau đó) trong cùng video có biển vẽ tay
            fi = int(self.manifest[sid]["frame_index"])
            cands = []
            for s in self.samples():
                if s != sid and self.manifest[s]["video_id"] == vid:
                    if any(r["source"] in ("manual", "suggestion") and (r["status"] or "keep") == "keep"
                           for r in self.store.by_sample(s, "plate")):
                        sfi = int(self.manifest[s]["frame_index"])
                        cands.append((0 if sfi < fi else 1, abs(fi - sfi), s))
            if not cands:
                raise ValueError("Chưa có frame nào trong video này có biển vẽ tay để chép sang.")
            from_sid = min(cands)[2]

        src_plates = [p for p in self.plates(from_sid) if p["source"] != "auto" and p["status"] == "keep"]
        if not src_plates:
            raise ValueError("Frame nguồn không có biển vẽ tay nào ở trạng thái Giữ.")

        existing = [p["bbox"] for p in self.plates(sid) if p["status"] in ("pending", "keep", "needs_fix", "unsure", "ambiguous")]
        dst_path, src_path = Path(self.image_path(sid)), Path(self.image_path(from_sid))
        dst_gray = cv2.imdecode(np.fromfile(dst_path, np.uint8), cv2.IMREAD_GRAYSCALE) if dst_path.exists() else None
        src_gray = cv2.imdecode(np.fromfile(src_path, np.uint8), cv2.IMREAD_GRAYSCALE) if src_path.exists() else None

        n = self._next_manual_n(sid)
        changes = []
        for p in src_plates:
            bb = list(p["bbox"])
            if any(iou(bb, eb) >= 0.35 for eb in existing):
                continue
            # Tinh chỉnh tọa độ +-pad px nếu đọc được cả 2 ảnh
            if dst_gray is not None and src_gray is not None:
                sh, sw = src_gray.shape[:2]
                dh, dw = dst_gray.shape[:2]
                x1, y1, x2, y2 = (int(round(v)) for v in bb)
                x1, x2 = max(0, min(x1, sw)), max(0, min(x2, sw))
                y1, y2 = max(0, min(y1, sh)), max(0, min(y2, sh))
                if x2 - x1 >= 4 and y2 - y1 >= 4:
                    tpl = src_gray[y1:y2, x1:x2]
                    rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
                    rx2, ry2 = min(dw, x2 + pad), min(dh, y2 + pad)
                    roi = dst_gray[ry1:ry2, rx1:rx2]
                    if roi.shape[0] >= tpl.shape[0] and roi.shape[1] >= tpl.shape[1] and float(np.std(tpl)) >= 2.0:
                        res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
                        _, max_val, _, max_loc = cv2.minMaxLoc(res)
                        if max_val >= 0.65:
                            nx1, ny1 = float(rx1 + max_loc[0]), float(ry1 + max_loc[1])
                            bb = [nx1, ny1, nx1 + tpl.shape[1], ny1 + tpl.shape[0]]
            if any(iou(bb, eb) >= 0.35 for eb in existing):
                continue
            existing.append(bb)
            mid = manual_id(sid, n)
            n += 1
            changes.append(("plate", mid, {
                "sample_id": sid, "status": "keep", "source": "manual",
                "x1": bb[0], "y1": bb[1], "x2": bb[2], "y2": bb[3],
                "reason": f"copy:{p['id']}",
            }))
        if changes:
            self.store.apply(changes, "copy_manual")
        return {"added": len(changes), "from_sid": from_sid}

    def redraw(self, pid, bbox):
        """Thay box của một biển bằng box vẽ lại và đánh dấu Keep. Box cũ giữ trong cột note để đối chiếu."""
        sid = self._sid_of(pid)
        if sid not in self.manifest:
            raise ValueError("Không thấy biển này.")
        m = self.manifest[sid]
        w, h = int(m["width"]), int(m["height"])
        x1, y1, x2, y2 = (float(v) for v in bbox)
        x1, x2 = sorted((min(max(x1, 0), w), min(max(x2, 0), w)))
        y1, y2 = sorted((min(max(y1, 0), h), min(max(y2, 0), h)))
        if x2 - x1 < 3 or y2 - y1 < 3:
            raise ValueError("Box quá nhỏ (cần tối thiểu 3 pixel mỗi chiều).")
        cur = next((p for p in self.plates(sid) if p["id"] == pid), None)
        if cur is None:
            raise ValueError("Không thấy biển này (frame ẩn box nháp hoặc ID sai).")
        row = {"sample_id": sid, "status": "keep", "x1": x1, "y1": y1, "x2": x2, "y2": y2}
        if cur["source"] == "auto":
            row["source"] = "redrawn"
            old = self.store.get("plate", pid)
            if not (old and old["note"]):       # chỉ ghi box gốc của detector một lần
                row["note"] = "orig=" + ",".join(str(round(v)) for v in cur["orig_bbox"])
        self.store.apply([("plate", pid, row)] + self._follow_changes(pid, "keep", [x1, y1, x2, y2]), "redraw")
        return [x1, y1, x2, y2]

    def delete_plate(self, pid):
        row = self.store.get("plate", pid)
        if row and row["source"] in ("manual", "suggestion"):
            self.store.apply([("plate", pid, None)], "delete")
        else:
            self.set_plates([pid], "false_positive")

    def set_frame(self, sid, status, reason=""):
        if status == "":
            if self._auto_done(sid):       # frame tự duyệt: ghi dòng mở lại để không bị suy ra lại
                self.store.apply([("frame", sid, {"sample_id": sid, "status": "", "reason": "reopened"})], "frame")
            else:
                self.store.apply([("frame", sid, None)], "frame")
            return []
        assert status in FRAME_STATUSES, status
        if status == "approved":
            b = self.blockers(sid)
            if b:
                return b
        self.store.apply([("frame", sid, {"sample_id": sid, "status": status, "reason": reason})], "frame")
        return []

    # ---- ảnh ----
    def _frame_img(self, sid):
        if sid in self._img:
            img = self._img.pop(sid)
            self._img[sid] = img
            return img
        if len(self._img) >= 24:
            self._img.pop(next(iter(self._img)))
        path = Path(self.image_path(sid))
        if path.exists():
            data = np.fromfile(path, np.uint8)   # imdecode vì đường dẫn có ký tự Unicode
            self._img[sid] = cv2.imdecode(data, cv2.IMREAD_COLOR)
        else:       # ảnh gốc đã dọn sau khi verify: nền xám cùng kích thước để bbox và giao diện vẫn hoạt động
            m = self.manifest[sid]
            img = np.full((int(m["height"]), int(m["width"]), 3), 40, np.uint8)
            cv2.putText(img, "anh goc da duoc don (frames/ da xoa)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
            self._img[sid] = img
        return self._img[sid]

    def frame_bytes(self, sid):
        """Ảnh frame cho giao diện: file gốc, hoặc nền xám nếu đã dọn."""
        path = Path(self.image_path(sid))
        if path.exists():
            return path.read_bytes(), None
        return cv2.imencode(".jpg", self._frame_img(sid))[1].tobytes(), "image/jpeg"

    # ---- dọn ảnh gốc sau khi verify ----
    def _image_dirs(self, video_id):
        """Thư mục frames/ và plate_crops/ của video (chỉ nhận khi nằm cạnh plates.json). Không bao giờ trả về thư mục khác."""
        out = []
        for sid in self.samples():
            if self.manifest[sid]["video_id"] != video_id:
                continue
            frames = Path(self.image_path(sid)).parent
            sig = frames.parent
            if frames.name == "frames" and (sig / "plates.json").exists():
                for d in (frames, sig / "plate_crops"):
                    if d.is_dir() and d not in out:
                        out.append(d)
        return out

    @staticmethod
    def _du(d):
        return sum(f.stat().st_size for f in Path(d).rglob("*") if f.is_file())

    def _video_done(self):
        """{video_id: True/False}: mọi frame đã vào dataset hoặc đã verify là không có biển/bị loại, không còn gì chờ xử lý."""
        ds = self.dataset_status()
        ok_reason = ("no_plates_left", "rejected")
        total, good = {}, {}
        for sid in self.samples():
            if self.role.get(sid) == "primary":
                v = self.manifest[sid]["video_id"]
                total[v] = total.get(v, 0) + 1
        for r in ds["exported"]:
            v = self.manifest[r["sample_id"]]["video_id"]
            good[v] = good.get(v, 0) + 1
        for r in ds["not_eligible"]:
            if r["reason"] in ok_reason:
                v = self.manifest[r["sample_id"]]["video_id"]
                good[v] = good.get(v, 0) + 1
        return {v: good.get(v, 0) == n for v, n in total.items()}

    def purgeable(self):
        """Video đã verify xong và đã vào dataset, còn ảnh gốc trên máy: có thể xóa frames/ và plate_crops/ để giải phóng dung lượng."""
        out = []
        for v, ok in sorted(self._video_done().items()):
            if not ok:
                continue
            dirs = self._image_dirs(v)
            size = sum(self._du(d) for d in dirs)
            if size:
                out.append({"video_id": v, "bytes": size, "dirs": [str(d) for d in dirs]})
        return out

    def purge(self, video_ids):
        """Xóa frames/ và plate_crops/ của các video đã verify xong; giữ plates.json, done.json, quyết định duyệt và dataset đã xuất.
        Xuất lại dataset trước khi xóa và kiểm tra lại điều kiện ở phía server."""
        self.export_own()
        done = self._video_done()
        freed, vids, skipped = 0, [], []
        for v in video_ids:
            if not done.get(v):
                skipped.append(v)
                continue
            for d in self._image_dirs(v):
                freed += self._du(d)
                shutil.rmtree(d)
            vids.append(v)
        if vids:
            ws = self.work / "workspace.json"
            info = json.loads(ws.read_text(encoding="utf-8")) if ws.exists() else {}
            info["purged"] = sorted(set(info.get("purged", [])) | set(vids))
            tmp = ws.with_suffix(".tmp")
            tmp.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, ws)
            self._img.clear()
        return {"videos": vids, "skipped": skipped, "freed": freed}

    def crop_jpg(self, pid, pad=0.25, min_w=160, box=True):
        """Crop có thêm nền quanh bbox cho dễ nhìn; box=True vẽ lại đúng bbox thật (xanh lá, viền trắng mỏng)."""
        sid = self._sid_of(pid)
        p = next(p for p in self.plates(sid) if p["id"] == pid)
        img = self._frame_img(sid)
        h, w = img.shape[:2]
        x1, y1, x2, y2 = p["bbox"]
        px, py = (x2 - x1) * pad, (y2 - y1) * pad * 1.5
        x0, y0 = max(0, int(x1 - px)), max(0, int(y1 - py))
        c = img[y0:min(h, int(y2 + py) + 1), x0:min(w, int(x2 + px) + 1)]
        if c.size == 0:
            c = np.zeros((8, 8, 3), np.uint8)
        k = 1.0
        if c.shape[1] < min_w:
            k = min_w / c.shape[1]
            c = cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        if box:     # vẽ sau khi phóng to để nét mảnh, không bị nhòe
            a, b = (round((x1 - x0) * k), round((y1 - y0) * k)), (round((x2 - x0) * k), round((y2 - y0) * k))
            cv2.rectangle(c, a, b, (255, 255, 255), 4)
            cv2.rectangle(c, a, b, (80, 200, 80), 2)
        return cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()

    def crop_raw_png(self, pid):
        """Đúng vùng bbox, không padding, giữ nguyên pixel gốc (PNG để không nén thêm)."""
        sid = self._sid_of(pid)
        p = next(p for p in self.plates(sid) if p["id"] == pid)
        img = self._frame_img(sid)
        h, w = img.shape[:2]
        x1, y1, x2, y2 = p["bbox"]
        c = img[max(0, int(round(y1))):min(h, int(round(y2))), max(0, int(round(x1))):min(w, int(round(x2)))]   # đúng x2-x1, y2-y1 như nhãn YOLO
        if c.size == 0:
            c = np.zeros((8, 8, 3), np.uint8)
        return cv2.imencode(".png", c)[1].tobytes()

    def frames_summary(self):
        """Mỗi frame của người này: trạng thái frame và số biển theo trạng thái (cho hàng đợi và trang Đã xử lý)."""
        out, hid = [], self.hidden()
        for sid in self.samples():
            pl = self.plates(sid)
            fst, frs, fts, fauto = self.frame_state(sid, pl)
            c = {}
            for p in pl:
                c[p["status"]] = c.get(p["status"], 0) + 1
            out.append({"sample_id": sid, "camera": self.manifest[sid]["camera"], "role": self.role[sid],
                        "blind": self.blind(sid), "status": fst, "reason": frs, "ts": fts, "auto": fauto,
                        "counts": c, "dup": hid.get(sid, "")})
        return out

    def thumb_jpg(self, sid, width=360):
        """Ảnh thu nhỏ của frame, vẽ box biển theo màu trạng thái."""
        img = self._frame_img(sid).copy()
        h, w = img.shape[:2]
        col = {"keep": (80, 185, 63), "false_positive": (73, 81, 248), "needs_fix": (34, 153, 210), "unsure": (255, 166, 88),
               "ambiguous": (252, 140, 188), "pending": (255, 255, 255)}
        for p in self.plates(sid):
            x1, y1, x2, y2 = (int(v) for v in p["bbox"])
            cv2.rectangle(img, (x1, y1), (x2, y2), col.get(p["status"], (255, 255, 255)), max(2, w // 400))
        img = cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

    def _explicit_only(self):
        return bool(self.settings.get("export", {}).get("explicit_only", False))

    def export_own(self):
        """Xuất dataset YOLO từ các frame primary đã duyệt xong của người này."""
        from .merge import _load
        info = _load(self.work, self.det, self.manifest, list(self.store.rows.values()))
        items, skipped, waiting, near = [], {}, 0, []
        hid = self.hidden()
        explicit_only = self._explicit_only()
        for sid, i in sorted(info.items()):
            if self.role.get(sid) != "primary" or sid in hid:
                continue
            m = self.manifest[sid]
            why = frame_outcome(i, explicit_only=explicit_only)
            if why:
                skipped[why] = skipped.get(why, 0) + 1
                waiting += len(i["kept"])      # biển Y nằm trong frame chưa đủ điều kiện nên chưa được xuất
                if why == "unresolved":
                    near.append((len(i["unres"]), sid, len(i["kept"])))
                continue
            items.append({"sid": sid, "src": self.image_path(sid), "boxes": [k["bbox"] for k in i["kept"]],
                          "w": int(m["width"]), "h": int(m["height"]), "split_source": m["split_source"],
                          "camera": m["camera"], "exclude_from_test": exclude_from_test(i)})
        res = export_dataset(self.work / f"dataset_{self.user}", items)
        res["skipped"] = skipped
        res["waiting_keep"] = waiting
        res["closest"] = [{"sample_id": sid, "remaining": n, "kept": k} for n, sid, k in sorted(near)[:3]]    # frame gần xong nhất
        res["frames_total"] = len(self.samples()) - len(hid)
        return res

    def dataset_status(self):
        """So quyết định hiện tại với file thật trong dataset_<user>/ để biết frame nào đã vào, cần lưu lại, chưa đủ điều kiện hay thừa."""
        from .merge import _load
        info = _load(self.work, self.det, self.manifest, list(self.store.rows.values()))
        out = self.work / f"dataset_{self.user}"
        imgs = {p.stem: p for p in (out / "images").glob("*") if p.is_file()} if (out / "images").exists() else {}
        labs = {p.stem: p for p in (out / "labels").glob("*.txt")} if (out / "labels").exists() else {}
        has_plate = {r["sample_id"] for r in self.store.rows.values() if r["kind"] == "plate"}
        hid = self.hidden()
        explicit_only = self._explicit_only()
        primary = [sid for sid in self.samples() if self.role.get(sid) == "primary" and sid not in hid]
        exported, need_save, not_eligible, stale, untouched = [], [], [], [], []
        for sid in primary:
            m = self.manifest[sid]
            if sid not in has_plate and not self.store.get("frame", sid):
                untouched.append({"sample_id": sid, "camera": m["camera"], "n_plates": len(self.det[sid]["plates"])})
                if sid in imgs:
                    stale.append({"sample_id": sid, "camera": m["camera"]})
                continue
            i = info.get(sid)
            if i is None:
                continue
            why = frame_outcome(i, explicit_only=explicit_only)
            base = {"sample_id": sid, "camera": m["camera"], "n_boxes": len(i["kept"]), "n_plates": len(self.det[sid]["plates"])}
            if why:
                not_eligible.append({**base, "reason": why, "remaining": len(i["unres"]), "fix": len(i["fix"])})
                if sid in imgs:
                    stale.append({"sample_id": sid, "camera": m["camera"]})
                continue
            exp = yolo_lines([k["bbox"] for k in i["kept"]], int(m["width"]), int(m["height"]))
            if sid not in imgs or sid not in labs:
                need_save.append({**base, "why": "chưa lưu vào dataset"})
            elif labs[sid].read_text(encoding="utf-8") != exp:
                need_save.append({**base, "why": "nhãn đã đổi sau lần lưu trước"})
            else:
                exported.append(base)
        known = set(self.manifest)
        stale += [{"sample_id": sid, "camera": ""} for sid in sorted(set(imgs) | set(labs)) if sid not in known]   # file lạ không thuộc manifest
        return {"dataset_dir": str(out), "frames_total": len(primary), "hidden": len(hid), "untouched": untouched,
                "exported": exported, "need_save": need_save, "not_eligible": not_eligible, "stale": stale}

    def video_progress(self):
        """Tiến độ theo từng video đang nạp: số crop đã chốt (Y/N), còn lại, và số frame đủ điều kiện vào dataset."""
        from .merge import _load
        info = _load(self.work, self.det, self.manifest, list(self.store.rows.values()))
        out, hid = {}, self.hidden()
        explicit_only = self._explicit_only()
        for sid in self.samples():
            if self.role.get(sid) != "primary" or sid in hid:
                continue
            v = out.setdefault(self.manifest[sid]["video_id"], {"frames": 0, "plates": 0, "done": 0, "fix": 0, "unsure": 0,
                                                                  "pending": 0, "ready": 0})
            v["frames"] += 1
            for p in self.plates(sid):
                if p["source"] != "auto":
                    continue
                v["plates"] += 1
                st = p["status"]
                k = "done" if st in ("keep", "false_positive") else "fix" if st == "needs_fix" else \
                    "unsure" if st in ("unsure", "ambiguous") else "pending"
                v[k] += 1
            i = info.get(sid)
            if i is not None and not frame_outcome(i, explicit_only=explicit_only) and (i["kept"] or i["frame"] == "approved"):
                v["ready"] += 1
        return out

    def save_check(self):
        ok, n, bad = self.store.verify()
        pr = self.progress()
        c = pr["plates"]
        manual = sum(1 for r in self.store.rows.values() if r["kind"] == "plate" and r["source"] in ("manual", "suggestion"))
        warn = []
        if c.get("pending"):
            warn.append(f"Còn {c['pending']} crop chưa duyệt")
        if pr["unsure_open"]:
            warn.append(f"Còn {pr['unsure_open']} crop unsure chưa xử lý (merge sẽ từ chối)")
        if pr["frames"].get("todo"):
            warn.append(f"{pr['frames']['todo']} frame chưa đánh dấu ở tab Frame (không bắt buộc nếu đã duyệt ở lưới crop)")
        if not ok:
            warn.append("Dữ liệu trên đĩa KHÔNG khớp bộ nhớ: " + ", ".join(bad[:3]))
        ds = self.export_own()
        if ds["missing_images"]:
            warn.append(f"{len(ds['missing_images'])} frame đủ điều kiện nhưng thiếu file ảnh trên máy (kiểm tra --images-root), chưa vào dataset")
        mtime = self.store.path.stat().st_mtime if self.store.path.exists() else None
        return {"ok": ok, "path": str(self.store.path), "rows": n, "saved_at": mtime, "counts": c, "manual": manual,
                "frames": pr["frames"], "warnings": warn, "dataset": ds,
                "done": not c.get("pending") and not pr["unsure_open"]}

    def progress(self):
        counts, frames, hid = {}, {}, self.hidden()
        for sid in self.samples():
            if sid in hid:
                continue
            pl = self.plates(sid)
            if not self.blind(sid):
                for p in pl:
                    if p["source"] == "auto" and not ((p["still"] or p["fpg"]) and p["status"] == "pending"):
                        counts[p["status"]] = counts.get(p["status"], 0) + 1
            k = self.frame_state(sid, pl)[0] or "todo"
            frames[k] = frames.get(k, 0) + 1
        return {"plates": counts, "frames": frames, "unsure_open": len(self.unsure_queue()), "user": self.user,
                "hidden": len(hid), "still": sum(1 for f in self.still_map() if self.store.status("plate", f) == "pending"),
                "fpg": sum(1 for f in self.fpg_map() if self._fpg_wait(f) and self.store.status("plate", f) == "pending")}
