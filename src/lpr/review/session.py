"""Trạng thái phiên duyệt của một người: gộp manifest, detections, phân công và quyết định."""
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

from .schema import (FRAME_STATUSES, PLATE_STATUSES, VEHICLE_REASONS, manual_id, plate_id, read_csv, vehicle_id)
from .export import exclude_from_test, export_dataset, frame_outcome, yolo_lines
from .scoring import plate_flags, uncovered_vehicles
from .store import ReviewStore

ACTIVE = ("pending", "keep", "needs_fix", "unsure", "ambiguous")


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
        sug = self.work / "suggestions.json"      # gợi ý box từ detector hạ ngưỡng (chuẩn bị ở Colab)
        self.suggestions = json.loads(sug.read_text(encoding="utf-8")) if sug.exists() else {}
        self.store = ReviewStore(self.work / f"review_{user}.csv", user)
        self._flags, self._img = {}, {}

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
                            "status": self.store.status("plate", pid), "score": score, "flags": fl, "source": "auto"})
        for r in self.store.by_sample(sid, "plate"):
            if r["source"] in ("manual", "suggestion"):
                out.append({"id": r["id"], "bbox": [float(r[k]) for k in ("x1", "y1", "x2", "y2")], "conf": None,
                            "n_chars": None, "track_id": None, "status": r["status"] or "keep", "score": 0,
                            "flags": [], "source": r["source"]})
        return out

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
        fr = self.store.get("frame", sid)
        sug = self.suggestions.get(sid, [])
        return {"sample_id": sid, "w": int(m["width"]), "h": int(m["height"]), "camera": m["camera"],
                "role": self.role[sid], "blind": self.blind(sid), "plates": plates, "vehicles": vehicles,
                "suggestions": sug, "frame_status": fr["status"] if fr else "", "frame_reason": fr["reason"] if fr else "",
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
        items = []
        for sid in self.samples():
            if self.blind(sid):
                continue
            for p in self.plates(sid):
                if p["source"] != "auto":
                    continue
                st = p["status"]
                if mode == "pending" and st != "pending" or mode == "done" and st == "pending" or status and st != status:
                    continue
                items.append({**p, "sample_id": sid})
        items.sort(key=lambda p: (p["score"], -(p["conf"] or 0)), reverse=(order == "desc"))
        return {"total": len(items), "items": items[page * size:(page + 1) * size]}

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
        self.store.apply([("plate", i, {"sample_id": self._sid_of(i), "status": status}) for i in ids], "plate")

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
        self.store.apply([("plate", pid, row)], "redraw")
        return [x1, y1, x2, y2]

    def delete_plate(self, pid):
        row = self.store.get("plate", pid)
        if row and row["source"] in ("manual", "suggestion"):
            self.store.apply([("plate", pid, None)], "delete")
        else:
            self.set_plates([pid], "false_positive")

    def set_frame(self, sid, status, reason=""):
        if status == "":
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
        if sid not in self._img:
            if len(self._img) > 12:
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
        out = []
        for sid in self.samples():
            fr = self.store.get("frame", sid)
            c = {}
            for p in self.plates(sid):
                c[p["status"]] = c.get(p["status"], 0) + 1
            out.append({"sample_id": sid, "camera": self.manifest[sid]["camera"], "role": self.role[sid],
                        "blind": self.blind(sid), "status": fr["status"] if fr else "", "reason": fr["reason"] if fr else "",
                        "ts": fr["ts"] if fr else "", "counts": c})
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

    def export_own(self):
        """Xuất dataset YOLO từ các frame primary đã duyệt xong của người này."""
        from .merge import _load
        info = _load(self.work, self.det, self.manifest, list(self.store.rows.values()))
        items, skipped, waiting, near = [], {}, 0, []
        for sid, i in sorted(info.items()):
            if self.role.get(sid) != "primary":
                continue
            m = self.manifest[sid]
            why = frame_outcome(i)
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
        res["frames_total"] = len(self.samples())
        return res

    def dataset_status(self):
        """So quyết định hiện tại với file thật trong dataset_<user>/ để biết frame nào đã vào, cần lưu lại, chưa đủ điều kiện hay thừa."""
        from .merge import _load
        info = _load(self.work, self.det, self.manifest, list(self.store.rows.values()))
        out = self.work / f"dataset_{self.user}"
        imgs = {p.stem: p for p in (out / "images").glob("*") if p.is_file()} if (out / "images").exists() else {}
        labs = {p.stem: p for p in (out / "labels").glob("*.txt")} if (out / "labels").exists() else {}
        has_plate = {r["sample_id"] for r in self.store.rows.values() if r["kind"] == "plate"}
        primary = [sid for sid in self.samples() if self.role.get(sid) == "primary"]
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
            why = frame_outcome(i)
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
        return {"dataset_dir": str(out), "frames_total": len(primary), "untouched": untouched, "exported": exported,
                "need_save": need_save, "not_eligible": not_eligible, "stale": stale}

    def video_progress(self):
        """Tiến độ theo từng video đang nạp: số crop đã chốt (Y/N), còn lại, và số frame đủ điều kiện vào dataset."""
        from .merge import _load
        info = _load(self.work, self.det, self.manifest, list(self.store.rows.values()))
        out = {}
        for sid in self.samples():
            if self.role.get(sid) != "primary":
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
            if i is not None and not frame_outcome(i) and (i["kept"] or i["frame"] == "approved"):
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
        counts = {}
        for sid in self.samples():
            if not self.blind(sid):
                for p in self.plates(sid):
                    if p["source"] == "auto":
                        counts[p["status"]] = counts.get(p["status"], 0) + 1
        frames = {}
        for sid in self.samples():
            fr = self.store.get("frame", sid)
            k = fr["status"] if fr else "todo"
            frames[k] = frames.get(k, 0) + 1
        return {"plates": counts, "frames": frames, "unsure_open": len(self.unsure_queue()), "user": self.user}
