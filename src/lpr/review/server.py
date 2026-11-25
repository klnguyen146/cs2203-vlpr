"""Server local (stdlib) cho giao diện duyệt; chỉ nghe 127.0.0.1.

Server giữ một "phiên hiện tại" (thư mục dữ liệu đang duyệt) có thể đổi ngay trên giao diện; chưa nạp thư mục nào thì
chạy ở chế độ thiết lập, chỉ phục vụ việc chọn và nạp thư mục.
"""
import json
import mimetypes
import signal
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import settings, team, workspace
from . import boxfilter
from .boxfilter import filter_dataset
from .fetch import FetchError, Job, browse, drive_browse, drive_preview, fetch_folder, fetch_folders, rclone_status
from .lock import LockError, acquire
from .pick import pick_folder
from .report import write_unsure_report
from .schema import DEFAULT_WORK, OUTPUT_DIR, RULE_VERSION
from .session import Session
from .suggest import owners, run_subprocess

STATIC = Path(__file__).parent / "static"
DEFAULT_DEST = Path(__file__).resolve().parents[3] / "data" / "stage2"      # nơi tải mặc định khi lấy từ Drive
NO_SESSION_OK = ("/", "/index.html", "/api/state", "/api/browse", "/api/drive-browse", "/api/drive-preview", "/api/rclone", "/api/workspaces", "/api/job",
                 "/api/pick-folder", "/api/open-folder", "/api/team", "/api/team/git", "/api/settings", "/api/dataset-filter", "/api/dataset-mark",
                 "/api/flt/datasets", "/api/flt/frames", "/api/flt/save", "/api/flt/edit", "/api/flt/dedupe", "/flt-img", "/flt-thumb")


class Holder:
    """Phiên hiện tại (có thể chưa có) và tác vụ nền nạp thư mục."""

    def __init__(self, user):
        self.user, self.S, self.lock, self.port, self.cli_root, self.resume_note = user, None, None, 0, None, ""
        self.job = Job()

    def open(self, path, images_root=None):
        path = Path(path)
        if not (path / "manifest.csv").exists():
            raise ValueError(f"Thư mục kết quả không hợp lệ (thiếu manifest.csv): {path}")
        if images_root is None:     # thư mục ảnh đã nhớ không có trên máy này (hoặc bộ dựng bằng dòng lệnh): dùng --images-root
            ws = path / "workspace.json"
            try:
                saved = json.loads(ws.read_text(encoding="utf-8")).get("stage2") if ws.exists() else None
            except (OSError, ValueError):
                saved = None
            if not saved or not Path(saved).is_dir():
                images_root = self.cli_root
        lk = acquire(path, self.user)
        try:
            S = Session(path, self.user, images_root)
        except BaseException:
            lk.release()
            raise
        old, old_lk = self.S, self.lock
        self.S, self.lock = S, lk
        lk.set_port(self.port)
        workspace.remember(self.user, path.name)
        if old:
            write_unsure_report(old.work, self.user)
        if old_lk and old_lk.path != lk.path:     # nạp lại cùng thư mục: hai khóa cùng một file, không nhả nhầm
            old_lk.release()

    def close(self):
        if self.S:
            write_unsure_report(self.S.work, self.user)
        if self.lock:
            self.lock.release()


def make_handler(H_):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype="application/json", code=200):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _local_only(self):
            """Chặn trang web khác gọi vào server qua trình duyệt (CSRF) và DNS rebinding: Host và Origin phải là của chính server."""
            hosts = {f"127.0.0.1:{H_.port}", f"localhost:{H_.port}"}
            origin = self.headers.get("Origin")
            if self.headers.get("Host", "") not in hosts or (origin and origin not in {f"http://{h}" for h in hosts}):
                self._send({"error": "forbidden", "message": "Chỉ chấp nhận yêu cầu từ chính giao diện của công cụ."}, code=403)
                return False
            return True

        def _guard(self, p):
            """Trả về phiên hiện tại; gửi lỗi 409 và trả None nếu route cần phiên mà chưa mở bộ dữ liệu."""
            S = H_.S
            if S is None and p not in NO_SESSION_OK:
                self._send({"error": "no_session", "message": "Chưa nạp thư mục dữ liệu nào."}, code=409)
            return S

        def _flt_get(self, p, q):
            """Trang Lọc box: liệt kê dataset trong output/, xem frame kèm box, phục vụ ảnh; không cần phiên duyệt."""
            if p == "/api/flt/datasets":
                root = OUTPUT_DIR.resolve()
                return self._send({"items": [{"ds": d.relative_to(root).as_posix(), "labels": sum(1 for _ in (d / "labels").glob("*.txt")),
                                              "markable": team.is_markable(H_.user, d), "included": team.is_included(H_.user, d)}
                                             for d in boxfilter.list_datasets(root)]})
            try:
                ds = boxfilter.resolve(q.get("ds", ""))
                if p == "/api/flt/frames":
                    th = {k: max(0.0, float(q.get(k) or 0)) for k in ("min_w", "min_h", "min_area", "min_conf")}
                    return self._send(boxfilter.frames_page(ds, th, q.get("only", "small"), max(0, int(q.get("page") or 0)),
                                                            min(100, max(1, int(q.get("size") or 24))), q.get("fresh") == "1"))
                f = next((f for f in boxfilter.load_dataset(ds) if f["sid"] == q.get("sid")), None)    # tra theo sample_id, không nhận đường dẫn từ client
                if f is None:
                    return self._send({"error": "not found"}, code=404)
                if p == "/flt-thumb":
                    return self._send(boxfilter.thumb_bytes(f["img"]), "image/jpeg")
                return self._send(f["img"].read_bytes(), mimetypes.guess_type(f["img"].name)[0] or "image/jpeg")
            except (ValueError, TypeError) as e:
                return self._send({"error": str(e)}, code=400)

        def do_GET(self):
            if not self._local_only():
                return
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            p = u.path
            S = self._guard(p)
            if S is None and p not in NO_SESSION_OK:
                return
            if p == "/api/drive-preview":       # gọi rclone vài giây: không giữ khóa phiên duyệt
                try:
                    return self._send(drive_preview(q.get("remote"), q.get("shared") == "1", float(q.get("r") or 0.5)))
                except FetchError as e:
                    return self._send({"error": str(e)}, code=400)
                except ValueError as e:
                    return self._send({"error": str(e)}, code=400)
            try:
                with (S.store.lock if S else nullcontext()):
                    if p in ("/", "/index.html"):
                        return self._send((STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
                    if p == "/api/state":
                        return self._send({"user": H_.user, "has_session": S is not None, "rule_version": RULE_VERSION,
                                           "workspace": S.work.name if S else None, "output_dir": str(workspace.OUTPUT), "resume_note": H_.resume_note,
                                           "default_dest": str(DEFAULT_DEST)})
                    if p == "/api/workspaces":
                        return self._send({"items": workspace.list_workspaces(H_.user),
                                           "current": S.work.name if S else None, "output_dir": str(workspace.OUTPUT)})
                    if p == "/api/settings":
                        return self._send({"settings": S.settings if S else settings.load(H_.user), "defaults": settings.DEFAULTS,
                                           "hidden": len(S.hidden()) if S else 0})
                    if p == "/api/dedupe-preview":
                        return self._send(S.dedupe_preview({k: (v if k == "mode" else int(v)) for k, v in q.items()}))
                    if p == "/api/still-preview":
                        return self._send(S.still_preview({k: int(v) for k, v in q.items() if not k.startswith("d_")},
                                                           {k[2:]: (v if k == "d_mode" else int(v)) for k, v in q.items() if k.startswith("d_")} or None))
                    if p == "/api/fpg-preview":
                        return self._send(S.fpg_preview({k: int(v) for k, v in q.items() if not k.startswith("d_")},
                                                         {k[2:]: (v if k == "d_mode" else int(v)) for k, v in q.items() if k.startswith("d_")} or None))
                    if p == "/api/exact-dups":
                        return self._send(S.exact_state())
                    if p == "/api/fixqueue":
                        return self._send({"items": S.fix_queue()})
                    if p == "/api/suggest-box":
                        return self._send(S.suggest_box(q.get("id", "")))
                    if p == "/api/job":
                        return self._send(H_.job.state())
                    if p == "/api/browse":
                        return self._send(browse(q.get("path")))
                    if p == "/api/team/git":
                        return self._send(team.git_state(H_.user))
                    if p == "/api/team":
                        return self._send(team.overview(H_.user, team.progress_of(S) if S else None))
                    if p.startswith("/api/flt/") or p in ("/flt-img", "/flt-thumb"):
                        return self._flt_get(p, q)
                    if p == "/api/drive-browse":
                        return self._send(drive_browse(q.get("remote"), q.get("shared") == "1"))
                    if p == "/api/rclone":
                        return self._send(rclone_status())
                    if p == "/api/config":
                        return self._send({"user": S.user, "workspace": S.work.name, "rule_version": RULE_VERSION,
                                           **S.progress()})
                    if p == "/api/grid":
                        return self._send(S.grid(int(q.get("page", 0)), int(q.get("size", 40)), q.get("order", "desc"),
                                                 q.get("filter", "pending"), q.get("status", "")))
                    if p == "/api/dataset":
                        return self._send(S.dataset_status())
                    if p == "/api/unsure":
                        return self._send(S.unsure_queue())
                    if p == "/api/frames":
                        return self._send(S.frames_summary())
                    if p.startswith("/api/frame/"):
                        return self._send(S.frame_view(p[11:]))
                    if p.startswith("/api/plate/"):
                        return self._send(S.plate_detail(p[11:]))
                    if p == "/api/report":
                        return self._send({"path": str(write_unsure_report(S.work, S.user))})
                    if p.startswith("/raw/"):
                        return self._send(S.crop_raw_png(p[5:].removesuffix(".png")), "image/png")
                    if p.startswith("/crop/"):
                        return self._send(S.crop_jpg(p[6:].removesuffix(".jpg"), box=q.get("box", "1") != "0"), "image/jpeg")
                    if p.startswith("/thumb/"):
                        return self._send(S.thumb_jpg(p[7:].removesuffix(".jpg")), "image/jpeg")
                    if p.startswith("/img/"):
                        path = S.image_path(p[5:])       # tra theo sample_id, không nhận đường dẫn từ client
                        data, forced = S.frame_bytes(p[5:])
                        return self._send(data, forced or mimetypes.guess_type(path)[0] or "image/jpeg")
                    if p == "/api/purge":
                        return self._send({"items": S.purgeable()})
                self._send({"error": "not found"}, code=404)
            except Exception as e:      # báo lỗi về UI thay vì rớt kết nối
                self._send({"error": repr(e)}, code=500)

        def do_POST(self):
            if not self._local_only():
                return
            p = urlparse(self.path).path
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except ValueError:
                return self._send({"error": "Nội dung yêu cầu không phải JSON hợp lệ."}, code=400)
            if p == "/api/pick-folder":     # hộp thoại có thể mở rất lâu: không giữ khóa lưu kết quả
                return self._send(pick_folder(body.get("start", ""), body.get("prompt", "Chọn thư mục")))
            if p in ("/api/open-folder", "/api/suggest-run"):
                return self._workspace_action(p, body)
            if p == "/api/settings":
                cfg = settings.save(H_.user, body.get("settings"))
                if H_.S:
                    with H_.S.store.lock:
                        sm = H_.S.set_settings(cfg)
                        return self._send({"settings": cfg, "hidden": len(H_.S.hidden()), "small_marked": sm["marked"],
                                           "small_reviewed": sm["reviewed"], "small_restored": sm["restored"]})
                return self._send({"settings": cfg, "hidden": 0})
            if p == "/api/flt/save":     # sao chép dataset đã lọc sang thư mục người dùng chọn, giữ cấu trúc <video>/dataset_<user>/
                try:
                    th = {k: max(0.0, float(body.get(k) or 0)) for k in ("min_w", "min_h", "min_area", "min_conf")}
                    dest = str(body.get("dest") or "").strip()
                    if not dest and not in_output:
                        return self._send({"error": "Chưa chọn thư mục đích."}, code=400)
                    if dest and Path(dest).expanduser().is_file():
                        return self._send({"error": "Thư mục đích là một file."}, code=400)
                    in_output = bool(body.get("in_output"))      # thay thẳng dataset_<user>/ trong output/ bằng bản đã lọc
                    if in_output:
                        d = boxfilter.resolve(body.get("ds", ""))
                        if not team.is_markable(H_.user, d):
                            return self._send({"error": "Chỉ lưu vào output cho dataset do bạn xuất (dataset_" + H_.user + ")."}, code=400)
                        dss = [d]
                        ov = {str(k): {str(i): v for i, v in x.items() if v in ("keep", "drop")}
                              for k, x in (body.get("overrides") or {}).items() if isinstance(x, dict)}
                    elif body.get("all"):
                        dss, ov = [d for d in boxfilter.list_datasets() if team.is_included(H_.user, d)], {}      # chỉ dataset đã đánh dấu Lấy; chỉnh tay chỉ có nghĩa với một dataset
                    else:
                        dss = [boxfilter.resolve(body.get("ds", ""))]
                        ov = {str(k): {str(i): v for i, v in d.items() if v in ("keep", "drop")}
                              for k, d in (body.get("overrides") or {}).items() if isinstance(d, dict)}
                    if not any(th.values()) and not any(ov.values()):
                        return self._send({"error": "Cần ít nhất một ngưỡng lớn hơn 0 hoặc một box chọn thủ công."}, code=400)
                    if in_output:
                        r = boxfilter.overwrite_dataset(dss[0], keep_empty=bool(body.get("keep_empty")), overrides=ov, **th)
                        return self._send({"results": [r], "edited": r["out"]})
                    results = []
                    for d in dss:
                        r = filter_dataset(d, keep_empty=bool(body.get("keep_empty")), out=boxfilter.dest_for(d, dest), overrides=ov, **th)
                        results.append(r)
                    train = boxfilter.write_train_yaml(dest)
                    return self._send({"results": results, "dest": str(Path(dest).expanduser().resolve()), "yaml": train["yaml"],
                                       "yaml_datasets": train["datasets"]})
                except (ValueError, TypeError, OSError) as e:
                    return self._send({"error": str(e)}, code=400)
            if p == "/api/flt/dedupe":      # bỏ box trùng 100% trong dataset_<user>/ của output/, ghi đè tại chỗ
                try:
                    d = boxfilter.resolve(body.get("ds", ""))
                    if not team.is_markable(H_.user, d):
                        return self._send({"error": "Chỉ lọc được dataset do bạn xuất (dataset_" + H_.user + ")."}, code=400)
                    return self._send(boxfilter.dedupe_dataset(d))
                except (ValueError, TypeError, OSError) as e:
                    return self._send({"error": str(e)}, code=400)
            if p == "/api/flt/edit":      # sửa nhãn một frame ngay trong dataset_<user>/ của output/
                try:
                    d = boxfilter.resolve(body.get("ds", ""))
                    if not team.is_markable(H_.user, d):
                        return self._send({"error": "Chỉ sửa được dataset do bạn xuất (dataset_" + H_.user + ")."}, code=400)
                    bx = body.get("boxes")
                    if not isinstance(bx, list) or not all(isinstance(b, list) and len(b) == 4 for b in bx):
                        return self._send({"error": "boxes phải là danh sách [x1,y1,x2,y2]."}, code=400)
                    return self._send(boxfilter.edit_frame(d, str(body.get("sid", "")), bx))
                except (ValueError, TypeError, OSError) as e:
                    return self._send({"error": str(e)}, code=400)
            if p == "/api/dataset-mark":      # đánh dấu dataset sẽ lấy / bỏ: {include: bool, workspaces: [tên] hoặc bỏ trống = tất cả}
                ws = body.get("workspaces")
                if ws is not None and not (isinstance(ws, list) and all(isinstance(x, str) for x in ws)):
                    return self._send({"error": "workspaces phải là danh sách tên."}, code=400)
                st = body.get("status")
                if st is not None and st not in ("take", "drop", "unseen"):
                    return self._send({"error": "status phải là take, drop hoặc unseen."}, code=400)
                team.set_marks(H_.user, st if st is not None else bool(body.get("include")), ws)
                return self._send({"datasets": team.datasets(H_.user)})
            if p == "/api/dataset-filter":      # chỉ nhận dataset của người này đã liệt kê, không nhận đường dẫn tùy ý từ client
                dss = team.datasets(H_.user)
                mine = {d["path"] for d in dss}
                paths = [body["path"]] if body.get("path") else sorted(d["path"] for d in dss if d["included"])      # không chỉ định: chỉ dataset đã đánh dấu "lấy"
                if not paths:
                    return self._send({"error": "Chưa tick Lấy dataset nào."}, code=400)
                if any(x not in mine for x in paths):
                    return self._send({"error": "Không phải dataset của bạn."}, code=400)
                try:
                    th = {k: max(0.0, float(body.get(k) or 0)) for k in ("min_w", "min_h", "min_area", "min_conf")}
                except (TypeError, ValueError):
                    return self._send({"error": "Ngưỡng phải là số."}, code=400)
                if not any(th.values()):
                    return self._send({"error": "Cần ít nhất một ngưỡng lớn hơn 0."}, code=400)
                keep_empty = bool(body.get("keep_empty"))
                if body.get("dry_run"):
                    return self._send({"results": [filter_dataset(x, keep_empty=keep_empty, dry_run=True, **th) for x in paths]})
                try:      # ghi đè thẳng dataset trong output/ (qua thư mục tạm, lỗi giữa chừng không làm hỏng bản cũ)
                    return self._send({"results": [boxfilter.overwrite_dataset(x, keep_empty=keep_empty, **th) for x in paths]})
                except (ValueError, OSError) as e:
                    return self._send({"error": str(e)}, code=400)
            if p.startswith("/api/team/"):
                try:
                    if p == "/api/team/sync":
                        res = team.sync(body.get("remote", ""), bool(body.get("shared")), body.get("users") or ["A", "B"], body.get("names"),
                                        body.get("folder") if body.get("mode") == "local" else None)
                    elif p == "/api/team/assign":
                        team.assign(body.get("name", ""), body.get("owner", ""))
                        res = {"ok": True}
                    elif p == "/api/team/mark":
                        team.mark(body.get("names"), body.get("field", ""), bool(body.get("value")))
                        res = {"ok": True}
                    elif p == "/api/team/import":
                        res = team.import_file(body.get("data"), H_.user)
                    else:
                        return self._send({"error": "not found"}, code=404)
                    return self._send(res)
                except ValueError as e:
                    return self._send({"error": str(e)}, code=400)
            S = self._guard(p)
            if S is None:
                return
            try:
                with S.store.lock:
                    if p == "/api/plate":
                        S.set_plates(body["ids"], body["status"])
                    elif p == "/api/exact-dups":
                        if body.get("decision") not in ("drop", "keep"):
                            return self._send({"error": "decision phải là drop hoặc keep"}, code=400)
                        S.set_exact(body["decision"])
                        return self._send(S.exact_state())
                    elif p == "/api/vehicle":
                        S.set_vehicle(body["id"], body["reason"])
                    elif p == "/api/manual":
                        return self._send({"id": S.add_manual(body["sample_id"], body["bbox"], body.get("source", "manual"))})
                    elif p == "/api/propagate-manual":
                        try:
                            return self._send(S.propagate_manual(body["sample_id"], body.get("id"), float(body.get("sim", 0.78))))
                        except ValueError as e:
                            return self._send({"error": str(e)}, code=400)
                    elif p == "/api/copy-manual":
                        try:
                            return self._send(S.copy_manual_from(body["sample_id"], body.get("from_sid")))
                        except ValueError as e:
                            return self._send({"error": str(e)}, code=400)
                    elif p == "/api/redraw":
                        try:
                            return self._send({"bbox": S.redraw(body["id"], body["bbox"])})
                        except (ValueError, StopIteration) as e:
                            return self._send({"error": str(e) or "Không thấy biển này."}, code=400)
                    elif p == "/api/delete":
                        S.delete_plate(body["id"])
                    elif p == "/api/frame":
                        b = S.set_frame(body["sample_id"], body["status"], body.get("reason", ""))
                        if b:
                            return self._send({"blockers": b}, code=409)
                    elif p == "/api/purge":
                        return self._send(S.purge([str(v) for v in body.get("videos", [])]))
                    elif p == "/api/save":
                        res = S.save_check()
                        try:
                            team.save_mine(H_.user, team.progress_of(S))      # ghi tiến độ vào team/ để người kia nhận qua git
                        except OSError:
                            pass
                        return self._send(res)
                    elif p == "/api/undo":
                        return self._send({"ok": S.store.undo()})
                    else:
                        return self._send({"error": "not found"}, code=404)
                self._send({"ok": True})
            except Exception as e:
                self._send({"error": repr(e)}, code=500)

        def _suggest_action(self, body):
            """Chạy suggest (best.pt) nền cho các video đã nạp của người dùng; giao diện đọc lại suggestions.json khi mở frame."""
            names = [str(n) for n in body.get("workspaces") or []]
            dirs = [workspace.OUTPUT / n for n in names]
            if not dirs or any(Path(n).name != n or not (d / "manifest.csv").exists() for n, d in zip(names, dirs)):
                return self._send({"error": "Chưa có video nào để chạy gợi ý -- nạp thư mục video trước."}, code=400)

            def run(log):
                S = H_.S
                out = []
                for n, d in zip(names, dirs):
                    log(f"== {n}")
                    root = S.images_root if S and S.work == d else None
                    for u in owners(d):     # lần lượt từng người dùng (A, B...) để frame của ai cũng có gợi ý
                        log(f"-- user {u}")
                        out.append(f"{n} / {u}: {run_subprocess(d, u, log, root)}")
                return {"summary": out}

            self._send({"started": H_.job.start(run)})

        def _workspace_action(self, p, body):
            if p == "/api/suggest-run":
                return self._suggest_action(body)
            try:
                def run(log):
                    if body.get("mode") == "drive":     # tải thư mục từ Drive về máy rồi nạp; lỗi thì dùng thư mục local dự phòng
                        fallback = body.get("fallback", "").strip()
                        try:
                            remotes = [str(r).strip() for r in body.get("remotes") or [] if str(r).strip()]
                            if remotes:
                                folder = fetch_folders(remotes, body.get("dest", "").strip(), bool(body.get("shared")), log)
                            else:
                                folder = fetch_folder(body.get("remote", "").strip(), body.get("dest", "").strip(),
                                                      bool(body.get("shared")), log)
                        except (FetchError, OSError) as e:
                            log(f"LỖI: {e}")
                            if not fallback:
                                raise
                            log(f"Chuyển sang thư mục local dự phòng: {fallback}")
                            folder = fallback
                    else:
                        folder = body.get("folder", "").strip()
                    res = workspace.from_folder(folder, H_.user, log)
                    new = team.register([n.rsplit("-", 1)[0] for n in res.get("workspaces") or [res["name"]]])     # video mới thì giao người phụ trách
                    if new:
                        log("Video mới, đã giao người phụ trách: " + ", ".join(f"{n} → {o}" for n, o in sorted(new.items())))
                    log("Đang mở...")
                    H_.open(res["path"])
                    return res

                self._send({"started": H_.job.start(run)})
            except (ValueError, KeyError, LockError) as e:
                self._send({"error": str(e)}, code=400)
            except Exception as e:
                self._send({"error": repr(e)}, code=500)

    return H


def serve(work, user, port=8765, images_root=None):
    holder = Holder(user)
    holder.cli_root = images_root
    work = Path(work)
    if (work / "manifest.csv").exists():
        try:
            holder.open(work, images_root)
        except LockError as e:
            raise SystemExit(str(e))
    if not holder.S and work.resolve() == DEFAULT_WORK.resolve():      # chưa chỉ định thư mục: tiếp tục thư mục đang làm dở
        target, holder.resume_note = workspace.resume_target(user)
        if target:
            try:
                holder.open(target)
                print(f"Tiếp tục thư mục đang làm dở: {target.name}")
            except (LockError, ValueError) as e:
                holder.resume_note = f"Không tự mở lại '{target.name}': {e}"
        if holder.resume_note:
            print(holder.resume_note)
    for p in range(port, port + 20):    # cổng bận (vd server cũ chưa tắt) thì thử cổng kế tiếp
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", p), make_handler(holder))
            break
        except OSError:
            continue
    else:
        raise SystemExit(f"Không mở được cổng nào trong {port}-{port + 19}.")
    holder.port = p
    if holder.lock:
        holder.lock.set_port(p)
    signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(SystemExit(0)))   # để finally/atexit chạy khi `kill`
    info = f"user {user}, {len(holder.S.samples())} frame" if holder.S else f"user {user}, chưa nạp thư mục: chọn ở tab Dữ liệu"
    print(f"Review tool: http://127.0.0.1:{p}  ({info})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        holder.close()
