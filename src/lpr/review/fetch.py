"""Lấy dữ liệu Stage 2 về máy: từ Google Drive (rclone) hoặc từ một thư mục local; Drive lỗi thì dùng thư mục local dự phòng.

Hai giai đoạn: `meta` (chỉ plates.json + done.json, nhẹ, trước khi build) và `images` (chỉ ảnh frame còn thiếu theo manifest).
Đường dẫn trong dest giữ nguyên cấu trúc <video>/<signature>/... của thư mục gốc Stage 2.
"""
import base64
import hashlib
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

META_FILES = ("plates.json", "done.json")


class FetchError(Exception):
    pass


def rclone_status():
    """Máy đã cài rclone chưa, phiên bản và các remote đã cấu hình (tên remote, không đọc token)."""
    exe = shutil.which("rclone")
    if not exe:
        return {"installed": False, "version": "", "remotes": []}
    def run(*a):
        try:
            return subprocess.run([exe, *a], capture_output=True, text=True, timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            return ""
    ver = (run("version").splitlines() or [""])[0]
    return {"installed": True, "version": ver, "remotes": [r for r in run("listremotes").split() if r]}


def browse(path=None):
    """Liệt kê thư mục con (không liệt kê file) để chọn thư mục trên giao diện; chỉ phục vụ máy chạy server."""
    p = Path(path).expanduser() if path else Path.home()
    try:
        p = p.resolve()
    except OSError:
        p = Path.home()
    if not p.is_dir():
        p = p.parent if p.parent.is_dir() else Path.home()
    dirs, err = [], ""
    try:
        for c in sorted(p.iterdir(), key=lambda x: x.name.lower()):
            try:
                if not c.name.startswith(".") and c.is_dir():
                    dirs.append(c.name)
            except OSError:
                pass
    except OSError as e:
        err = str(e)
    stage2 = False      # có vẻ là thư mục gốc Stage 2: <video>/<signature>/plates.json
    for d in dirs[:30]:
        try:
            if any((sub / "plates.json").exists() for sub in list((p / d).iterdir())[:5]):
                stage2 = True
                break
        except OSError:
            pass
    return {"path": str(p), "parent": str(p.parent) if p.parent != p else None, "dirs": dirs,
            "home": str(Path.home()), "looks_like_stage2": stage2, "error": err}


REMOTE_RE = re.compile(r"^[A-Za-z0-9_][\w.\- ]*:")


def drive_browse(remote, shared):
    """Liệt kê thư mục con trên Drive bằng `rclone lsf --dirs-only` (chỉ đọc tên, không tải gì). remote dạng
    `gdrive:` hoặc `gdrive:a/b`; trả về remote cha (None nếu đang ở gốc) và tên các thư mục con."""
    remote = (remote or "").strip()
    if not REMOTE_RE.match(remote):
        return {"error": "Đường dẫn Drive phải bắt đầu bằng tên remote và dấu hai chấm, ví dụ gdrive:", "dirs": [],
                "remote": remote, "parent": None}
    exe = shutil.which("rclone")
    if not exe:
        return {"error": "Chưa cài rclone.", "dirs": [], "remote": remote, "parent": None}
    name, _, path = remote.partition(":")
    path = path.strip("/")
    parent = None
    if path:
        up = path.rsplit("/", 1)[0] if "/" in path else ""
        parent = f"{name}:{up}"
    cmd = [exe, "lsf", f"{name}:{path}", "--dirs-only", "--max-depth", "1"] + (["--drive-shared-with-me"] if shared else [])
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as e:
        return {"error": str(e), "dirs": [], "remote": f"{name}:{path}", "parent": parent}
    err = "" if r.returncode == 0 else (r.stderr.strip().splitlines() or ["rclone lỗi"])[-1]
    dirs = sorted((d.rstrip("/") for d in r.stdout.splitlines() if d.strip()), key=str.lower)
    return {"remote": f"{name}:{path}", "parent": parent, "dirs": dirs, "error": err}


IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")
PREVIEW_DIR = Path(tempfile.gettempdir()) / "lpr_drive_preview"


def _lsf(exe, remote, shared, dirs):
    cmd = [exe, "lsf", remote, "--dirs-only" if dirs else "--files-only", "--max-depth", "1"] + (["--drive-shared-with-me"] if shared else [])
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise FetchError((r.stderr.strip().splitlines() or ["rclone lỗi"])[-1])
    return sorted((x.rstrip("/") for x in r.stdout.splitlines() if x.strip()), key=str.lower)


def drive_preview(remote, shared, frac=0.5):
    """Lấy một frame của video trên Drive để xem thử (chỉ tải đúng 1 ảnh, lưu cache). remote là thư mục video, signature hoặc
    thư mục `frames`; frac in [0,1) chọn vị trí frame trong danh sách (mặc định giữa video). Trả về dict có ảnh dạng data URL."""
    remote = (remote or "").strip()
    if not REMOTE_RE.match(remote) or ".." in remote.split(":", 1)[1].split("/"):
        raise FetchError("Đường dẫn Drive không hợp lệ.")
    exe = shutil.which("rclone")
    if not exe:
        raise FetchError("Chưa cài rclone.")
    cur = remote.rstrip("/")
    try:
        for _ in range(4):      # <video>/<signature>/frames
            if cur.rsplit("/", 1)[-1].split(":")[-1] == "frames":
                break
            dirs = [d for d in _lsf(exe, cur, shared, True) if d != "plate_crops"]
            if not dirs:
                break
            cur += ("" if cur.endswith(":") else "/") + ("frames" if "frames" in dirs else dirs[0])
        files = [f for f in _lsf(exe, cur, shared, False) if f.lower().endswith(IMG_EXT)]
        if not files:
            raise FetchError("Không thấy frame nào trong thư mục này.")
        idx = min(len(files) - 1, int(max(0.0, min(0.999, frac)) * len(files)))
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        cache = PREVIEW_DIR / (hashlib.sha1(f"{cur}/{files[idx]}".encode()).hexdigest() + Path(files[idx]).suffix.lower())
        if not cache.exists():
            r = subprocess.run([exe, "copyto", f"{cur}/{files[idx]}", str(cache)] + (["--drive-shared-with-me"] if shared else []),
                               capture_output=True, text=True, timeout=180)
            if r.returncode != 0:
                cache.unlink(missing_ok=True)
                raise FetchError((r.stderr.strip().splitlines() or ["rclone lỗi"])[-1])
    except (OSError, subprocess.SubprocessError) as e:
        raise FetchError(str(e))
    mime = "image/png" if cache.suffix == ".png" else "image/webp" if cache.suffix == ".webp" else "image/jpeg"
    return {"name": files[idx], "index": idx + 1, "count": len(files), "folder": cur,
            "image": f"data:{mime};base64," + base64.b64encode(cache.read_bytes()).decode()}


def _rclone(args, log):
    exe = shutil.which("rclone")
    if not exe:
        raise FetchError("Chưa cài rclone (https://rclone.org). Cài rồi chạy `rclone config` để tạo remote Google Drive, "
                         "hoặc dùng nguồn thư mục local.")
    cmd = [exe, *args, "--stats", "3s", "--stats-one-line", "--stats-log-level", "NOTICE"]
    log("$ " + " ".join(cmd))
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        log(line.rstrip())
    if p.wait() != 0:
        raise FetchError(f"rclone thoát với mã {p.returncode} (xem log ở trên; thường do remote sai tên, chưa đăng nhập hoặc mất mạng)")


def fetch_folder(remote, dest, shared, log):
    """Tải cả một thư mục từ Drive (video, signature hoặc gốc Stage 2) về dest/<tên thư mục>, bỏ qua plate_crops
    (crop được cắt từ frame). Trả về đường dẫn thư mục đã tải. Chạy lại chỉ tải phần còn thiếu."""
    if not dest:
        raise FetchError("Chưa chọn thư mục trên máy để tải về.")
    base = remote.rstrip("/").split("/")[-1].split(":")[-1] or "drive"
    target = Path(dest).expanduser() / base
    target.mkdir(parents=True, exist_ok=True)
    _rclone(["copy", remote, str(target), "--exclude", "plate_crops/**", "--transfers", "8"]
            + (["--drive-shared-with-me"] if shared else []), log)
    return str(target)


def fetch_folders(remotes, dest, shared, log):
    """Tải nhiều thư mục từ Drive, mỗi thư mục về dest/<tên>. Một thư mục lỗi thì ghi log và làm tiếp (chạy lại chỉ tải phần
    còn thiếu); chỉ báo lỗi khi không thư mục nào tải được. Một thư mục: trả về chính nó; nhiều: trả về dest để nạp tất cả."""
    for r in remotes:
        if not REMOTE_RE.match(r):
            raise FetchError(f"Đường dẫn Drive không hợp lệ: {r}")
    done, failed = [], []
    for i, r in enumerate(remotes, 1):
        log(f"[{i}/{len(remotes)}] {r}")
        try:
            done.append(fetch_folder(r, dest, shared, log))
        except FetchError as e:
            failed.append(r)
            log(f"LỖI ở {r}: {e}")
    if not done:
        raise FetchError("Không tải được thư mục nào (xem log ở trên).")
    if failed:
        log(f"CẢNH BÁO: {len(failed)}/{len(remotes)} thư mục chưa tải được, bấm tải lại để thử tiếp: " + ", ".join(failed[:5]))
    return done[0] if len(remotes) == 1 else str(Path(dest).expanduser())


def drive_meta(remote, dest, shared, log):
    _rclone(["copy", remote, str(dest), "--include", "plates.json", "--include", "done.json"]
            + (["--drive-shared-with-me"] if shared else []), log)


def drive_images(remote, dest, rels, shared, log):
    lst = Path(dest) / ".fetch_files.txt"
    Path(dest).mkdir(parents=True, exist_ok=True)
    lst.write_text("\n".join(rels) + "\n", encoding="utf-8")
    try:
        _rclone(["copy", remote, str(dest), "--files-from", str(lst), "--transfers", "8"]
                + (["--drive-shared-with-me"] if shared else []), log)
    finally:
        lst.unlink(missing_ok=True)


def _copy(src, dst):
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def local_meta(src, dest, log):
    src, dest = Path(src), Path(dest)
    if not src.is_dir():
        raise FetchError(f"Không thấy thư mục local: {src}")
    n = sum(_copy(p, dest / p.relative_to(src)) for name in META_FILES for p in src.rglob(name))
    log(f"Đã chép {n} file JSON từ {src}")


def local_images(src, dest, rels, log):
    src, dest = Path(src), Path(dest)
    if not src.is_dir():
        raise FetchError(f"Không thấy thư mục local: {src}")
    n = 0
    for i, rel in enumerate(rels, 1):
        s = src / rel
        if s.exists():
            n += _copy(s, dest / rel)
        if i % 200 == 0:
            log(f"{i}/{len(rels)} file")
    log(f"Đã chép {n} ảnh từ {src}")


def missing_images(rels, dest):
    return [r for r in rels if not (Path(dest) / r).exists()]


def fetch(what, kind, source, dest, rels=None, shared=False, fallback_local=None, log=print):
    """what: 'meta' | 'images'. kind: 'drive' | 'local'. Trả về {used, still_missing}."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    def run(k, src):
        if what == "meta":
            (drive_meta(src, dest, shared, log) if k == "drive" else local_meta(src, dest, log))
        else:
            (drive_images(src, dest, rels, shared, log) if k == "drive" else local_images(src, dest, rels, log))

    used = kind
    try:
        if not source:
            raise FetchError("Chưa nhập nguồn (remote rclone hoặc đường dẫn thư mục).")
        run(kind, source)
    except (FetchError, OSError) as e:
        log(f"LỖI: {e}")
        if not fallback_local:
            raise FetchError(str(e)) from e
        log(f"Chuyển sang thư mục local dự phòng: {fallback_local}")
        run("local", fallback_local)
        used = "local (dự phòng)"
    return {"used": used, "still_missing": len(missing_images(rels, dest)) if rels is not None else None}


class Job:
    """Chạy một tác vụ lấy dữ liệu nền cho giao diện web; chỉ một tác vụ tại một thời điểm."""

    def __init__(self):
        self.lock = threading.Lock()
        self.running, self.log_lines, self.result, self.error = False, [], None, None

    def log(self, line):
        self.log_lines.append(line)
        del self.log_lines[:-300]

    def start(self, fn):
        with self.lock:
            if self.running:
                return False
            self.running, self.log_lines, self.result, self.error = True, [], None, None

        def work():
            try:
                self.result = fn(self.log)
            except Exception as e:      # báo về UI thay vì chết luồng
                self.error = str(e)
            finally:
                self.running = False

        threading.Thread(target=work, daemon=True).start()
        return True

    def state(self):
        return {"running": self.running, "log": self.log_lines[-40:], "result": self.result, "error": self.error}
