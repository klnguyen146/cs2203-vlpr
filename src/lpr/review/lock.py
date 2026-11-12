"""Khóa theo (thư mục work, người duyệt): chặn hai server cùng ghi vào một review_<user>.csv."""
import atexit
import json
import os
from pathlib import Path


class LockError(Exception):
    pass


def _alive(pid):
    if os.name == "nt":     # Windows: os.kill(pid, 0) không dùng được (báo lỗi, hoặc gửi Ctrl+C), nên hỏi thẳng hệ điều hành
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, int(pid))      # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return k32.GetLastError() == 5      # access denied: tiến trình còn sống nhưng không mở được
        try:
            code = ctypes.c_ulong()
            return bool(k32.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == 259      # STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class Lock:
    def __init__(self, path):
        self.path = Path(path)
        atexit.register(self.release)       # tắt đột ngột bằng SystemExit/kill vẫn dọn khóa

    def set_port(self, port):
        self.path.write_text(json.dumps({"pid": os.getpid(), "port": port}), encoding="utf-8")

    def release(self, *_):
        self.path.unlink(missing_ok=True)


def acquire(work, user):
    path = Path(work) / f"review_{user}.lock"
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)       # tạo nguyên tử
            break
        except FileExistsError:
            try:
                info = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                info = {}
            if info.get("pid") and _alive(info["pid"]) and info["pid"] != os.getpid():
                raise LockError(
                    f"Đã có server cho người duyệt {user} trong {work} (PID {info['pid']}, cổng {info.get('port', '?')}). "
                    f"Mở http://127.0.0.1:{info.get('port', '?')} hoặc tắt nó bằng `kill {info['pid']}` trước. "
                    f"Hai server cùng ghi một file sẽ ghi đè kết quả của nhau.")
            path.unlink(missing_ok=True)        # khóa cũ của tiến trình đã chết (hoặc của chính tiến trình này)
    else:
        raise LockError(f"Không lấy được khóa {path}.")
    os.close(fd)
    lk = Lock(path)
    lk.set_port(0)
    return lk
