"""Mở hộp thoại chọn thư mục của hệ điều hành trên máy chạy server (macOS: Finder; nơi khác: tkinter nếu có)."""
import subprocess
import sys
from pathlib import Path

# argv tách riêng khỏi mã AppleScript để tên thư mục có ký tự đặc biệt không phá cú pháp
_MAC_SCRIPT = [
    "on run argv",
    "set promptText to item 1 of argv",
    "set startPath to item 2 of argv",
    "activate",
    "if startPath is \"\" then",
    "return POSIX path of (choose folder with prompt promptText)",
    "else",
    "return POSIX path of (choose folder with prompt promptText default location (POSIX file startPath as alias))",
    "end if",
    "end run",
]
_TK = ("import sys,tkinter as tk;from tkinter import filedialog as fd;r=tk.Tk();r.withdraw();r.attributes('-topmost',True);"
       "p=fd.askdirectory(initialdir=sys.argv[2] or None,title=sys.argv[1]);print(p)")


def pick_folder(start="", prompt="Chọn thư mục", timeout=600):
    """Trả về {path} | {cancelled} | {unsupported, reason}. Chặn tới khi người dùng chọn xong hoặc hủy."""
    start = start if start and Path(start).expanduser().is_dir() else ""
    start = str(Path(start).expanduser()) if start else ""
    if sys.platform == "darwin":
        cmd = ["osascript", *[a for line in _MAC_SCRIPT for a in ("-e", line)], prompt, start]
    else:
        cmd = [sys.executable, "-c", _TK, prompt, start]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        return {"unsupported": True, "reason": "Không tìm thấy công cụ mở hộp thoại trên máy này."}
    except subprocess.TimeoutExpired:
        return {"cancelled": True}
    out = r.stdout.strip()
    if r.returncode == 0 and out:
        return {"path": out.rstrip("/") or "/"}
    if "User canceled" in r.stderr or (r.returncode == 0 and not out):
        return {"cancelled": True}
    if sys.platform != "darwin" and "tkinter" in r.stderr:
        return {"unsupported": True, "reason": "Python trên máy chưa có tkinter."}
    return {"unsupported": True, "reason": r.stderr.strip()[:200] or "Hộp thoại không mở được."}
