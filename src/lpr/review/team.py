"""Phân công và theo dõi tiến độ giữa các thành viên theo từng thư mục (video) trong Stage 2.

Chủ mỗi video mặc định tính từ tên thư mục (băm tên), nên Stage 2 thêm thư mục mới thì hai máy tự ra cùng kết quả mà không cần
phối hợp. Muốn đổi người phụ trách thì sửa tay trong kế hoạch rồi gửi file cho người kia (xuất/nạp file nhóm).
"""
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from .fetch import drive_browse
from .schema import OUTPUT_DIR
from .workspace import NAME_RE

REPO = Path(__file__).resolve().parents[3]
TEAM_DIR = Path(os.environ.get("LPR_TEAM_DIR") or REPO / "team")      # nằm trong repo để commit và pull giữa các thành viên
FORMAT = "vlpr-team-v1"


def default_owner(name, users):
    return users[int(hashlib.md5(name.encode("utf-8")).hexdigest(), 16) % len(users)]


def _read(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default
    except (OSError, ValueError):
        return default


def load_plan():
    return _read(TEAM_DIR / "plan.json", {"remote": "", "shared": True, "users": ["A", "B"], "ts": 0, "videos": {}})


def _write(path, obj):
    """Ghi file JSON ổn định (khóa sắp xếp); bỏ qua nếu nội dung không đổi (không tính ts) để git chỉ thấy thay đổi thật."""
    old = _read(path, None)
    strip = lambda o: {k: v for k, v in o.items() if k != "ts"} if isinstance(o, dict) else o
    if old is not None and strip(old) == strip(obj):
        return False
    TEAM_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return True


def _save_plan(plan):
    plan["ts"] = time.time()
    _write(TEAM_DIR / "plan.json", plan)


def local_names(folder):
    """Tên các video trong thư mục local: thư mục gốc Stage 2 (mỗi thư mục con là một video) hoặc chính một thư mục video.
    Cùng tên với thư mục trên Drive nên tiến độ đồng bộ dù lấy dữ liệu từ Drive hay local."""
    p = Path(folder).expanduser()
    if not p.is_dir():
        raise ValueError(f"Không thấy thư mục local: {p}")
    def is_video(d):
        try:
            return any((s / "plates.json").exists() for s in d.iterdir() if s.is_dir())
        except OSError:
            return False
    if is_video(p):
        return [p.name]
    try:
        names = sorted(d.name for d in p.iterdir() if d.is_dir() and not d.name.startswith(".") and is_video(d))
    except OSError as e:
        raise ValueError(f"Không đọc được thư mục: {e}")
    if not names:
        raise ValueError("Không thấy video nào (thư mục video có thư mục signature chứa plates.json).")
    return names


def sync(remote, shared, users, names=None, local=None):
    """Đọc danh sách thư mục từ Drive hoặc từ thư mục local (cùng tên video); thư mục mới được thêm với chủ mặc định,
    thư mục cũ giữ nguyên người phụ trách."""
    users = [u for u in users if NAME_RE.match(u)]
    if len(set(users)) < 2:
        raise ValueError("Cần ít nhất hai tên người duyệt khác nhau (ví dụ A và B).")
    if local:
        r = {"dirs": local_names(local)}
    else:
        r = drive_browse(remote, shared)
        if r.get("error") and not r["dirs"]:
            raise ValueError("Không lấy được danh sách thư mục: " + r["error"])
    plan = load_plan()
    plan.update(users=list(dict.fromkeys(users)))
    if not local:
        plan.update(remote=r["remote"], shared=bool(shared))
    if isinstance(names, dict):     # tên hiển thị của từng mã người duyệt, ví dụ {"A": "Khoa", "B": "Linh"}
        plan["names"] = {u: str(n)[:30] for u, n in names.items() if u in plan["users"] and str(n).strip()}
    now, new = time.time(), []
    for n in r["dirs"]:
        if n not in plan["videos"]:
            plan["videos"][n] = {"owner": default_owner(n, plan["users"]), "manual": False, "added": now}
            new.append(n)
    present = set(r["dirs"])
    for n, v in plan["videos"].items():
        if not local:       # "không còn trên Drive" chỉ cập nhật khi đọc từ Drive; đọc local chỉ thêm tên mới
            v["gone"] = n not in present
        if v["owner"] not in plan["users"]:
            v["owner"] = default_owner(n, plan["users"])
    _save_plan(plan)
    return {"total": len(r["dirs"]), "new": new}


def register(names):
    """Video vừa nạp mà chưa có trong kế hoạch (thư mục mới trên Drive) được giao ngay cho một người theo băm tên (cố định, đều ~50/50):
    hai máy tự ra cùng người phụ trách mà không cần phối hợp, khác với chọn ngẫu nhiên mỗi máy một kết quả. Trả về {video: chủ}."""
    plan = load_plan()
    new = {}
    for n in names:
        if n not in plan["videos"] and NAME_RE.match(n):
            plan["videos"][n] = {"owner": default_owner(n, plan["users"]), "manual": False, "added": time.time()}
            new[n] = plan["videos"][n]["owner"]
    if new:
        _save_plan(plan)
    return new


def assign(name, owner):
    plan = load_plan()
    if name not in plan["videos"] or owner not in plan["users"]:
        raise ValueError("Video hoặc người phụ trách không hợp lệ.")
    plan["videos"][name].update(owner=owner, manual=True)
    _save_plan(plan)


MARKS = ("review", "drop")      # review: đủ điều kiện duyệt làm dataset; drop: loại bỏ khỏi quy trình. Loại trừ nhau.


def mark(names, field, value):
    """Đặt cờ review/drop cho nhiều video trong kế hoạch (plan.json, được commit nên người kia thấy sau git pull). Bật cờ này thì tắt cờ kia."""
    if field not in MARKS or not isinstance(names, list):
        raise ValueError("Cờ không hợp lệ.")
    plan = load_plan()
    bad = [n for n in names if n not in plan["videos"]]
    if bad:
        raise ValueError(f"Video không có trong kế hoạch: {bad[0]}")
    other = MARKS[1 - MARKS.index(field)]
    for n in names:
        v = plan["videos"][n]
        if value:
            v[field], v[other] = True, False
        else:
            v[field] = False
    _save_plan(plan)


def saved_mine(user):
    """Tiến độ đã lưu của chính mình qua mọi thư mục dữ liệu đã nạp trước đây."""
    x = _read(TEAM_DIR / f"progress_{user}.json", {})
    return x.get("videos") if isinstance(x.get("videos"), dict) else {}


def save_mine(user, progress):
    """Mỗi người chỉ ghi file progress của chính mình nên git không bao giờ xung đột giữa hai người.
    Gộp vào các video đã lưu: phiên chỉ thấy thư mục đang mở, ghi đè sẽ làm mất tiến độ của các thư mục đã làm trước."""
    videos = {**saved_mine(user), **progress}
    _write(TEAM_DIR / f"progress_{user}.json", {"user": user, "ts": time.time(), "videos": videos})
    return videos


def _vid_key(work, vp):
    """Thư mục kết quả `<video>-<mã>` chứa một video: lấy tên video làm khóa để khớp kế hoạch dù frame được giải nén vào thư mục tên khác (vd Downloads)."""
    stem = Path(work).name.rsplit("-", 1)[0]
    return {stem: next(iter(vp.values()))} if len(vp) == 1 else vp


def progress_of(session):
    """Tiến độ video của phiên đang mở, khóa theo tên video trong kế hoạch."""
    return _vid_key(session.work, session.video_progress())


_scan_cache = {}


def scan_outputs(user):
    """Tiến độ của mọi thư mục kết quả trong output/ (kể cả thư mục chưa nạp trong phiên này), tính lại từ file review_<user>.csv trên đĩa
    bằng đúng cách Session.video_progress tính. Lưu cache theo thời điểm sửa file nên chỉ thư mục có thay đổi mới tính lại."""
    from .session import Session
    from . import settings
    out = {}
    if not OUTPUT_DIR.exists():
        return out
    cfg = settings.path(user)
    for w in sorted(OUTPUT_DIR.iterdir()):
        if not (w / "detections.json").exists() or not (w / f"review_{user}.csv").exists():
            continue
        try:
            sig = tuple(f.stat().st_mtime_ns if f.exists() else 0 for f in (w / f"review_{user}.csv", w / "assignments.csv", cfg))
        except OSError:
            continue
        hit = _scan_cache.get(w)
        if not hit or hit[0] != sig:
            try:
                vp = Session(w, user).video_progress()
                hit = (sig, _vid_key(w, vp) if len(vp) == 1 else {})      # bỏ thư mục gộp nhiều video (cũ): đã có thư mục riêng từng video
            except (OSError, ValueError, SystemExit):
                continue
            _scan_cache[w] = hit
        out.update(hit[1])
    return out


def _marks_path(user):
    return OUTPUT_DIR / f"dataset_marks_{user}.json"


def _marks(user):
    x = _read(_marks_path(user), {})
    return x if isinstance(x, dict) else {}


def _taken(user):
    """Tên thư mục kết quả người dùng đã đặt "Lấy"; mặc định không dataset nào được lấy (file cũ dạng "excluded" bị bỏ qua)."""
    return set(_marks(user).get("included") or [])


def _dropped(user):
    """Tên thư mục kết quả đã đặt "Bỏ"; dataset không nằm trong "Lấy" lẫn "Bỏ" là "Chưa xem"."""
    return set(_marks(user).get("dropped") or [])


def set_marks(user, status, names=None):
    """Đặt trạng thái 'take' | 'drop' | 'unseen' cho names (tên thư mục kết quả; None = tất cả dataset hiện có). Bool: True = take, False = drop. Lưu ở output/, không commit."""
    if isinstance(status, bool):
        status = "take" if status else "drop"
    if status not in ("take", "drop", "unseen"):
        raise ValueError("status phải là take, drop hoặc unseen")
    known = {d["workspace"] for d in datasets(user)}
    names = known if names is None else set(names) & known
    inc, drp = _taken(user) & known, _dropped(user) & known
    inc, drp = inc - names, drp - names
    if status == "take":
        inc |= names
    elif status == "drop":
        drp |= names
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _marks_path(user).write_text(json.dumps({"included": sorted(inc), "dropped": sorted(drp)}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def is_markable(user, ds):
    """Chỉ dataset do chính người này xuất (output/<kết quả>/dataset_<user>) mới đánh dấu lấy/bỏ được."""
    ds = Path(ds)
    return ds.name == f"dataset_{user}" and ds.parent.parent.resolve() == OUTPUT_DIR.resolve()


def is_included(user, ds):
    """Dataset của chính mình chỉ được lấy khi đã tick; dataset không đánh dấu được (nhận từ nơi khác, bản _filtered) luôn được lấy."""
    return not is_markable(user, ds) or Path(ds).parent.name in _taken(user)


def datasets(user):
    """Các thư mục dataset YOLO đã xuất của người dùng (dataset_<người>/ trong mỗi thư mục kết quả), kèm số box và cờ lấy/bỏ."""
    out, taken, dropped = [], _taken(user), _dropped(user)
    if OUTPUT_DIR.exists():
        for w in sorted(OUTPUT_DIR.iterdir()):
            d = w / f"dataset_{user}"
            if d.is_dir():
                n_img = sum(1 for p in (d / "images").glob("*") if p.is_file()) if (d / "images").exists() else 0
                labs = list((d / "labels").glob("*.txt")) if (d / "labels").exists() else []
                n_box = 0
                for p in labs:
                    try:
                        n_box += sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
                    except OSError:
                        pass
                out.append({"path": str(d), "workspace": w.name, "rel": f"{w.name}/{d.name}", "images": n_img, "labels": len(labs), "boxes": n_box,
                            "yaml": (d / "data.yaml").exists(), "included": w.name in taken,
                            "status": "take" if w.name in taken else "drop" if w.name in dropped else "unseen"})
    return out


def git_state(user=None):
    """Các thay đổi chưa commit trong thư mục team/ và nhánh hiện tại, để nhắc commit sau mỗi phiên."""
    def run(*a):
        try:
            r = subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, timeout=10)
            return r.stdout if r.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None
    branch = run("rev-parse", "--abbrev-ref", "HEAD")
    ds = datasets(user) if user else []
    if branch is None:
        return {"git": False, "dirty": [], "branch": "", "dir": str(TEAM_DIR), "datasets": ds}
    st = run("status", "--porcelain", "-uall", "--", str(TEAM_DIR)) or ""
    return {"git": True, "branch": branch.strip(), "dir": str(TEAM_DIR.relative_to(REPO)) if TEAM_DIR.is_relative_to(REPO) else str(TEAM_DIR),
            "dirty": [l[3:].strip().strip('"') for l in st.splitlines() if l.strip()], "datasets": ds}


def others(me):
    """Tiến độ của người khác: file trong team/ (lấy qua git pull) và file nạp tay trong team/imported/, lấy bản mới hơn."""
    out = {}
    for d in (TEAM_DIR, TEAM_DIR / "imported"):
        for f in sorted(d.glob("progress_*.json")) if d.exists() else []:
            x = _read(f, {})
            if x.get("user") and x["user"] != me and isinstance(x.get("videos"), dict):
                if x["user"] not in out or x.get("ts", 0) > out[x["user"]]["ts"]:
                    out[x["user"]] = {"ts": x.get("ts", 0), "videos": x["videos"]}
    return out


def export_file(me, progress):
    return {"format": FORMAT, "user": me, "ts": time.time(), "plan": load_plan(), "progress": progress}


def import_file(data, me):
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError("Đây không phải file nhóm của công cụ (thiếu định dạng vlpr-team-v1).")
    user = data.get("user", "")
    if not NAME_RE.match(str(user)) or user == me:
        raise ValueError("File này là của chính bạn hoặc thiếu tên người duyệt.")
    prog = data.get("progress")
    if not isinstance(prog, dict):
        raise ValueError("File thiếu phần tiến độ.")
    imp = TEAM_DIR / "imported" / f"progress_{user}.json"     # không đụng file trong team/ để git pull không bị chặn
    _write(imp, {"user": user, "ts": data.get("ts", time.time()), "videos": {k: v for k, v in prog.items() if isinstance(v, dict)}})
    got = data.get("plan") or {}
    plan, merged = load_plan(), 0
    newer = got.get("ts", 0) > plan.get("ts", 0)
    if isinstance(got.get("videos"), dict):
        if not plan["videos"] or newer:
            plan.update(remote=got.get("remote", plan["remote"]), shared=got.get("shared", plan["shared"]),
                        users=got.get("users", plan["users"]), names=got.get("names", plan.get("names", {})))
        for n, v in got["videos"].items():
            if not isinstance(v, dict) or v.get("owner") not in plan["users"]:
                continue
            if n not in plan["videos"] or (newer and v.get("manual")):
                plan["videos"][n] = {"owner": v["owner"], "manual": bool(v.get("manual")), "added": v.get("added", time.time())}
                merged += 1
        _save_plan(plan)
    return {"user": user, "merged": merged}


def overview(me, mine):
    """Dữ liệu cho tab Phân công: kế hoạch, tiến độ của mình (nếu đã nạp) và của những người đã nạp file."""
    saved = saved_mine(me)
    scan = {k: v for k, v in scan_outputs(me).items() if v.get("done", 0) >= saved.get(k, {}).get("done", 0)}     # output/ trên máy này có thể cũ hơn bản làm trên máy khác (qua git)
    mine = save_mine(me, {**scan, **(mine or {})})     # phiên đang mở luôn ghi đè
    return {"user": me, "plan": load_plan(), "mine": mine, "others": others(me),
            "export": export_file(me, mine)}
