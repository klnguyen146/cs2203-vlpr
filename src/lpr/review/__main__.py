"""python -m lpr.review {demo,build,assign,serve,merge,report}"""
import argparse
import json
from pathlib import Path

from .build import assign, build
from .fetch import FetchError, fetch, missing_images
from .demo import make_demo
from .merge import merge
from .schema import DEFAULT_WORK, read_csv
from .report import write_unsure_report
from .server import serve


def main():
    ap = argparse.ArgumentParser(prog="lpr.review")
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("demo", help="sinh dữ liệu giả")
    d.add_argument("out")
    b = sp.add_parser("build", help="manifest + chọn mẫu + detections")
    b.add_argument("--work", default=str(DEFAULT_WORK), help="thư mục lưu kết quả (mặc định: src/lpr/review/output/review_work)")
    b.add_argument("--source", nargs="+", required=True, help="thư mục chứa plates.json (train)")
    b.add_argument("--pool", nargs="*", default=[], help="thư mục plates.json của pool Stage 1 (chỉ val/test)")
    b.add_argument("--per-camera", type=int, default=200)
    b.add_argument("--blind-dir", help="thư mục <camera>/*.jpg cho tập không thiên lệch")
    b.add_argument("--blind-per-camera", type=int, default=40)
    b.add_argument("--seed", type=int, default=0)
    a = sp.add_parser("assign", help="phân công hai người")
    a.add_argument("--work", default=str(DEFAULT_WORK), help="thư mục lưu kết quả (mặc định: src/lpr/review/output/review_work)")
    a.add_argument("--users", nargs="+", default=["A", "B"])
    a.add_argument("--calibration", type=int, default=50)
    a.add_argument("--seed", type=int, default=0)
    s = sp.add_parser("serve", help="mở giao diện duyệt")
    s.add_argument("--work", default=str(DEFAULT_WORK), help="thư mục lưu kết quả (mặc định: src/lpr/review/output/review_work)")
    s.add_argument("--user", required=True)
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--images-root", help="thư mục gốc Stage 2 trên máy này (ảnh tải về theo needed.txt)")
    m = sp.add_parser("merge", help="gộp, kiểm tra, xuất YOLO/plates_verified")
    m.add_argument("--work", default=str(DEFAULT_WORK), help="thư mục lưu kết quả (mặc định: src/lpr/review/output/review_work)")
    m.add_argument("--force", action="store_true")
    m.add_argument("--stage2-root", help="thư mục gốc Stage 2 trên máy này (để kiểm tra hash và đọc plates.json gốc)")
    f = sp.add_parser("fetch", help="lấy dữ liệu Stage 2 từ Drive (rclone) hoặc thư mục local")
    f.add_argument("--what", choices=["meta", "images"], required=True, help="meta: plates.json+done.json (trước build); images: ảnh còn thiếu theo manifest")
    f.add_argument("--from", dest="kind", choices=["drive", "local"], required=True)
    f.add_argument("--source", required=True, help="remote rclone (vd gdrive:v4/stage2_plate_candidates) hoặc đường dẫn thư mục local")
    f.add_argument("--dest", required=True, help="thư mục Stage 2 trên máy này (cũng là --images-root khi serve)")
    f.add_argument("--work", default=str(DEFAULT_WORK), help="thư mục có manifest.csv (cần khi --what images)")
    f.add_argument("--shared-with-me", action="store_true", help="thư mục Drive nằm trong mục Được chia sẻ với tôi")
    f.add_argument("--fallback-local", help="thư mục local dùng thay thế nếu lấy từ Drive lỗi")
    r = sp.add_parser("report", help="unsure_report")
    r.add_argument("--work", default=str(DEFAULT_WORK), help="thư mục lưu kết quả (mặc định: src/lpr/review/output/review_work)")
    r.add_argument("--user", required=True)
    args = ap.parse_args()

    if args.cmd == "demo":
        print(make_demo(args.out))
    elif args.cmd == "build":
        rows = build(args.work, args.source, args.pool, args.per_camera, args.blind_dir, args.blind_per_camera, args.seed)
        print(f"manifest: {len(rows)} frame")
    elif args.cmd == "assign":
        rows = assign(args.work, args.users, calibration=args.calibration, seed=args.seed)
        print(f"assignments: {len(rows)} dòng")
    elif args.cmd == "serve":
        serve(args.work, args.user, args.port, args.images_root)
    elif args.cmd == "merge":
        res = merge(args.work, args.force, args.stage2_root)
        print(json.dumps(res, ensure_ascii=False, indent=1)[:6000])
    elif args.cmd == "fetch":
        rels = None
        if args.what == "images":
            if not (Path(args.work) / "manifest.csv").exists():
                raise SystemExit(f"Không thấy manifest.csv trong {args.work}; chạy build trước.")
            rels = sorted({r["rel_path"] for r in read_csv(Path(args.work) / "manifest.csv") if not r["rel_path"].startswith("_blind/")})
            rels = missing_images(rels, args.dest)
            print(f"{len(rels)} ảnh còn thiếu")
            if not rels:
                return
        try:
            res = fetch(args.what, args.kind, args.source, args.dest, rels, args.shared_with_me, args.fallback_local)
        except FetchError as e:
            raise SystemExit(f"Lấy dữ liệu thất bại: {e}")
        print(f"Xong (nguồn dùng: {res['used']})" + (f", còn thiếu {res['still_missing']} ảnh" if res["still_missing"] is not None else ""))
    elif args.cmd == "report":
        print(write_unsure_report(args.work, args.user))


if __name__ == "__main__":
    main()
