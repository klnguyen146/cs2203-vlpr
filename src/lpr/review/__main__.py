"""python -m lpr.review {demo,build,assign,serve,merge,report,filter,suggest}"""
import argparse
import json
from pathlib import Path

from .boxfilter import run as filter_boxes
from .build import assign, build
from .fetch import FetchError, fetch, missing_images
from .demo import make_demo
from .merge import merge
from .schema import DEFAULT_WORK, SUGGEST_WEIGHTS, read_csv
from .report import write_unsure_report
from .suggest import detect_tiled, suggest, yolo_predict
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
    x = sp.add_parser("filter", help="bỏ box nhỏ hơn ngưỡng khỏi dataset_<user>/ (ghi sang thư mục *_filtered)")
    x.add_argument("paths", nargs="*", help="dataset_<user>/ hoặc thư mục chứa nhiều kết quả (mặc định: toàn bộ output/)")
    x.add_argument("--min-width", type=float, default=0, help="chiều rộng box tối thiểu (pixel ảnh gốc)")
    x.add_argument("--min-height", type=float, default=0, help="chiều cao box tối thiểu (pixel ảnh gốc)")
    x.add_argument("--min-area", type=float, default=0, help="diện tích box tối thiểu (pixel²)")
    x.add_argument("--min-conf", type=float, default=0, help="confidence tối thiểu của detector (0-1); box không rõ confidence (vẽ tay) được giữ")
    x.add_argument("--out", help="thư mục đích: sao chép dataset đã lọc vào <out>/<video>/dataset_<user>/ (mặc định: thư mục *_filtered cạnh bản gốc)")
    x.add_argument("--keep-empty", action="store_true", help="giữ frame không còn box nào (nhãn rỗng); mặc định bỏ frame đó")
    x.add_argument("--dry-run", action="store_true", help="chỉ thống kê, không ghi file")
    g = sp.add_parser("suggest", help="gợi ý biển bị detector bỏ sót bằng model YOLO chạy toàn frame (ghi suggestions.json)")
    g.add_argument("--work", required=True, help="thư mục kết quả của một video (output/<video>)")
    g.add_argument("--user", required=True, help="người dùng có frame cần gợi ý (A hoặc B); chạy lần lượt cho từng người")
    g.add_argument("--weights", default=str(SUGGEST_WEIGHTS), help="file .pt của detector biển (mặc định: models/suggest_plate/best.pt, đổi bằng env LPR_SUGGEST_WEIGHTS)")
    g.add_argument("--images-root", help="thư mục gốc Stage 2 trên máy này (mặc định: env LPR_STAGE2_ROOT hoặc thư mục nhớ trong workspace.json)")
    g.add_argument("--offset", type=int, default=0, help="bỏ N frame đầu (theo sample_id) trước khi lấy --limit")
    g.add_argument("--limit", type=int, help="chỉ xử lý N frame (theo sample_id, sau --offset)")
    g.add_argument("--conf", type=float, default=0.05, help="confidence tối thiểu của gợi ý (0-1)")
    g.add_argument("--imgsz", type=int, default=640, help="imgsz của model; với --tile nên bằng cạnh ô")
    g.add_argument("--tile", type=int, default=640, help="cạnh ô cắt frame (px); 0 = chạy cả frame một lần")
    g.add_argument("--overlap", type=float, default=0.25, help="độ chồng giữa hai ô (0-1)")
    g.add_argument("--iou", type=float, default=0.3, help="bỏ gợi ý trùng box có sẵn từ IoU này")
    g.add_argument("--min-width", type=float, default=6, help="bỏ gợi ý rộng dưới ngưỡng này (px)")
    g.add_argument("--eval", action="store_true", help="không ghi file; chấm theo biển bạn đã tự thêm để chọn --conf")
    g.add_argument("--dry-run", action="store_true", help="chỉ đếm gợi ý, không ghi suggestions.json")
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
    elif args.cmd == "filter":
        if not (args.min_width or args.min_height or args.min_area or args.min_conf):
            raise SystemExit("Cần ít nhất một ngưỡng: --min-width, --min-height, --min-area hoặc --min-conf.")
        res = filter_boxes(args.paths or None, min_w=args.min_width, min_h=args.min_height, min_area=args.min_area, min_conf=args.min_conf,
                           keep_empty=args.keep_empty, dry_run=args.dry_run, dest=args.out)
        for r in res:
            print(f"{Path(r['dataset']).parent.name}/{Path(r['dataset']).name}: box {r['boxes_in']} -> {r['boxes_out']} "
                  f"(bỏ {r['boxes_removed']}), frame {r['frames_in']} -> {r['frames_out']} (bỏ {r['frames_dropped']})")
        if not res:
            print("Không thấy dataset_<user>/ nào.")
        else:
            tot = {k: sum(r[k] for r in res) for k in ("boxes_in", "boxes_out", "frames_in", "frames_out")}
            print(f"Tổng {len(res)} dataset: box {tot['boxes_in']} -> {tot['boxes_out']}, frame {tot['frames_in']} -> {tot['frames_out']}"
                  + (" (dry-run, chưa ghi)" if args.dry_run else ""))
    elif args.cmd == "suggest":
        predict = yolo_predict(args.weights, args.conf, args.imgsz)
        res = suggest(args.work, args.user, lambda img: detect_tiled(predict, img, args.tile, args.overlap), args.images_root, args.limit,
                      args.iou, args.min_width, args.conf, args.eval, args.dry_run, offset=args.offset)
        print(f"{res['frames']} frame, {res['suggestions']} gợi ý" + (f", thiếu ảnh {res['missing_images']} frame" if res["missing_images"] else ""))
        for e in res.get("eval", []):
            print(f"conf >= {e['conf']}: tìm lại {e['hit']}/{e['gt']} biển bị sót (recall {e['recall']:.0%}), gợi ý thừa {e['extra_per_frame']:.1f}/frame")
        if res.get("file"):
            print(f"Đã ghi {res['file']} -- mở lại frame trong giao diện, chọn gợi ý nét đứt rồi bấm A.")
    elif args.cmd == "report":
        print(write_unsure_report(args.work, args.user))


if __name__ == "__main__":
    main()
