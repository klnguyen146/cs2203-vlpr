"""Bước 7: gộp review của hai người, kiểm tra, xuất plates_verified, YOLO, hàng đợi CVAT và thống kê."""
import json
import time
from pathlib import Path

from .export import exclude_from_test, export_dataset, frame_outcome
from .report import write_unsure_report
from .schema import match_boxes, read_csv, sha256, write_csv, write_json

STATUS_COLS = ["sample_id", "owner", "image_path", "split_source", "frame_status", "n_keep", "n_fix", "n_fp",
               "n_unresolved", "included", "exclude_reason", "exclude_from_test", "conflict", "grid_only"]
AGREE_IOU, AGREE_RATE, AGREE_MEAN = 0.5, 0.90, 0.80


def _load(work, det, manifest, rows):
    """Quyết định của một người -> {sample_id: info}."""
    out = {}
    for r in rows:
        out.setdefault(r["sample_id"], []).append(r)
    info = {}
    for sid, rs in out.items():
        plates = {r["id"]: r for r in rs if r["kind"] == "plate"}
        kept, fix, fp, unres, amb = [], [], 0, [], False
        for i, p in enumerate(det[sid]["plates"]):
            pid = f"{sid}_p{i:03d}"
            st = plates.get(pid, {}).get("status", "pending")
            if st == "keep":
                r = plates.get(pid, {})
                new = r.get("source") == "redrawn" and r.get("x1") not in (None, "")    # box vẽ lại thay box của detector
                kept.append({"idx": i, "bbox": [float(r[k]) for k in ("x1", "y1", "x2", "y2")] if new else p["bbox"],
                             "source": "redrawn" if new else "auto"})
            elif st == "needs_fix":
                fix.append(pid)
            elif st == "false_positive":
                fp += 1
            elif st in ("pending", "unsure"):
                unres.append(pid)
            amb |= st == "ambiguous"
        for pid, r in plates.items():
            if r["source"] in ("manual", "suggestion"):
                kept.append({"idx": None, "bbox": [float(r[k]) for k in ("x1", "y1", "x2", "y2")], "source": r["source"]})
        veh = [r["status"] for r in rs if r["kind"] == "vehicle"]
        fr = next((r for r in rs if r["kind"] == "frame"), None)
        info[sid] = {"kept": kept, "fix": fix, "fp": fp, "unres": unres, "ambiguous": amb or "ambiguous" in veh,
                     "small": veh.count("plate_too_small"), "veh_reasons": len(veh),
                     "frame": fr["status"] if fr else "", "frame_reason": fr["reason"] if fr else ""}
    return info


def _stats_time(work, user):
    p = work / f"events_{user}.jsonl"
    if not p.exists():
        return {}
    ev = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l]
    t = [time.mktime(time.strptime(e["ts"], "%Y-%m-%dT%H:%M:%S")) for e in ev]
    active = sum(b - a for a, b in zip(t, t[1:]) if b - a <= 120)       # bỏ khoảng nghỉ > 2 phút
    frames = {e["sample_id"] for e in ev if e["sample_id"]}
    return {"events": len(ev), "active_seconds": round(active), "frames_touched": len(frames),
            "seconds_per_frame": round(active / len(frames), 1) if frames else None}


def agreement(a, b, only):
    """a, b: {sample_id: info}. Tỉ lệ box khớp và IoU trung bình trên các frame trong `only` cả hai đã duyệt."""
    common = sorted(set(a) & set(b) & set(only))
    na = nb = 0
    ious = []
    for sid in common:
        ba, bb = [k["bbox"] for k in a[sid]["kept"]], [k["bbox"] for k in b[sid]["kept"]]
        na, nb = na + len(ba), nb + len(bb)
        ious += match_boxes(ba, bb, AGREE_IOU)
    rate = 2 * len(ious) / (na + nb) if na + nb else None
    mean = sum(ious) / len(ious) if ious else None
    return {"frames": len(common), "boxes_a": na, "boxes_b": nb, "matched": len(ious),
            "match_rate": rate, "mean_iou": mean,
            "pass": bool(rate is not None and rate >= AGREE_RATE and mean >= AGREE_MEAN)}


def merge(work, force=False, stage2_root=None):
    work = Path(work)
    if not stage2_root and (work / "workspace.json").exists():      # thư mục nạp từ giao diện tự nhớ thư mục dữ liệu
        stage2_root = json.loads((work / "workspace.json").read_text(encoding="utf-8")).get("stage2")
    root = Path(stage2_root) if stage2_root else None
    src = lambda rel: root / rel if root else Path(rel)
    det = json.loads((work / "detections.json").read_text(encoding="utf-8"))
    manifest = {r["sample_id"]: r for r in read_csv(work / "manifest.csv")}
    assigns = read_csv(work / "assignments.csv")
    users = sorted({a["owner"] for a in assigns})
    info = {u: _load(work, det, manifest, read_csv(work / f"review_{u}.csv")) for u in users}
    problems = {"source_modified": [], "duplicate_primary": [], "missing_primary": [], "unassigned": [],
                "unsure_left": [], "conflicts": []}

    for path, h in json.loads((work / "source_hashes.json").read_text(encoding="utf-8")).items():
        if not src(path).exists() or sha256(src(path)) != h:
            problems["source_modified"].append(path)

    primary, cross, calib = {}, {}, {}
    for a in assigns:
        sid = a["sample_id"]
        if a["role"] == "primary":
            if sid in primary:
                problems["duplicate_primary"].append(sid)
            primary[sid] = a["owner"]
        elif a["role"] == "cross":
            cross[sid] = a["owner"]
        else:
            calib.setdefault(sid, []).append(a["owner"])
    problems["unassigned"] = sorted(set(manifest) - set(primary) - set(calib))

    status_rows, cvat, per_user_json = [], [], {u: {} for u in users}
    for sid, u in sorted(primary.items()):
        i = info[u].get(sid)
        m = manifest[sid]
        if i is None:
            problems["missing_primary"].append(sid)
            continue
        conflict = ""
        if sid in cross and sid in info[cross[sid]]:
            ib = info[cross[sid]][sid]
            ba, bb = [k["bbox"] for k in i["kept"]], [k["bbox"] for k in ib["kept"]]
            if len(match_boxes(ba, bb)) != len(ba) or len(ba) != len(bb):
                conflict = cross[sid]
                problems["conflicts"].append(sid)
        reason = frame_outcome(i)
        if reason == "unresolved":
            problems["unsure_left"] += i["unres"]
        included = not reason
        if reason == "needs_fix":
            cvat += [{"sample_id": sid, "image_path": m["rel_path"], "plate_id": p, "reason": "needs_fix"} for p in i["fix"]]
            if not i["fix"]:
                cvat.append({"sample_id": sid, "image_path": m["rel_path"], "plate_id": "", "reason": "frame_needs_fix"})
        status_rows.append({"sample_id": sid, "owner": u, "image_path": m["rel_path"], "split_source": m["split_source"],
                            "frame_status": i["frame"], "n_keep": len(i["kept"]), "n_fix": len(i["fix"]), "n_fp": i["fp"],
                            "n_unresolved": len(i["unres"]), "included": int(included), "exclude_reason": reason,
                            "exclude_from_test": int(exclude_from_test(i)), "conflict": conflict,
                            "grid_only": int(included and not i["frame"])})
        if included:
            per_user_json[u][sid] = i

    errors = [k for k in ("source_modified", "duplicate_primary", "unsure_left") if problems[k]]
    write_csv(work / "review_status.csv", status_rows, STATUS_COLS)
    write_csv(work / "cvat_queue.csv", cvat, ["sample_id", "image_path", "plate_id", "reason"])
    if errors and not force:
        return {"ok": False, "problems": problems, "note": "bỏ qua xuất YOLO/plates_verified; dùng --force để xuất phần hợp lệ"}

    items = []
    for sid, u in sorted(primary.items()):
        i = per_user_json[u].get(sid)
        m = manifest[sid]
        if i is None:
            continue
        items.append({"sid": sid, "src": src(m["rel_path"]) if root else m["image_path"],
                      "boxes": [k["bbox"] for k in i["kept"]], "w": int(m["width"]), "h": int(m["height"]),
                      "split_source": m["split_source"], "camera": m["camera"], "exclude_from_test": exclude_from_test(i)})
    dataset = export_dataset(work / "dataset", items)

    for u in users:
        verified = {}
        for sid, i in per_user_json[u].items():
            m = manifest[sid]
            if not m["source_json"]:
                continue
            src_d = json.loads(src(m["source_json"]).read_text(encoding="utf-8"))
            out = verified.setdefault(m["video_id"], {**{k: v for k, v in src_d.items() if k != "frames"}, "frames": {}})
            frame = src_d["frames"][m["frame_file"]]
            keep_box = {k["idx"]: k["bbox"] for k in i["kept"] if k["idx"] is not None}
            out["frames"][m["frame_file"]] = {**frame, "plates": [{**p, "bbox": keep_box[j]} for j, p in enumerate(frame["plates"]) if j in keep_box] +
                                              [{"bbox": k["bbox"], "source": k["source"]} for k in i["kept"] if k["idx"] is None]}
        write_json(work / f"plates_verified_{u}.json", verified)

    stats = {"users": {u: {"time": _stats_time(work, u),
                           "plates": {s: sum(1 for r in read_csv(work / f"review_{u}.csv") if r["kind"] == "plate" and r["status"] == s)
                                      for s in ("keep", "false_positive", "needs_fix", "unsure", "ambiguous")}} for u in users},
             "dataset": dataset,
             "frames": {"total": len(manifest), "included": sum(r["included"] for r in status_rows),
                        "excluded": len(status_rows) - sum(r["included"] for r in status_rows)},
             "calibration": agreement(info[users[0]], info[users[1]], calib) if len(users) == 2 and calib else None,
             "cross_check": {"conflicts": len(problems["conflicts"]), "checked": len(cross)},
             "problems": {k: len(v) for k, v in problems.items()}}
    write_json(work / "review_stats.json", stats)
    for u in users:
        write_unsure_report(work, u)
    return {"ok": True, "problems": problems, "stats": stats}
