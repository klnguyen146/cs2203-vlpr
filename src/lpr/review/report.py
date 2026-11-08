"""unsure_report: tổng hợp theo ngày để theo dõi tỷ lệ U/ambiguous mà không cần họp."""
from pathlib import Path

from .schema import read_csv, write_csv

COLS = ["date", "reviewed", "keep", "false_positive", "needs_fix", "unsure_open", "resolved_from_unsure",
        "ambiguous", "unsure_ratio", "example_ambiguous"]


def write_unsure_report(work, user):
    work = Path(work)
    days = {}
    for r in read_csv(work / f"review_{user}.csv"):
        if r["kind"] != "plate" or not r["status"]:
            continue
        d = days.setdefault(r["ts"][:10], {c: 0 for c in COLS} | {"date": r["ts"][:10], "example_ambiguous": ""})
        d["reviewed"] += 1
        if r["status"] in d:
            d[r["status"]] += 1
        if r["status"] == "unsure":
            d["unsure_open"] += 1
        if r["resolved_from_unsure"] == "true":
            d["resolved_from_unsure"] += 1
        if r["status"] == "ambiguous" and d["example_ambiguous"].count(";") < 4:
            d["example_ambiguous"] += r["id"] + ";"
    rows = sorted(days.values(), key=lambda d: d["date"])
    for d in rows:
        d["unsure_ratio"] = round((d["unsure_open"] + d["resolved_from_unsure"] + d["ambiguous"]) / max(1, d["reviewed"]), 3)
    out = work / f"unsure_report_{user}.csv"
    write_csv(out, rows, COLS)
    return out
