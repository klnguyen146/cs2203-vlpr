"""Lưu quyết định của một người duyệt: ghi lại sau mỗi hành động, có hoàn tác và nhật ký sự kiện."""
import json
import threading
import time
from pathlib import Path

from .schema import REVIEW_COLUMNS, RULE_VERSION, read_csv, write_csv


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


class ReviewStore:
    def __init__(self, path, user):
        self.path, self.user = Path(path), user
        self.log_path = self.path.with_name(f"events_{user}.jsonl")
        self.rows = {(r["kind"], r["id"]): r for r in read_csv(self.path)}
        self.undo_stack = []
        self.lock = threading.RLock()

    def get(self, kind, id_):
        return self.rows.get((kind, id_))

    def status(self, kind, id_, default="pending"):
        r = self.rows.get((kind, id_))
        return r["status"] if r and r["status"] else default

    def by_sample(self, sid, kind=None):
        return [r for r in self.rows.values() if r["sample_id"] == sid and (kind is None or r["kind"] == kind)]

    def apply(self, changes, op):
        """changes: list[(kind, id, row_or_None)]. None xóa dòng. Một lần gọi = một bước hoàn tác."""
        with self.lock:
            prev, ids = [], []
            for kind, id_, row in changes:
                prev.append((kind, id_, self.rows.get((kind, id_))))
                ids.append(id_)
                if row is None:
                    self.rows.pop((kind, id_), None)
                    continue
                old = self.rows.get((kind, id_))
                full = {c: "" for c in REVIEW_COLUMNS}
                if old:
                    full.update(old)
                full.update(row)
                full.update(kind=kind, id=id_, reviewer=self.user, ts=now(), rule_version=RULE_VERSION)
                if old and old["status"] == "unsure" and full["status"] != "unsure" and "resolved_from_unsure" not in row:
                    full["resolved_from_unsure"] = "true"
                self.rows[(kind, id_)] = full
            self.undo_stack.append(prev)
            self._save()
            self._log(op, ids, changes)

    def undo(self):
        with self.lock:
            if not self.undo_stack:
                return False
            ids = []
            for kind, id_, old in self.undo_stack.pop():
                ids.append(id_)
                if old is None:
                    self.rows.pop((kind, id_), None)
                else:
                    self.rows[(kind, id_)] = old
            self._save()
            self._log("undo", ids, [])
            return True

    def verify(self):
        """Ghi lại rồi đọc ngược từ đĩa, so với bộ nhớ: trả về (ok, số dòng, các khóa lệch)."""
        with self.lock:
            self._save()
            disk = {(r["kind"], r["id"]): r for r in read_csv(self.path)}
            bad = [k for k in set(disk) | set(self.rows)
                   if k not in disk or k not in self.rows
                   or any(str(disk[k].get(c, "")) != str(self.rows[k].get(c, "")) for c in REVIEW_COLUMNS)]
            return not bad, len(disk), [f"{k[0]}:{k[1]}" for k in bad[:10]]

    def _save(self):
        write_csv(self.path, sorted(self.rows.values(), key=lambda r: (r["sample_id"], r["kind"], r["id"])), REVIEW_COLUMNS)

    def _log(self, op, ids, changes):
        sid = next((self.rows[(k, i)]["sample_id"] for k, i, _ in changes if (k, i) in self.rows), "")
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": now(), "op": op, "ids": ids, "sample_id": sid}) + "\n")
