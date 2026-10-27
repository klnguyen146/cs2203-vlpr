"""Chia train/val/test theo nguồn ảnh (không chia từng ảnh) để tránh leak giữa các tập."""
import random
import re
from collections import defaultdict
from pathlib import Path

_ROBOFLOW = re.compile(r"_(jpe?g|png)\.rf\.[0-9a-f]+$", re.IGNORECASE)
_VIDEO_FRAME = re.compile(r"_frm\d+.*$")


def source_key(path):
    """Tên file -> id ảnh/video gốc.

    Roboflow xuất nhiều bản `<gốc>_jpg.rf.<hash>` của cùng 1 ảnh, frame `_frm<n>` cắt từ cùng 1 video;
    bỏ tiền tố `<bộ>__` vì nhiều bộ dataset dùng chung ảnh gốc (vd Tgmt_*, greenpack_*).
    """
    stem = Path(path).stem.removesuffix("_dup")
    stem = _VIDEO_FRAME.sub("", _ROBOFLOW.sub("", stem))
    return stem.split("__", 1)[-1]


def group_by_source(files):
    groups = defaultdict(list)
    for f in files:
        groups[source_key(f)].append(f)
    return dict(groups)


def split_groups(groups, ratios=(0.8, 0.1, 0.1), seed=0):
    """groups: dict {id: [ảnh]}. Trả về 3 list (train, val, test), mỗi phần là list các nhóm."""
    rng = random.Random(seed)
    group_list = list(groups.values())
    rng.shuffle(group_list)
    total = sum(len(group) for group in group_list)
    targets = [ratio * total for ratio in ratios]
    buckets = [[], [], []]
    sizes = [0, 0, 0]
    for group in group_list:
        # luôn đưa vào bucket còn thiếu nhiều nhất so với mục tiêu -> giữ đúng tỷ lệ
        bucket_idx = max(range(3), key=lambda idx: targets[idx] - sizes[idx])
        buckets[bucket_idx].append(group)
        sizes[bucket_idx] += len(group)
    return buckets
