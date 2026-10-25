"""Chia train/val/test theo nhóm ảnh (không chia từng ảnh) để tránh leak giữa các tập."""
import random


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
