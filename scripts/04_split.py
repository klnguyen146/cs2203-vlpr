"""Chia train/val/test theo nhóm ảnh đã dedup (phase1_build_pool.dedup_pool),
không chia từng ảnh riêng lẻ, để tránh leak giữa các tập. Tỷ lệ 80/10/10."""
import random


def split_groups(groups, ratios=(0.8, 0.1, 0.1), seed=0):
    random.seed(seed)
    group_list = list(groups.values())
    random.shuffle(group_list)
    total = sum(len(group) for group in group_list)
    targets = [ratio * total for ratio in ratios]
    buckets = [[], [], []]
    sizes = [0, 0, 0]
    for group in group_list:
        # luôn đưa vào bucket còn thiếu nhiều nhất so với mục tiêu -> giữ đúng tỷ lệ 80/10/10
        bucket_idx = max(range(3), key=lambda idx: targets[idx] - sizes[idx])
        buckets[bucket_idx].append(group)
        sizes[bucket_idx] += len(group)
    return buckets    # train, val, test; mỗi phần là list các nhóm (mỗi nhóm là list đường dẫn ảnh)
