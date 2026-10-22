"""Tìm nhóm ảnh gần giống nhau bằng perceptual hash (phash). Dùng khi gộp nhiều
dataset vào 1 pool (loại ảnh trùng) và khi chia train/val/test theo nhóm để
tránh leak."""
from collections import defaultdict

import imagehash
import numpy as np
from PIL import Image


def popcount(a):
    """Đếm số bit 1 trong mỗi phần tử (Hamming weight), vector hoá cho numpy array."""
    a = a.astype(np.uint64)
    a = a - ((a >> np.uint64(1)) & np.uint64(0x5555555555555555))
    a = (a & np.uint64(0x3333333333333333)) + ((a >> np.uint64(2)) & np.uint64(0x3333333333333333))
    a = (a + (a >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((a * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int64)


def phash_groups(files, thr_bits=4):
    """files: list đường dẫn ảnh (gộp từ mọi bộ). Hai ảnh có phash lệch <= thr_bits
    bit được coi là trùng/gần trùng. Trả về dict {root: [files]}."""
    H, ok_files = [], []
    for f in files:
        try:
            H.append(int(str(imagehash.phash(Image.open(f))), 16))
            ok_files.append(f)
        except Exception:
            pass
    H = np.array(H, dtype=np.uint64)

    n = len(H)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(n - 1):
        d = popcount(H[i + 1:] ^ H[i])
        for j in np.where(d <= thr_bits)[0]:
            union(i, i + 1 + int(j))

    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(ok_files[i])
    return groups
