"""Gom ảnh gần giống nhau bằng perceptual hash (phash)."""
from collections import defaultdict

import imagehash
import numpy as np
from PIL import Image


def phash_groups(files, thr_bits=4):
    """Hai ảnh có phash lệch <= thr_bits bit là trùng/gần trùng.
    Trả về ({root: [files]}, [file không đọc được])."""
    H, ok_files, unreadable = [], [], []
    for f in files:
        try:
            H.append(int(str(imagehash.phash(Image.open(f))), 16))
            ok_files.append(f)
        except OSError:
            unreadable.append(f)
    H = np.array(H, dtype=np.uint64)   # phash 64 bit: XOR + bitwise_count = khoảng cách Hamming

    n = len(H)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n - 1):
        d = np.bitwise_count(H[i + 1:] ^ H[i])
        for j in np.where(d <= thr_bits)[0]:
            ri, rj = find(i), find(i + 1 + int(j))
            if ri != rj:
                parent[rj] = ri

    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(ok_files[i])
    return groups, unreadable
