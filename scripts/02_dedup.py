"""Loại ảnh trùng bằng perceptual hash. Ghi số ảnh trước/sau và dataset nào
trùng dataset nào nhiều nhất vào docs/dataset_audit.md.

Logic hash/gộp nhóm nằm ở lpr.dedup.phash_groups (dùng chung với
scripts/phase1_build_pool.py)."""
from lpr.dedup import phash_groups

if __name__ == "__main__":
    import glob

    files = sorted(glob.glob("/content/plate_all/images/*"))
    groups = phash_groups(files)
    print("số ảnh:", len(files), "| số nhóm:", len(groups), "| số ảnh bị coi là trùng:", len(files) - len(groups))
