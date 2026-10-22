# CHƯA DÙNG Ở PHASE 1 -- eval toàn pipeline (cần cả Stage 2), xem lại khi Stage 2 xong.
# Import lpr.eval_utils bên dưới sẽ lỗi vì module này đã bị xoá cùng lượt dọn Phase 1 -- viết lại khi cần.
"""End-to-end eval trên tập test tự chụp (real_test.csv): exact-match,
character accuracy, latency, phân loại lỗi.

real_test.csv: 1 dòng = 1 biển, cột image,x1,y1,x2,y2,plate_text -- một ảnh có
thể có nhiều dòng (nhiều biển). Ghép box dự đoán với box ground-truth bằng IoU
(lpr.eval_utils.match_boxes) vì Stage 1 có thể detect nhiều biển/ảnh, không
còn giả định 1 biển/ảnh."""
import time

import cv2
import pandas as pd

from lpr.eval_utils import levenshtein, match_boxes, norm


def _error_type(pred, gt):
    edit_dist = levenshtein(pred, gt)
    if edit_dist == 0:
        error_type = "ok"
    elif len(pred) < len(gt):
        error_type = "char_missing"
    elif len(pred) > len(gt):
        error_type = "char_extra"
    else:
        error_type = "char_substitution"
    return edit_dist, error_type


def eval_e2e(pipe, csv_path, img_dir):
    df = pd.read_csv(csv_path)
    rows, times = [], []
    for image, group in df.groupby("image"):
        img = cv2.imread(f"{img_dir}/{image}")
        gt_boxes = list(zip(group["x1"], group["y1"], group["x2"], group["y2"]))
        gt_texts = [norm(t) for t in group["plate_text"]]

        t0 = time.time()
        preds = pipe(img)
        times.append((time.time() - t0) * 1000)

        pred_boxes = [p["bbox"] for p in preds]
        pairs = match_boxes(pred_boxes, gt_boxes)
        matched_pred_idxs = {pred_idx for pred_idx, _ in pairs}
        matched_gt_idxs = {gt_idx for _, gt_idx in pairs}

        for pred_idx, gt_idx in pairs:
            pred_text = norm(preds[pred_idx]["text"])
            gt_text = gt_texts[gt_idx]
            edit_dist, error_type = _error_type(pred_text, gt_text)
            rows.append({"image": image, "gt": gt_text, "pred": pred_text, "type": error_type, "dist": edit_dist})
        for gt_idx, gt_text in enumerate(gt_texts):   # biển thật không detect được
            if gt_idx not in matched_gt_idxs:
                rows.append({"image": image, "gt": gt_text, "pred": "", "type": "plate_miss", "dist": len(gt_text)})
        for pred_idx, p in enumerate(preds):   # box detect ra nhưng không khớp biển thật nào (dương tính giả)
            if pred_idx not in matched_pred_idxs:
                pred_text = norm(p["text"])
                rows.append({"image": image, "gt": "", "pred": pred_text, "type": "false_positive", "dist": len(pred_text)})
    out = pd.DataFrame(rows)
    print(
        f"đọc đúng cả biển: {(out['type'] == 'ok').mean():.3f} | "
        f"đúng theo ký tự: {1 - out['dist'].sum() / sum(len(g) for g in out['gt']):.3f} | "
        f"thời gian TB: {sum(times) / len(times):.0f} ms"
    )
    print(out["type"].value_counts())
    out.to_csv("error_analysis.csv", index=False)
    return out
