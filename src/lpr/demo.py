"""Demo Stage 1 trên localhost: upload hoặc dán ảnh, hiện box biển số (xem scripts/demo.py)."""
import json
import time
from pathlib import Path

import cv2
import numpy as np

from lpr.device import get_device

TABLE_HEADERS = ["#", "x_c", "y_c", "w", "h", "conf"]  # tâm + kích thước theo pixel ảnh gốc, như output trong báo cáo


def load_run(run_dir):
    """Đọc best.pt và summary.json của run; trả (model, cấu hình đã khóa)."""
    run_dir = Path(run_dir)
    weights = run_dir / "best.pt"
    if not weights.is_file():
        weights = run_dir / "weights" / "best.pt"  # bố cục thư mục run gốc của Ultralytics
    summary_path = run_dir / "summary.json"
    if not weights.is_file():
        raise SystemExit(f"Không thấy best.pt trong {run_dir} -- trỏ --run-dir (hoặc env LPR_STAGE1_RUN_DIR) tới thư mục run")
    if not summary_path.is_file():
        raise SystemExit(f"Không thấy {summary_path} -- chạy mục 6 của notebook Stage 1 sau khi khóa ngưỡng")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for key in ("chosen_conf", "imgsz"):
        if summary.get(key) is None:
            raise SystemExit(f"summary.json thiếu {key} -- khóa ngưỡng trong notebook Stage 1 rồi đo test")
    if summary.get("nms") is not False:
        raise SystemExit("summary.json không ghi nms=false -- run này không phải suy luận NMS-free; chạy lại bằng notebook Stage 1 mới")

    from ultralytics import YOLO  # import trong hàm: module vẫn nạp nhanh khi chưa cài ultralytics

    model = YOLO(str(weights))
    cfg = {
        "conf": float(summary["chosen_conf"]),
        "imgsz": int(summary["imgsz"]),
        "run_id": summary.get("run_id", run_dir.name),
        "ultralytics_version": summary.get("ultralytics_version"),
    }
    return model, cfg


def detect_plates(model, image_rgb, conf, imgsz):
    """image_rgb: ndarray HxWx3 RGB; trả (mảng box xyxy+conf Nx5, thời gian ms)."""
    start = time.perf_counter()
    result = model.predict(
        image_rgb, conf=conf, nms=False, imgsz=imgsz, device=get_device(), verbose=False  # nms=False: NMS-free như lúc đánh giá
    )[0]
    ms = (time.perf_counter() - start) * 1000
    xyxy = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    boxes = np.concatenate([xyxy, scores[:, None]], axis=1) if len(scores) else np.zeros((0, 5))
    return boxes, ms


def draw_boxes(image_rgb, boxes):
    """Vẽ box và conf lên bản sao của ảnh; độ dày nét theo cỡ ảnh vì frame 1920 px."""
    out = image_rgb.copy()
    thickness = max(2, out.shape[1] // 640)
    for x1, y1, x2, y2, score in boxes:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        # bóng đen đậm hơn, lệch xuống phải: box xanh không chìm trên nền sáng hoặc nhiều chi tiết
        d = max(1, thickness // 2)  # biển nhỏ (~10-20 px) nên bóng lệch ít để không nuốt box
        cv2.rectangle(out, (p1[0] + d, p1[1] + d), (p2[0] + d, p2[1] + d), (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.rectangle(out, p1, p2, (0, 255, 0), thickness, cv2.LINE_AA)
        label, origin = f"{score:.2f}", (p1[0], max(12, p1[1] - 6))
        font, scale, width = cv2.FONT_HERSHEY_SIMPLEX, thickness / 5, max(1, thickness // 2)
        cv2.putText(out, label, origin, font, scale, (0, 0, 0), width + 2, cv2.LINE_AA)  # viền chữ
        cv2.putText(out, label, origin, font, scale, (0, 255, 0), width, cv2.LINE_AA)
    return out


def boxes_to_rows(boxes):
    """Chuyển box xyxy sang hàng bảng (x_c, y_c, w, h, conf); giữ 1 chữ số thập phân vì biển nhỏ chỉ vài px."""
    return [
        [i + 1, round((x1 + x2) / 2, 1), round((y1 + y2) / 2, 1), round(x2 - x1, 1), round(y2 - y1, 1), round(s, 3)]
        for i, (x1, y1, x2, y2, s) in enumerate(boxes.astype(float).tolist())  # tolist: số Python thuần cho bảng Gradio
    ]


def build_app(model, cfg):
    """Dựng giao diện Gradio; dùng conf đã khóa trên val, không cho chỉnh."""
    import gradio as gr  # import trong hàm: chỉ cần khi chạy demo

    def run(image):
        if image is None:
            raise gr.Error("Chưa có ảnh -- tải ảnh lên hoặc dán từ clipboard (Ctrl/Cmd+V)")
        # conf cố định như đã khóa trên val
        boxes, ms = detect_plates(model, image, cfg["conf"], cfg["imgsz"])
        info = f"{len(boxes)} biển, {ms:.0f} ms (imgsz={cfg['imgsz']}, device={get_device()})"
        return draw_boxes(image, boxes), boxes_to_rows(boxes), info

    with gr.Blocks(title="Demo Stage 1 -- detect biển số") as app:
        gr.Markdown(
            f"## Demo Stage 1: detect biển số (YOLO26s)\n"
            f"Run `{cfg['run_id']}`, imgsz cố định {cfg['imgsz']} như lúc train. "
            f"Ngưỡng là giá trị đã khóa trên val: conf {cfg['conf']}; suy luận NMS-free nên không có NMS IoU."
        )
        with gr.Row():
            with gr.Column():
                image = gr.Image(sources=["upload", "clipboard"], type="numpy", label="Ảnh đầu vào")
                button = gr.Button("Nhận diện", variant="primary")
            with gr.Column():
                output = gr.Image(label="Kết quả", type="numpy")
                info = gr.Textbox(label="Thông tin", interactive=False)
        table = gr.Dataframe(headers=TABLE_HEADERS, label="Box (toạ độ pixel ảnh gốc)", interactive=False)
        button.click(run, [image], [output, table, info])
    return app
