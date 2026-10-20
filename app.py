"""Demo Gradio. Đổi reader nếu dùng approach khác approach 1."""
import cv2
import gradio as gr

from lpr.pipeline import LPRPipeline
from lpr.readers import YoloCharReader

pipe = LPRPipeline("weights/plate_det_best.pt", YoloCharReader("weights/char_det_best.pt"))


def predict(img_rgb):
    img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    res = pipe(img)
    for r in res:
        x1, y1, x2, y2 = r["bbox"]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(img, r["text"], (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), "\n".join(r["text"] for r in res)


if __name__ == "__main__":
    gr.Interface(
        predict, gr.Image(), [gr.Image(), gr.Textbox()],
        title="Nhận diện biển số xe Việt Nam",
    ).launch(share=True)
