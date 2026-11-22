"""Demo Stage 1 trên localhost: upload hoặc dán ảnh, hiện box biển số.

Chạy: PYTHONPATH=src python scripts/demo.py   (model ở weights/stage1/, đổi bằng env LPR_STAGE1_RUN_DIR)
"""
import argparse

from lpr import config, demo


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--conf", type=float, help="ghi đè conf (mặc định chosen_conf trong summary.json)")
    ap.add_argument("--port", type=int, default=config.DEMO_PORT, help="cổng")
    a = ap.parse_args()

    model, cfg = demo.load_run(config.STAGE1_RUN_DIR)
    cfg["conf"] = a.conf or cfg["conf"]
    demo.build_app(model, cfg).launch(server_name=config.DEMO_HOST, server_port=a.port)


if __name__ == "__main__":
    main()
