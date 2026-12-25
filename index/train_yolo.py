"""Train YOLO to find the object that a visitor photographs. A few minutes on a GPU.

    pip install ultralytics
    python index/make_yolo_data.py
    python index/train_yolo.py          # writes checkpoints/yolo.pt
"""
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    model = YOLO("yolo11n.pt")
    model.train(data=ROOT / "yolo_data" / "data.yaml", epochs=10, imgsz=416, batch=16, seed=0,
                workers=0,
                mosaic=0,
                project=ROOT / "checkpoints", name="yolo", exist_ok=True, plots=False)
    shutil.copy(model.trainer.best, ROOT / "checkpoints" / "yolo.pt")


if __name__ == "__main__":
    main()
