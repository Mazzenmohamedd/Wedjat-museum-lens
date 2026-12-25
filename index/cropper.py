"""Find the object in a photo and cut away the museum around it.

    cropper = Cropper()
    photo = cropper.crop(image)     # the same photo if no object is found

The model is the YOLO of index/train_yolo.py.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CROPS = "checkpoints/crops"
MIN_SCORE = 0.25
BATCH = 32
MARGIN = 0.05


class Cropper:
    def __init__(self):
        import torch
        from ultralytics import YOLO
        self.model = YOLO(ROOT / "checkpoints" / "yolo.pt")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def find(self, images):
        """For each photo the box with the best score as (left, top, right, bottom), or None."""
        found = self.model.predict(images, conf=MIN_SCORE, max_det=1, batch=BATCH, rect=False,
                                   device=self.device, verbose=False)
        return [photo.boxes.xyxy[0].tolist() if len(photo.boxes) else None for photo in found]

    def crop(self, image):
        return cut(image, self.find([image])[0])


def cut(image, box):
    if box is None:
        return image
    left, top, right, bottom = box
    margin = MARGIN * max(right - left, bottom - top)
    return image.crop((max(0, int(left - margin)), max(0, int(top - margin)),
                       min(image.width, int(right + margin)), min(image.height, int(bottom + margin))))


def read(path):
    with Image.open(ROOT / path) as image:
        return image.convert("RGB")


def crop_files(paths):
    """Save the cropped photos under checkpoints/crops/. Returns their paths, in the same order."""
    cropped = [f"{CROPS}/{path}" for path in paths]
    todo = [(path, new) for path, new in zip(paths, cropped) if not (ROOT / new).exists()]
    if todo:
        cropper = Cropper()
        for folder in {(ROOT / new).parent for _, new in todo}:
            folder.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(4) as pool:
            for i in range(0, len(todo), BATCH):
                old_paths, new_paths = zip(*todo[i:i + BATCH])
                images = list(pool.map(read, old_paths))
                for image, box, new in zip(images, cropper.find(images), new_paths):
                    cut(image, box).save(ROOT / new, quality=95)
                if i % (100 * BATCH) == 0:
                    print(f"cropped {i}/{len(todo)}", flush=True)
    return cropped
