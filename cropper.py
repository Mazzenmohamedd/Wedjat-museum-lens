"""Find the artifact in a visitor photo with OWLv2 (zero-shot detection)."""
import argparse
import os
from functools import lru_cache
from pathlib import Path

from . import load_image

MODEL_ID = "google/owlv2-base-patch16-ensemble"
PROMPTS = [f"a photo of {thing}" for thing in (
    "an ancient statue", "a statuette", "a vase", "a jar", "a stone relief", "a carved stela",
    "an amulet", "a scarab", "a piece of jewelry", "a necklace")]
MIN_SCORE = 0.15      # starting value, tune on real visitor photos
MIN_AREA = 0.01       # ignore boxes under 1% of the photo
AREA_WEIGHT = 0.5     # rank = score * area_fraction ** AREA_WEIGHT
PADDING = 0.10


@lru_cache(maxsize=1)
def load_detector():
    import torch
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    local = Path(os.environ.get("MODELS_DIR", "models")) / "owlv2-base"
    source = local if local.exists() else MODEL_ID
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        processor = Owlv2Processor.from_pretrained(source)
        model = Owlv2ForObjectDetection.from_pretrained(source).eval().to(device)
    except OSError as error:
        raise RuntimeError(f"Could not load OWLv2 from {source}: {error}") from error
    return processor, model, device


def detect(image):
    """Return [(score, [left, top, right, bottom]), ...] in pixels of the image."""
    import torch

    processor, model, device = load_detector()
    inputs = processor(text=[PROMPTS], images=image, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
    # transformers undoes OWLv2's square padding when given the real (height, width)
    result = processor.post_process_grounded_object_detection(
        outputs, threshold=MIN_SCORE, target_sizes=[(image.height, image.width)])[0]
    return list(zip(result["scores"].tolist(), result["boxes"].tolist()))


def best_box(detections, width, height):
    best, best_rank = None, 0.0
    for score, (left, top, right, bottom) in detections:
        left, top = max(0.0, left), max(0.0, top)
        right, bottom = min(float(width), right), min(float(height), bottom)
        area = max(0.0, right - left) * max(0.0, bottom - top) / (width * height)
        rank = score * area ** AREA_WEIGHT
        if score >= MIN_SCORE and area >= MIN_AREA and rank > best_rank:
            best, best_rank = (left, top, right, bottom), rank
    return best


def pad_box(box, width, height):
    left, top, right, bottom = box
    dx, dy = PADDING * (right - left), PADDING * (bottom - top)
    return (max(0, int(left - dx)), max(0, int(top - dy)),
            min(width, int(right + dx + 0.5)), min(height, int(bottom + dy + 0.5)))


def detect_and_crop(image):
    """Return (cropped_image, box). With no reliable object: (original_image, None).

    The box refers to the image after its EXIF rotation is applied.
    """
    image = load_image(image)
    box = best_box(detect(image), *image.size)
    if box is None:
        return image, None
    box = pad_box(box, *image.size)
    return image.crop(box), box


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--out", default="crop.jpg")
    args = parser.parse_args()
    cropped, box = detect_and_crop(args.image)
    cropped.save(args.out)
    print(f"box: {box}, saved {args.out}")


if __name__ == "__main__":
    main()