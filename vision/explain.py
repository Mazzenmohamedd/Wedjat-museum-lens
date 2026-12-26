import argparse

import cv2
import numpy as np
import torch
from PIL import Image

from . import ROOT, load_catalog, load_image, project_module, require

ENCODER = "dinov3-base"
OPACITY = 0.5


def object_box(image):
    box = project_module("search").load_cropper().find([image])[0]
    return tuple(int(side) for side in box) if box else (0, 0, *image.size)


def content_box(image, size):
    scale = size / max(image.size)
    width, height = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    left, top = round((size - width) * 0.5), round((size - height) * 0.5)
    return left, top, left + width, top + height


def patch_features(encoder, image):
    pixels = torch.from_numpy(encoder.prepare(image)[None]).to(encoder.device)
    with torch.inference_mode():
        tokens = encoder.model.forward_features(pixels)[0, encoder.model.num_prefix_tokens:]
    side = round(len(tokens) ** 0.5)
    centers = (np.arange(side) + 0.5) * encoder.size / side
    left, top, right, bottom = content_box(image, encoder.size)
    inside = np.outer((centers >= top) & (centers < bottom), (centers >= left) & (centers < right))
    if not inside.any():
        raise ValueError("Image is too narrow to explain")
    return torch.nn.functional.normalize(tokens.float(), dim=-1), side, inside


def patch_similarity(visitor, match):
    encoder = project_module("search").load_encoder(ENCODER)
    seen, _, seen_inside = patch_features(encoder, visitor)
    found, side, inside = patch_features(encoder, match)
    seen = seen[torch.from_numpy(seen_inside.ravel()).to(seen.device)]

    scores = (found @ seen.T).max(dim=1).values.cpu().numpy().reshape(side, side)
    low, high = scores[inside].min(), scores[inside].max()
    scores = np.clip((scores - low) / max(high - low, 1e-6), 0, 1).astype(np.float32)
    scores[~inside] = 0

    square = cv2.resize(scores, (encoder.size, encoder.size), interpolation=cv2.INTER_CUBIC)
    left, top, right, bottom = content_box(match, encoder.size)
    return cv2.resize(square[top:bottom, left:right], match.size, interpolation=cv2.INTER_LINEAR)


def explain_match(visitor_image, catalog_image):
    visitor, match = load_image(visitor_image), load_image(catalog_image)
    left, top, right, bottom = box = object_box(match)
    heat = np.zeros((match.height, match.width), np.float32)
    heat[top:bottom, left:right] = patch_similarity(visitor.crop(object_box(visitor)), match.crop(box))
    colored = cv2.applyColorMap((np.clip(heat, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return Image.blend(match, Image.fromarray(cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)), OPACITY)


def catalog_photo(object_id):
    catalog = load_catalog(["object_id", "image"])
    rows = catalog[catalog.object_id == int(object_id)]
    if rows.empty:
        raise ValueError(f"Unknown object_id: {object_id}")
    name = rows.image.iloc[0]
    for path in (ROOT / "data" / "images" / name, ROOT / "data" / "images_gem" / name, ROOT / name):
        if path.is_file():
            return path
    return require(ROOT / "data" / "images" / name, "See data/README.md")


def explain_object(visitor_image, object_id):
    return explain_match(visitor_image, catalog_photo(object_id))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("visitor")
    parser.add_argument("object_id", type=int)
    parser.add_argument("--out", default="heatmap.jpg")
    args = parser.parse_args()
    explain_object(args.visitor, args.object_id).save(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
