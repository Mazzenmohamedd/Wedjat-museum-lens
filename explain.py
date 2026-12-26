"""Show which parts of a catalog photo look like the visitor's photo (DINOv2 patches).

This is a visual aid. The search itself ranks with SigLIP + DINOv3, so the heatmap
is not the exact reason for the ranking.
"""
import argparse
from functools import lru_cache

import numpy as np
from PIL import Image

from . import ROOT, load_catalog, load_image, project_module, require

ENCODER = "dinov2-base"
OPACITY = 0.5


@lru_cache(maxsize=1)
def load_encoder():
    return project_module("encoders").Encoder(ENCODER)


def content_box(image, size):
    """Where the photo sits inside the gray square made by Encoder.prepare."""
    scale = size / max(image.size)
    width, height = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    left, top = round((size - width) * 0.5), round((size - height) * 0.5)
    return left, top, left + width, top + height


def patch_features(encoder, image):
    """Normalized patch vectors, their grid side, and which patches hold the photo."""
    import torch

    pixels = torch.from_numpy(encoder.prepare(image)[None]).to(encoder.device)
    with torch.inference_mode():
        tokens = encoder.model(pixel_values=pixels).last_hidden_state[0, 1:]
    side = int(round(len(tokens) ** 0.5))
    patch = encoder.size / side
    centers = (np.arange(side) + 0.5) * patch
    left, top, right, bottom = content_box(image, encoder.size)
    inside = np.outer((centers >= top) & (centers < bottom), (centers >= left) & (centers < right))
    if not inside.any():
        raise ValueError("Image is too narrow to explain")
    return torch.nn.functional.normalize(tokens.float(), dim=-1), side, inside


def explain_match(visitor_image, catalog_image):
    """Return the catalog image with a heatmap. Red = most similar to the visitor photo.

    Colors are relative to this pair only. They are not a match score.
    """
    import cv2
    import torch

    visitor, match = load_image(visitor_image), load_image(catalog_image)
    encoder = load_encoder()
    seen, _, seen_inside = patch_features(encoder, visitor)
    found, side, inside = patch_features(encoder, match)
    seen = seen[torch.from_numpy(seen_inside.ravel()).to(seen.device)]

    scores = (found @ seen.T).max(dim=1).values.cpu().numpy().reshape(side, side)
    low, high = scores[inside].min(), scores[inside].max()
    scores = np.clip((scores - low) / max(high - low, 1e-6), 0, 1).astype(np.float32)
    scores[~inside] = 0

    square = cv2.resize(scores, (encoder.size, encoder.size), interpolation=cv2.INTER_CUBIC)
    left, top, right, bottom = content_box(match, encoder.size)
    heat = cv2.resize(square[top:bottom, left:right], match.size, interpolation=cv2.INTER_LINEAR)
    colored = cv2.applyColorMap((np.clip(heat, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    return Image.blend(match, Image.fromarray(colored), OPACITY)


def catalog_photo(object_id):
    """Path of the main catalog photo of an object."""
    catalog = load_catalog(["object_id", "image"])
    rows = catalog[catalog.object_id == int(object_id)]
    if rows.empty:
        raise ValueError(f"Unknown object_id: {object_id}")
    name = rows.image.iloc[0]
    # Met and GEM store a file name, GEM video frames a path from the repo root
    for path in (ROOT / "data" / "images" / name, ROOT / "data" / "images_gem" / name, ROOT / name):
        if path.is_file():
            return path
    return require(ROOT / "data" / "images" / name, "See data/README.md")


def explain_object(visitor_image, object_id):
    return explain_match(visitor_image, catalog_photo(object_id))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("visitor")
    parser.add_argument("object_id", type=int)
    parser.add_argument("--out", default="heatmap.jpg")
    args = parser.parse_args()
    explain_object(args.visitor, args.object_id).save(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()