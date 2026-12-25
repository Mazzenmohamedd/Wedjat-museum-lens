"""Turn the clean museum queries into photos like the ones a visitor takes with a phone.

    python eval/make_visitor_set.py

Each query gets one photo per distortion, and one with everything together ("all").
The backgrounds are blurred pieces of the gem_test photos, so download those first:
    python experiments/gem_test.py download

Output: eval/visitor_images/ (not in git) and eval/val_visitor.csv, eval/test_visitor.csv with the
columns of the multiview files plus distortion.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "eval"
IMAGES = EVAL / "visitor_images"
BACKGROUNDS = sorted((ROOT / "gem_test" / "images").glob("*.jpg"))


def angle(image, rng):
    """The camera is 15 to 30 degrees to one side, and a little up or down."""
    h, w = image.shape[:2]
    side = np.radians(rng.uniform(15, 30) * rng.choice([-1, 1]))
    up = np.radians(rng.uniform(-10, 10))
    corners = np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2
    distance = 1.5 * max(h, w)
    depth = distance + corners[:, 0] * np.sin(side) + corners[:, 1] * np.sin(up)
    seen = corners * [np.cos(side), np.cos(up)] * distance / depth[:, None]
    seen -= seen.min(axis=0)
    size = np.ceil(seen.max(axis=0)).astype(int)
    matrix = cv2.getPerspectiveTransform(np.float32(corners + [w / 2, h / 2]), np.float32(seen))
    return cv2.warpPerspective(image, matrix, size.tolist(), borderMode=cv2.BORDER_REPLICATE)


def blur(image, rng):
    """Out of focus, plus a small shake of the hand."""
    image = cv2.GaussianBlur(image, (0, 0), rng.uniform(1.5, 3))
    length = int(rng.integers(5, 12))
    return cv2.blur(image, (length, 1) if rng.random() < 0.5 else (1, length))


def glare(image, rng):
    """One to three soft white reflections, like lamps on the glass."""
    h, w = image.shape[:2]
    light = np.zeros((h, w), np.float32)
    for _ in range(rng.integers(1, 4)):
        center = (int(rng.uniform(0.2, 0.8) * w), int(rng.uniform(0.2, 0.8) * h))
        size = (int(rng.uniform(0.05, 0.2) * w), int(rng.uniform(0.05, 0.2) * h))
        cv2.ellipse(light, center, size, rng.uniform(0, 180), 0, 360, 1, -1)
    light = cv2.GaussianBlur(light, (0, 0), 0.04 * max(h, w))[..., None] * 0.9
    return (image * (1 - light) + 255 * light).astype(np.uint8)


def crop(image, rng):
    """10 to 30 percent of the width and of the height is outside the photo."""
    h, w = image.shape[:2]
    keep_h, keep_w = (np.array([h, w]) * rng.uniform(0.7, 0.9, 2)).astype(int)
    top, left = rng.integers(0, h - keep_h + 1), rng.integers(0, w - keep_w + 1)
    return image[top:top + keep_h, left:left + keep_w]


def object_mask(image):
    """1 where the object is, 0 on the plain museum background."""
    scale = 160 / max(image.shape)  # a small copy is enough, and much faster
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]

    # The background is a smooth color: fit it on the edges of the photo, the object differs from it
    y, x = np.mgrid[-1:1:h * 1j, -1:1:w * 1j]
    terms = np.stack([np.ones((h, w)), x, y, x * y, x ** 2, y ** 2], axis=-1)
    edge = (abs(x) > 0.9) | (abs(y) > 0.9)
    weights = np.linalg.lstsq(terms[edge], small[edge].astype(float), rcond=None)[0]
    different = np.abs(small - terms @ weights).max(axis=2) > 25

    # grabCut makes the outline precise
    mask = np.where(different, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    mask[edge & ~different] = cv2.GC_BGD
    if 0.02 < different.mean() < 0.95:
        cv2.setRNGSeed(0)
        cv2.grabCut(small, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 2, cv2.GC_INIT_WITH_MASK)
    mask = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    sizes = cv2.connectedComponentsWithStats(mask)[2][1:, cv2.CC_STAT_AREA]
    if max(sizes, default=0) < 0.02 * mask.size:  # only crumbs found: use the whole photo
        mask[:] = 1
    mask = mask.astype(np.float32)
    return cv2.resize(mask, (image.shape[1], image.shape[0]))


def background(image, rng):
    """Cut the object out and put it in a blurred museum hall, filling 50 to 80 percent of it."""
    mask = object_mask(image)
    rows, cols = np.where(mask.max(axis=1) > 0.5)[0], np.where(mask.max(axis=0) > 0.5)[0]
    around = np.s_[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    image, mask = image[around], cv2.GaussianBlur(mask, (0, 0), 1)[around][..., None]

    h, w = image.shape[:2]
    side = int(max(h, w) / rng.uniform(0.5, 0.8))
    hall = cv2.imread(str(rng.choice(BACKGROUNDS)))
    hall = cv2.GaussianBlur(cv2.resize(crop(hall, rng), (side, side)), (0, 0), side / 60)
    top, left = rng.integers(0, side - h + 1), rng.integers(0, side - w + 1)
    place = hall[top:top + h, left:left + w]
    place[:] = image * mask + place * (1 - mask)
    return hall


def everything(image, rng):
    for change in (background, angle, glare, blur):
        image = change(image, rng)
    return image


DISTORTIONS = {"angle": angle, "blur": blur, "glare": glare, "crop": crop,
               "background": background, "all": everything}


def make_photos(query_path):
    """All distortions of one query. The seed is the file name, so every run gives the same photos."""
    cv2.setNumThreads(1)
    image = cv2.imread(str(ROOT / query_path))
    name = Path(query_path).stem
    paths = []
    for number, (distortion, change) in enumerate(DISTORTIONS.items()):
        rng = np.random.default_rng([int(name.replace("_", "")), number])
        path = IMAGES / f"{name}_{distortion}.jpg"
        photo = change(image, rng)
        scale = 512 / max(photo.shape)
        photo = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(path), photo, [cv2.IMWRITE_JPEG_QUALITY, 85])
        paths.append(path.relative_to(ROOT).as_posix())
    return paths


def main():
    if not BACKGROUNDS:
        raise SystemExit("gem_test/images is empty: run python experiments/gem_test.py download")
    IMAGES.mkdir(exist_ok=True)
    for split in ("val", "test"):
        queries = pd.read_csv(EVAL / f"{split}_multiview.csv")
        with ProcessPoolExecutor(8) as pool:
            queries["query_path"] = list(pool.map(make_photos, queries.query_path, chunksize=8))
        queries["distortion"] = [list(DISTORTIONS)] * len(queries)
        queries = queries.explode(["query_path", "distortion"])
        queries.to_csv(EVAL / f"{split}_visitor.csv", index=False)
        print(f"{split}: {len(queries)} photos")


if __name__ == "__main__":
    main()
