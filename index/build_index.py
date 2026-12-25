"""Encode every photo that the search may answer with.

    python index/build_index.py siglip
    python index/build_index.py dinov3-base

Writes two files with object_id and x. One row per photo: the vector of the whole photo and the one of the
cropped photo, side by side.
  checkpoints/dinov3-base.npz       for every measurement: without the photos of the val and test sets
  checkpoints/dinov3-base_all.npz   for the app: every photo we have. Never measure with it, it knows the answers
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from cropper import crop_files
from encoders import Encoder
from search import CHECKPOINTS, join

ROOT = Path(__file__).resolve().parents[1]
BATCH = 32
SAVE_EVERY = 1600


def index_photos():
    """The photos for measuring: Met (eval/index_photos.csv), GEM videos, and the GEM catalog."""
    return with_gem([pd.read_csv(ROOT / "eval" / "index_photos.csv")])


def all_photos():
    """The photos for the app: also those of the val and test sets."""
    met = explode_photos(pd.read_parquet(ROOT / "data" / "catalog.parquet"), "data/images/")
    more = pd.read_csv(ROOT / "data" / "more_photos.csv")
    videos = [pd.read_csv(ROOT / "eval" / f"{split}_gem.csv").rename(columns={"query_path": "path"})
              for split in ("val", "test")]
    return with_gem([met, more, *videos])


def explode_photos(catalog, folder):
    """One row per photo instead of one per object."""
    paths = [[folder + name for name in (image, *extras)] for image, extras in zip(catalog.image, catalog.extra_images)]
    return catalog.assign(path=paths).explode("path")


def with_gem(photos):
    photos = photos + [pd.read_csv(ROOT / "data" / "gem_video_photos.csv")]
    gem_file = ROOT / "data" / "catalog_gem.parquet"
    if gem_file.exists():
        photos.append(explode_photos(pd.read_parquet(gem_file), "data/images_gem/"))
    return pd.concat(photos)[["path", "object_id"]]


def encode_files(name, paths):
    """Vectors of the photo files, in the same order.

    Every vector is kept in checkpoints/<name>_photos.npz, so a photo is encoded only once,
    and a run that was stopped continues where it was.
    """
    cache = CHECKPOINTS / f"{name}_photos.npz"
    done = {}
    if cache.exists():
        with np.load(cache) as data:
            done = dict(zip(data["path"].tolist(), data["x"]))
    todo = [path for path in dict.fromkeys(paths) if path not in done]
    if todo:
        CHECKPOINTS.mkdir(exist_ok=True)
        encoder = Encoder(name)
        start = time.time()

        def load(path):
            with Image.open(ROOT / path) as image:
                return encoder.prepare(image)

        with ThreadPoolExecutor(4) as pool:
            for i in range(0, len(todo), BATCH):
                batch = todo[i:i + BATCH]
                done.update(zip(batch, encoder.encode_prepared(list(pool.map(load, batch)))))
                count = i + len(batch)
                if count == len(todo) or count % SAVE_EVERY == 0:
                    save(cache, path=np.array(list(done)), x=np.stack(list(done.values())))
                    print(f"{name}: {count}/{len(todo)}, {count / (time.time() - start):.0f} photos/s", flush=True)
    return np.stack([done[path] for path in paths])


def save(file, **arrays):
    """Write next to the file first: stopping in the middle never leaves half a file."""
    partial = file.with_name("partial_" + file.name)
    np.savez(partial, **arrays)
    partial.replace(file)


def main(name):
    for file, photos in ((f"{name}.npz", index_photos()), (f"{name}_all.npz", all_photos())):
        vectors = join([encode_files(name, photos.path), encode_files(name, crop_files(photos.path))])
        save(CHECKPOINTS / file, object_id=photos.object_id.to_numpy(), x=vectors)
        print(f"{file}: {len(photos)} photos, {photos.object_id.nunique()} objects")


if __name__ == "__main__":
    main(sys.argv[1])
