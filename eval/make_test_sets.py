import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "eval"
NEGATIVES = 200
SEED = 42
SAME_PICTURE = 4


def is_color(path):
    with Image.open(ROOT / path) as image:
        image.draft("RGB", (64, 64))
        pixels = np.asarray(image.convert("RGB").resize((64, 64)), int)
    return (pixels.max(axis=2) - pixels.min(axis=2)).mean() >= 2


def file_hash(path):
    return hashlib.md5((ROOT / path).read_bytes()).hexdigest()


def small_gray(path):
    with Image.open(ROOT / path) as image:
        image.draft("L", (128, 128))
        return np.asarray(image.convert("L").resize((32, 32)), float)


def more_views(queries):
    more = pd.read_csv(ROOT / "data" / "more_photos.csv")
    more = more[~more.path.map(file_hash).isin(set(queries.query_path.map(file_hash)))]
    query_of = queries.set_index("object_id").query_path
    keep = []
    for path, object_id in zip(more.path, more.object_id):
        query = query_of.get(object_id)
        same = query is not None and np.abs(small_gray(path) - small_gray(query)).mean() < SAME_PICTURE
        keep.append(not same)
    return more[keep]


def make_queries(df, split):
    df = df[(df.split == split) & (df.n_images > 1) & ~df.is_bw & ~df.shares_photo]
    queries = pd.DataFrame({
        "query_path": ["data/images/" + extras[0] for extras in df.extra_images],
        "object_id": df.object_id,
    })
    queries = queries[queries.query_path.map(is_color)]
    negatives = queries.sample(NEGATIVES, random_state=SEED).index
    queries["in_catalog"] = ~queries.index.isin(negatives)
    return queries


def make_index(df, queries):
    photos = pd.DataFrame({
        "path": [["data/images/" + name for name in [image, *extras]]
                 for image, extras in zip(df.image, df.extra_images)],
        "object_id": df.object_id,
    }).explode("path")
    photos = pd.concat([photos, more_views(queries)])
    removed = queries.object_id[~queries.in_catalog]
    return photos[~photos.path.isin(queries.query_path) & ~photos.object_id.isin(removed)]


def main():
    df = pd.read_parquet(ROOT / "data" / "catalog.parquet")
    df["shares_photo"] = df.image_group.duplicated(keep=False)
    val, test = make_queries(df, "val"), make_queries(df, "test")
    index = make_index(df, pd.concat([val, test]))

    val.to_csv(EVAL / "val_multiview.csv", index=False)
    test.to_csv(EVAL / "test_multiview.csv", index=False)
    index.to_csv(EVAL / "index_photos.csv", index=False)
    for name, queries in (("val", val), ("test", test)):
        print(f"{name}: {queries.in_catalog.sum()} in the catalog, {(~queries.in_catalog).sum()} not")
    print(f"index: {len(index)} photos of {index.object_id.nunique()} objects")


if __name__ == "__main__":
    main()
