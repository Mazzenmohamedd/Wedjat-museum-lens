"""Does the cropper help? The same encoders and photos, with and without it.

    python index/compare_cropper.py val      # decide here
    python index/compare_cropper.py test     # the final numbers

  no crop      the photos as they are
  crop query   only the visitor's photo is cropped
  crop both    the photos of the catalog are cropped too
  full + crop  average of the similarity of the full photos and of the cropped ones

The visitor photos are the six distortions of make_visitor_set.py; "visitor" is all of them together.

Writes index/cropper_val.csv or index/cropper_test.csv.
"""
import sys

import numpy as np
import pandas as pd

from build_index import ROOT, encode_files, index_photos
from cropper import crop_files
from search import join

ENCODERS = ["clip", "siglip", "siglip2", "dinov2-base", "dinov3-base", "siglip+dinov2-base",
            "siglip2+dinov2-base", "siglip+dinov3-base", "siglip2+dinov3-base"]
DISTORTIONS = ["angle", "blur", "glare", "crop", "background", "all"]


def read_queries(split):
    """All photos to search for, with the column `photos`: clean, gem or the distortion."""
    clean = pd.read_csv(ROOT / "eval" / f"{split}_multiview.csv").assign(photos="clean")
    visitor = pd.read_csv(ROOT / "eval" / f"{split}_visitor.csv")
    gem = pd.read_csv(ROOT / "eval" / f"{split}_gem.csv").assign(photos="gem")
    return pd.concat([clean, visitor.assign(photos=visitor.distortion), gem], ignore_index=True)


def rank_of_right_object(queries, index, object_ids, right):
    """1 when the right object is the first answer. An object counts with its most similar photo."""
    order = np.argsort(object_ids, kind="stable")
    objects, starts = np.unique(object_ids[order], return_index=True)
    ranks = []
    for part in np.array_split(np.arange(len(queries)), 1 + len(queries) // 500):
        best = np.maximum.reduceat((queries[part] @ index.T)[:, order], starts, axis=1)
        own = best[np.arange(len(part)), np.searchsorted(objects, right[part])]
        ranks.append(1 + (best > own[:, None]).sum(axis=1))
    return np.concatenate(ranks)


def main(split):
    queries, photos = read_queries(split), index_photos()
    queries = queries[queries.in_catalog].copy()
    object_ids, right = photos.object_id.to_numpy(), queries.object_id.to_numpy()
    query_crops, photo_crops = crop_files(queries.query_path), crop_files(photos.path)
    rows = []
    for name in ENCODERS:
        def vectors(paths):
            return join([encode_files(part, paths) for part in name.split("+")])

        plain, cropped = vectors(queries.query_path), vectors(query_crops)
        index, cropped_index = vectors(photos.path), vectors(photo_crops)
        for way, x, y in (("no crop", plain, index), ("crop query", cropped, index),
                          ("crop both", cropped, cropped_index),
                          ("full + crop", join([plain, cropped]), join([index, cropped_index]))):
            ranks = rank_of_right_object(x, y, object_ids, right)
            queries[f"{name} | {way}"] = ranks
            for group in ("clean", "visitor", *DISTORTIONS, "gem"):
                own = ranks[queries.photos.isin(DISTORTIONS if group == "visitor" else [group])]
                rows.append([name, way, group, len(own), (own == 1).mean(), (own <= 5).mean()])
    table = pd.DataFrame(rows, columns=["encoder", "cropper", "photos", "count", "recall@1", "recall@5"]).round(3)
    table.to_csv(ROOT / "index" / f"cropper_{split}.csv", index=False)
    queries.to_parquet(ROOT / "checkpoints" / f"cropper_{split}_ranks.parquet", index=False)
    for score in ("recall@1", "recall@5"):
        print(f"\n{score}, {split}")
        print(table.pivot(index=["encoder", "cropper"], columns="photos", values=score).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
