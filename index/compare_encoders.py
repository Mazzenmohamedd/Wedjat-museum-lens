"""Which encoder finds the most objects? Only the val photos are used: test is for the final choice.

    python index/compare_encoders.py resnet50 clip siglip dinov2-small dinov2-base siglip+dinov2-base

Writes index/comparison.csv.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from build_index import ROOT, encode_files, index_photos
from search import join, load_encoder, nearest

sys.path.append(str(ROOT / "eval"))
from evaluate import best_threshold, report


def answer(queries, vectors, index):
    found = [nearest(vector, *index) for vector in vectors]
    return queries.assign(
        answers=[[f["object_id"] for f in five] for five in found],
        similarity=[five[0]["similarity"] for five in found],
        margin=[five[0]["similarity"] - five[1]["similarity"] for five in found])


def milliseconds(name, paths):
    """Median time to encode one photo."""
    times = []
    for path in paths:
        image = Image.open(ROOT / path).convert("RGB")
        start = time.perf_counter()
        for part in name.split("+"):
            load_encoder(part).encode_images([image])
        times.append(1000 * (time.perf_counter() - start))
    return np.median(times)


def main(names):
    clean = pd.read_csv(ROOT / "eval" / "val_multiview.csv")
    visitor = pd.read_csv(ROOT / "eval" / "val_visitor.csv")
    gem = pd.read_csv(ROOT / "eval" / "val_gem.csv")
    photos, rows = index_photos(), []
    for name in names:
        paths = [*clean.query_path, *visitor.query_path, *gem.query_path]
        vectors = join([encode_files(part, paths) for part in name.split("+")])
        index = join([encode_files(part, photos.path) for part in name.split("+")]), photos.object_id.to_numpy()
        results = {"clean": answer(clean, vectors[:len(clean)], index),
                   "visitor": answer(visitor, vectors[len(clean):-len(gem)], index)}
        gem_answers = answer(gem, vectors[-len(gem):], index).answers
        print(f"\n{name}")
        scores = report(results, best_threshold(results["clean"], by="margin"), by="margin")
        distorted = [score for group, score in scores.items() if group != "clean"]
        rows.append({
            "encoder": name,
            "recall@1 clean": scores["clean"]["recall@1"],
            "recall@5 clean": scores["clean"]["recall@5"],
            "recall@1 visitor": np.mean([s["recall@1"] for s in distorted]),
            "recall@1 background": scores["visitor: background"]["recall@1"],
            "recall@1 gem": (gem_answers.str[0] == gem.object_id).mean(),
            "auroc clean": scores["clean"]["auroc"],
            "ms": milliseconds(name, clean.query_path[:30]),
        })
    table = pd.DataFrame(rows).round(3)
    table.to_csv(ROOT / "index" / "comparison.csv", index=False)
    print("\n" + table.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
