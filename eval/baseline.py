"""First numbers of the project: plain DINOv2-small, no cropper and no training of the encoder.

    python eval/baseline.py list                                             # which photos it needs
    python experiments/embed.py features.npz --photos eval/baseline/photos.csv
    python eval/baseline.py features.npz

Writes eval/baseline/: metrics.json, results_*.parquet, and the predictions for the test objects
(score them with evaluate_attributes.py) and for the GEM photos (gem_test.py score --gem).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate import best_threshold, report
from evaluate_attributes import LABELS

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "eval"
OUT = EVAL / "baseline"
QUERIES = ("val_multiview", "val_visitor", "test_multiview", "test_visitor")


class Features:
    def __init__(self, file):
        data = np.load(file)
        self.x = data["x"] / np.linalg.norm(data["x"], axis=1, keepdims=True)
        self.row = {path: i for i, path in enumerate(data["path"])}

    def __getitem__(self, paths):
        return self.x[[self.row[path] for path in paths]]


def search(queries, index, ids):
    """Five best objects for each query. An object with several photos counts with its best one."""
    answers, similarity, margin = [], [], []
    for row in queries @ index.T:
        order = np.argsort(-row)[:40]  # at most 5 photos per object, so these are at least 8 objects
        second = order[ids[order] != ids[order[0]]][0]
        answers.append(list(dict.fromkeys(ids[order]))[:5])
        similarity.append(row[order[0]])
        margin.append(row[order[0]] - row[second])
    return answers, similarity, margin


def gem_catalog():
    """The photos of the 19 objects of catalog_gem.parquet: columns path and object_id."""
    gem = pd.read_parquet(ROOT / "data" / "catalog_gem.parquet")
    gem["path"] = [[image, *extras] for image, extras in zip(gem.image, gem.extra_images)]
    gem = gem.explode("path")
    return pd.DataFrame({"path": "data/images_gem/" + gem.path, "object_id": gem.object_id})


def list_photos():
    catalog = pd.read_parquet(ROOT / "data" / "catalog.parquet")
    paths = [pd.read_csv(EVAL / "index_photos.csv").path, "data/images/" + catalog.image,
             *(pd.read_csv(EVAL / f"{name}.csv").query_path for name in QUERIES),
             "gem_test/images/" + pd.read_csv(ROOT / "gem_test" / "labels.csv").image,
             gem_catalog().path]
    pd.concat(paths).drop_duplicates().to_frame("path").to_csv(OUT / "photos.csv", index=False)


def main(features_file):
    features = Features(features_file)
    photos = pd.read_csv(EVAL / "index_photos.csv")
    index, ids = features[photos.path], photos.object_id.to_numpy()

    results = {}
    for name in QUERIES:
        table = pd.read_csv(EVAL / f"{name}.csv")
        table["answers"], table["similarity"], table["margin"] = search(features[table.query_path], index, ids)
        table.to_parquet(OUT / f"results_{name}.parquet", index=False)
        results[name] = table
    threshold = best_threshold(results["val_multiview"], by="margin")
    print(f"margin threshold {threshold:.3f}, chosen on val_multiview")
    metrics = report(results, threshold, by="margin")

    # Real photos from the Grand Egyptian Museum: none of these objects is in the Met catalog
    gem = pd.read_csv(ROOT / "gem_test" / "labels.csv")
    gem_x = features["gem_test/images/" + gem.image]
    _, _, gem_margin = search(gem_x, index, ids)
    known = results["test_multiview"].query("in_catalog").margin
    metrics["gem photos"] = {
        "photos": len(gem),
        "auroc": roc_auc_score([1] * len(known) + [0] * len(gem), [*known, *gem_margin]),
        "rejected": float(np.mean(np.array(gem_margin) < threshold)),
    }
    print("gem photos:", metrics["gem photos"])
    (OUT / "metrics.json").write_text(json.dumps({"margin_threshold": threshold, **metrics}, indent=2))

    # Period, material and type: one linear classifier each, on the main photo
    df = pd.read_parquet(ROOT / "data" / "catalog.parquet")
    x = features["data/images/" + df.image]
    test = df[df.split == "test"][["object_id"]].copy()
    # The app would search both catalogs, and say "not in the catalog" below the threshold
    extra = gem_catalog()
    answers, _, margin = search(gem_x, np.vstack([index, features[extra.path]]), np.append(ids, extra.object_id))
    gem_predictions = gem[["image"]].copy()
    gem_predictions["match"] = [a[0] if m >= threshold else "" for a, m in zip(answers, margin)]
    for name, column in LABELS.items():
        train = (df.split == "train") & (df[column] != "Other")
        model = make_pipeline(StandardScaler(), LogisticRegression(alpha=100, class_weight="balanced", max_iter=500))
        model.fit(x[train], df[column][train])
        test[name] = model.predict(x[df.split == "test"])
        gem_predictions[name] = model.predict(gem_x)
    test.to_csv(OUT / "predictions.csv", index=False)
    gem_predictions.to_csv(OUT / "gem_predictions.csv", index=False)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    list_photos() if sys.argv[1] == "list" else main(sys.argv[1])
