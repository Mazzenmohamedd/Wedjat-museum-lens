"""Classifiers for period, material and type on the existing index embeddings."""
import argparse
import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import CHECKPOINTS, ROOT, check_embedding, embed_image, load_index, require

MODEL_FILE = CHECKPOINTS / "attributes.joblib"
# The detailed labels are the ones data/README.md recommends. Period has no detailed version.
LABELS = {"period": "period_label", "material": "material_detailed", "type": "type_detailed"}
ALPHAS = (1, 10, 100, 1000, 10000)   # regularization strength, larger = stronger


def load_data():
    """(vectors, rows): rows has the labels, the split and is_main for every vector."""
    vectors, object_ids = load_index()
    path = require(ROOT / "data" / "catalog.parquet", "See data/README.md")
    catalog = pd.read_parquet(path, columns=["object_id", "split", *LABELS.values()])
    rows = pd.DataFrame({"object_id": object_ids})
    # build_index.py writes the main photos first, so the first row of an object is its main photo
    rows["is_main"] = ~rows.object_id.duplicated()
    rows = rows.merge(catalog, on="object_id", how="left", validate="many_to_one")
    return vectors, rows   # GEM objects have no split here, so they are never used


def train_one(vectors, rows, column):
    """Train on all photos of train objects, choose and test on main photos."""
    known = rows[column].notna() & (rows[column] != "Other")
    parts = {
        "train": (known & (rows.split == "train")).to_numpy(),
        "val": (known & (rows.split == "val") & rows.is_main).to_numpy(),
        "test": (known & (rows.split == "test") & rows.is_main).to_numpy(),
    }
    empty = [name for name, mask in parts.items() if not mask.any()]
    if empty:
        raise ValueError(f"No {column} data for: {', '.join(empty)}. Is the index complete?")
    y = rows[column].to_numpy()

    best = None
    for alpha in ALPHAS:
        model = make_pipeline(StandardScaler(), LogisticRegression(
            alpha=alpha, class_weight="balanced", max_iter=1000))
        model.fit(vectors[parts["train"]], y[parts["train"]])
        score = balanced_accuracy_score(y[parts["val"]], model.predict(vectors[parts["val"]]))
        print(f"  {column} alpha={alpha}: val {score:.3f}", flush=True)
        if best is None or score > best[0]:
            best = score, alpha, model

    val, alpha, model = best
    test = balanced_accuracy_score(y[parts["test"]], model.predict(vectors[parts["test"]]))
    return model, {"alpha": alpha, "val_balanced_accuracy": float(val), "test_balanced_accuracy": float(test)}


def train_attributes():
    vectors, rows = load_data()
    models, metrics = {}, {}
    for name, column in LABELS.items():
        models[name], metrics[name] = train_one(vectors, rows, column)
    MODEL_FILE.parent.mkdir(exist_ok=True)
    partial = MODEL_FILE.with_suffix(".tmp")
    joblib.dump({"models": models, "metrics": metrics, "size": vectors.shape[1]}, partial)
    partial.replace(MODEL_FILE)
    load_models.cache_clear()
    return metrics


@lru_cache(maxsize=1)
def load_models():
    # joblib files can run code: load only files that your team trained
    return joblib.load(require(MODEL_FILE, "Run: python -m vision.attributes train"))


def predict_attributes(embedding):
    """embedding: the vector from vision.embed_image (not from a single encoder).

    "Other" is not a class, so a named answer always comes back: check the confidence.
    """
    bundle = load_models()
    vector = check_embedding(embedding, bundle["size"])
    result = {}
    for name, model in bundle["models"].items():
        probabilities = model.predict_proba(vector)[0]
        best = int(np.argmax(probabilities))
        result[name] = {
            "label": str(model.classes_[best]),
            "confidence": float(probabilities[best]),
            "probabilities": {str(c): float(p) for c, p in zip(model.classes_, probabilities)},
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train")
    commands.add_parser("predict").add_argument("image")
    args = parser.parse_args()
    if args.command == "train":
        print(json.dumps(train_attributes(), indent=2))
    else:
        result = predict_attributes(embed_image(args.image))
        for name, answer in result.items():
            print(f"{name}: {answer['label']} ({answer['confidence']:.1%})")


if __name__ == "__main__":
    main()