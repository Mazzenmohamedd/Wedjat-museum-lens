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

from . import CHECKPOINTS, ROOT, check_embedding, embed_image, load_index, project_module, require

MODEL_FILE = CHECKPOINTS / "attributes.joblib"
LABELS = {"period": "period_label", "material": "material_detailed", "type": "type_detailed"}
ALPHAS = (100, 1000)
MIN_RIGHT = 0.8
MIN_ANSWERS = 100


def load_data():
    vectors, object_ids = load_index()
    path = require(ROOT / "data" / "catalog.parquet", "See data/README.md")
    catalog = pd.read_parquet(path, columns=["object_id", "split", *LABELS.values()])
    rows = pd.DataFrame({"object_id": object_ids})
    rows["is_main"] = ~rows.object_id.duplicated()
    rows = rows.merge(catalog, on="object_id", how="left", validate="many_to_one")
    return vectors, rows


def train_one(vectors, rows, column):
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


def visitor_photos(split):
    photos = pd.read_csv(ROOT / "eval" / f"{split}_visitor.csv")
    catalog = pd.read_parquet(ROOT / "data" / "catalog.parquet", columns=["object_id", *LABELS.values()])
    return photos.merge(catalog, on="object_id", validate="many_to_one")


def embed_files(paths):
    build_index, search = project_module("build_index"), project_module("search")
    crops = build_index.crop_files(paths)
    return search.join([search.join([build_index.encode_files(name, paths), build_index.encode_files(name, crops)])
                        for name in search.ENCODER.split("+")])


def answers(model, vectors):
    probabilities = model.predict_proba(vectors)
    return model.classes_[probabilities.argmax(axis=1)], probabilities.max(axis=1)


def choose_threshold(right, confidence):
    order = np.argsort(-confidence)
    share_right = np.cumsum(right[order]) / np.arange(1, len(order) + 1)
    enough = np.flatnonzero(share_right[MIN_ANSWERS - 1:] >= MIN_RIGHT)
    return float(confidence[order][enough[-1] + MIN_ANSWERS - 1]) if len(enough) else 1.0


def choose_thresholds(models):
    photos = visitor_photos("val")
    vectors = embed_files(photos.query_path)
    thresholds = {}
    for name, column in LABELS.items():
        predicted, confidence = answers(models[name], vectors)
        thresholds[name] = choose_threshold(predicted == photos[column].to_numpy(), confidence)
    return thresholds


def train_attributes():
    vectors, rows = load_data()
    size = vectors.shape[1]
    models, metrics = {}, {}
    for name, column in LABELS.items():
        models[name], metrics[name] = train_one(vectors, rows, column)
    del vectors, rows
    thresholds = choose_thresholds(models)
    for name in LABELS:
        metrics[name]["threshold"] = thresholds[name]
    partial = MODEL_FILE.with_suffix(".tmp")
    joblib.dump({"models": models, "metrics": metrics, "thresholds": thresholds, "size": size}, partial)
    partial.replace(MODEL_FILE)
    load_models.cache_clear()
    return metrics


@lru_cache(maxsize=1)
def load_models():
    return joblib.load(require(MODEL_FILE, "Run: python -m vision.attributes train"))


def predict_attributes(embedding):
    bundle = load_models()
    vector = check_embedding(embedding, bundle["size"])
    result = {}
    for name, model in bundle["models"].items():
        probabilities = model.predict_proba(vector)[0]
        best = int(np.argmax(probabilities))
        result[name] = {
            "label": str(model.classes_[best]),
            "confidence": float(probabilities[best]),
            "sure": bool(probabilities[best] >= bundle["thresholds"][name]),
            "probabilities": {str(c): float(p) for c, p in zip(model.classes_, probabilities)},
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train")
    commands.add_parser("predict").add_argument("image")
    args = parser.parse_args()
    if args.command == "train":
        print(json.dumps(train_attributes(), indent=2))
    else:
        result = predict_attributes(embed_image(args.image))
        for name, answer in result.items():
            print(f"{name}: {answer['label']} ({answer['confidence']:.1%}, {'sure' if answer['sure'] else 'not sure'})")


if __name__ == "__main__":
    main()
