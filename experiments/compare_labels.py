"""Are the detailed classes better than the 8 classes? Same photos, same test objects.

    python experiments/compare_labels.py features.npz                  # made by embed.py
    python experiments/compare_labels.py features.npz --color-photos   # score only color photos

Trains one simple classifier per label column on the DINOv2 features, then prints:
  F1          macro F1 on the original classes, over all test objects
  useful      share of test objects that get a correct answer other than "Other"
  precision   how often the model is right when it names a class
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parents[1] / "data"
OTHER = "Other"


def train(x, y, split):
    """Try three regularization strengths and keep the best one on the validation set."""
    best_model, best_loss = None, np.inf
    for alpha in (1000, 100, 10):
        model = LogisticRegression(alpha=alpha, max_iter=300).fit(x[split == "train"], y[split == "train"])
        loss = log_loss(y[split == "val"], model.predict_proba(x[split == "val"]), labels=model.classes_)
        if loss < best_loss:
            best_model, best_loss = model, loss
    return best_model


def class_f1(truth, predicted, classes, average=None):
    return f1_score(truth, predicted, labels=classes, average=average, zero_division=0)


def main(features_file, color_only):
    df = pd.read_parquet(DATA / "catalog.parquet")
    features = np.load(features_file)
    x = pd.DataFrame(features["x"], index=features["object_id"]).loc[df.object_id].to_numpy()
    x = StandardScaler().fit(x[df.split == "train"]).transform(x)

    test = df.split == "test"
    if color_only:
        test &= ~df.is_bw
    print(f"{test.sum()} test objects\n")

    for label in ("type", "material"):
        original = df[f"{label}_label"]
        original_classes = sorted(set(original) - {OTHER})
        for column in (f"{label}_label", f"{label}_detailed"):
            truth = df[column][test]
            predicted = train(x, df[column], df.split).predict(x[test])
            named = predicted != OTHER
            correct = named & (predicted == truth)
            f1 = class_f1(original[test], predicted, original_classes, average="macro")
            print(f"{column:<18} F1 {f1:.3f}   useful {correct.mean():.1%}   "
                  f"precision {correct.sum() / named.sum():.1%}")
        new_classes = sorted(set(df[column]) - set(original))
        scores = class_f1(truth, predicted, new_classes)
        print("  F1 of the new classes:", ", ".join(f"{c} {s:.2f}" for c, s in zip(new_classes, scores)), "\n")


if __name__ == "__main__":
    main(sys.argv[1], "--color-photos" in sys.argv)
