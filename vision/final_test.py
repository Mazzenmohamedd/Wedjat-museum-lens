import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from . import ROOT
from .attributes import LABELS, answers, embed_files, load_models, visitor_photos

OUT = ROOT / "vision" / "final_test.csv"
GEM_LABELS = {"period": "period_label", "type": "type_label"}


def measure(photos, column, predicted, confidence, threshold):
    known = photos[column].notna() & (photos[column] != "Other")
    sure = confidence >= threshold
    right = predicted == photos[column]
    return {
        "photos": int(known.sum()),
        "balanced_accuracy": balanced_accuracy_score(photos[column][known], predicted[known]),
        "right": right[known].mean(),
        "sure": sure.mean(),
        "right_when_sure": right[known & sure].mean(),
        "right_when_sure_other_is_wrong": right[sure].mean(),
    }


def main():
    bundle = load_models()
    visitor = visitor_photos("test")
    gem = pd.read_csv(ROOT / "gem_test" / "labels.csv")
    vectors = embed_files([*visitor.query_path, *("gem_test/images/" + gem.image)])
    rows = []
    for name, column in LABELS.items():
        model, threshold = bundle["models"][name], bundle["thresholds"][name]
        predicted, confidence = answers(model, vectors)
        groups = {"visitor": visitor.index == visitor.index, "not in catalog": ~visitor.in_catalog}
        groups |= {kind: visitor.distortion == kind for kind in visitor.distortion.unique()}
        for group, chosen in groups.items():
            part = visitor[chosen].reset_index(drop=True)
            scores = measure(part, column, predicted[:len(visitor)][chosen], confidence[:len(visitor)][chosen], threshold)
            rows.append({"label": name, "group": group, **scores})
        if name in GEM_LABELS:
            scores = measure(gem, GEM_LABELS[name], predicted[len(visitor):], confidence[len(visitor):], threshold)
            rows.append({"label": name, "group": "real photos", **scores})
    results = pd.DataFrame(rows).round(3)
    results.to_csv(OUT, index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
