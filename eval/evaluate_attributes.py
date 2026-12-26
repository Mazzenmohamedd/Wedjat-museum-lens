import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"period": "period_label", "material": "material_detailed", "type": "type_detailed"}


def score(predictions):
    df = pd.read_parquet(ROOT / "data" / "catalog.parquet", columns=["object_id", "split", *LABELS.values()])
    test = df[df.split == "test"].merge(predictions, on="object_id", validate="one_to_one")
    if len(test) != (df.split == "test").sum():
        raise SystemExit("predictions.csv must have every test object exactly once")
    scores = {}
    for name, column in LABELS.items():
        known = test[test[column] != "Other"]
        recall = (known[name] == known[column]).groupby(known[column]).mean()
        confusion = pd.crosstab(known[column], known[name])
        scores[name] = recall.mean(), recall, confusion
    return scores


def main(file):
    for name, (accuracy, recall, confusion) in score(pd.read_csv(file)).items():
        print(f"\n{name}: balanced accuracy {accuracy:.3f}")
        print(recall.sort_values().round(2).to_string(header=False))
        confusion.to_csv(Path(file).with_name(f"confusion_{name}.csv"))


if __name__ == "__main__":
    main(sys.argv[1])
