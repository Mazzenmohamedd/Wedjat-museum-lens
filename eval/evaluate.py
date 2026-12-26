import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]


def run(search, queries_file):
    queries = pd.read_csv(queries_file)
    answers, similarity, margin, ms = [], [], [], []
    for path in queries.query_path:
        image = Image.open(ROOT / path).convert("RGB")
        start = time.perf_counter()
        found = search(image, k=5)
        ms.append(1000 * (time.perf_counter() - start))
        answers.append([f["object_id"] for f in found])
        similarity.append(found[0]["similarity"])
        margin.append(found[0]["similarity"] - found[1]["similarity"])
    return queries.assign(answers=answers, similarity=similarity, margin=margin, ms=ms)


def best_threshold(results, by="similarity"):
    wrong, right, thresholds = roc_curve(results.in_catalog, results[by])
    return float(thresholds[np.argmax(right - wrong)])


def descriptions():
    df = pd.read_parquet(ROOT / "data" / "catalog.parquet").set_index("object_id")
    return (df.title + " | " + df.period + " | " + df.medium).to_dict()


def measure(results, threshold, described, by="similarity"):
    known, unknown = results[results.in_catalog], results[~results.in_catalog]
    first = known.answers.str[0]
    same_label = [described.get(a) == described[b] for a, b in zip(first, known.object_id)]
    numbers = {
        "photos": len(results),
        "recall@1": (first == known.object_id).mean(),
        "recall@5": np.mean([b in a for a, b in zip(known.answers, known.object_id)]),
        "same_label@1": np.mean(same_label),
        "auroc": roc_auc_score(results.in_catalog, results[by]),
        "found": (known[by] >= threshold).mean(),
        "rejected": (unknown[by] < threshold).mean(),
    }
    if "ms" in results:
        numbers["ms"] = results.ms.mean()
    return numbers


def report(results, threshold, by="similarity"):
    described = descriptions()
    rows = {}
    for name, table in results.items():
        if "distortion" in table:
            for distortion, part in table.groupby("distortion", sort=False):
                rows[f"{name}: {distortion}"] = measure(part, threshold, described, by)
        else:
            rows[name] = measure(table, threshold, described, by)
    print(pd.DataFrame(rows).T.round(3).to_string())
    return rows
