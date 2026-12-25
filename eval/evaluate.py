"""Score a search: does it find the right object, and does it know when the object is not there?

    from evaluate import run, report
    results = run(search, "eval/test_multiview.csv")     # search(image, k) -> [{object_id, similarity}, ...]
    report({"multiview": results}, threshold)            # prints the numbers and returns them

"Not in catalog" is decided by one number per photo, the column `by`:
  similarity           of the first answer
  margin               similarity of the first answer minus that of the second object

The numbers:
  recall@1, recall@5   the right object is the first answer, or one of the first five
  same_label@1         the first answer has the same title, period and medium as the right object.
                       Half of the objects have such a twin (hundreds of scarabs are just "Scarab")
  auroc                how well that number separates objects of the catalog from the others:
                       1 = perfectly, 0.5 = not at all
  found, rejected      with the threshold: share of catalog objects that are accepted, and
                       share of the others that get "Not in catalog"
  ms                   time per photo
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]


def run(search, queries_file):
    """Search every photo of the file. Adds the columns answers (5 ids), similarity, margin and ms."""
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
    """The value that separates the two groups best. Use it on val, never on test."""
    wrong, right, thresholds = roc_curve(results.in_catalog, results[by])
    return float(thresholds[np.argmax(right - wrong)])


def descriptions():
    """object_id -> title, period and medium in one text."""
    df = pd.read_parquet(ROOT / "data" / "catalog.parquet").set_index("object_id")
    return (df.title + " | " + df.period + " | " + df.medium).to_dict()


def measure(results, threshold, described, by="similarity"):
    """The numbers of one group of photos. Recall only counts objects that are in the catalog."""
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
    """results: {name: output of run()}. A file with a distortion column gets one row for each."""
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
