"""Draw 20 confident mistakes: the photo, the wrong answer, and the right object.

    python eval/hard_cases.py eval/baseline

Reads the results_test_*.parquet of that folder and writes hard_cases.jpg and hard_cases.csv there.
The reason column is written by hand after looking at the pictures. A new run keeps the reasons
of the cases that are still there.
"""
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from evaluate import descriptions

ROOT = Path(__file__).resolve().parents[1]
SIZE = 200


def choose(folder):
    """The mistakes with the highest similarity: 10 on clean photos, 5 on a hall background, 5 not in the catalog."""
    described = descriptions()
    clean = pd.read_parquet(folder / "results_test_multiview.parquet")
    visitor = pd.read_parquet(folder / "results_test_visitor.parquet")
    parts = []
    for table, case, count in ((clean[clean.in_catalog], "wrong object", 10),
                               (visitor[visitor.in_catalog & (visitor.distortion == "background")], "background", 5),
                               (clean[~clean.in_catalog], "not in the catalog", 5)):
        table = table.assign(case=case, answer=table.answers.str[0])
        # An answer with the same title, period and medium is not interesting
        mistake = table.object_id.map(described) != table.answer.map(described)
        parts.append(table[mistake].nlargest(count, "similarity"))
    return pd.concat(parts)[["case", "query_path", "object_id", "answer", "similarity"]]


def draw(cases, catalog):
    sheet = Image.new("RGB", (2 * (3 * SIZE + 20), 10 * (SIZE + 20)), "white")
    pen = ImageDraw.Draw(sheet)
    for i, case in enumerate(cases.itertuples()):
        x, y = i // 10 * (3 * SIZE + 20), i % 10 * (SIZE + 20)
        pen.text((x, y + 4), f"{i + 1}. {case.case}, similarity {case.similarity:.2f}: photo | answer | right object", "black")
        paths = [case.query_path] + ["data/images/" + catalog.image[id] for id in (case.answer, case.object_id)]
        for j, path in enumerate(paths):
            photo = Image.open(ROOT / path).convert("RGB")
            photo.thumbnail((SIZE - 4, SIZE - 4))
            sheet.paste(photo, (x + j * SIZE, y + 18))
    return sheet


def main(folder):
    cases = choose(folder)
    catalog = pd.read_parquet(ROOT / "data" / "catalog.parquet").set_index("object_id")
    cases.insert(3, "title", cases.object_id.map(catalog.title))
    cases.insert(5, "answer_title", cases.answer.map(catalog.title))
    file = folder / "hard_cases.csv"
    reasons = pd.read_csv(file).set_index("query_path").reason if file.exists() else {}
    cases["reason"] = cases.query_path.map(reasons)
    cases.round(3).to_csv(file, index=False)
    draw(cases, catalog).save(folder / "hard_cases.jpg", quality=90)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
