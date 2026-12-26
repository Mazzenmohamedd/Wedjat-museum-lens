from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

from vision import load_catalog, require
from vision.build_umap import MAP_FILE

FOLDER = Path(__file__).parent
LABELS = yaml.safe_load((FOLDER / "labels.yaml").read_text(encoding="utf-8"))
PERIODS = yaml.safe_load((FOLDER / "timeline.yaml").read_text(encoding="utf-8"))
COLUMNS = {"object_id": "object_id", "title": "title", "period_label": "period", "material_detailed": "material",
           "type_detailed": "type", "period": "period_details", "dynasty": "dynasty", "medium": "medium",
           "objectDate": "date", "objectURL": "source_url"}


@lru_cache
def catalog():
    table = load_catalog(list(COLUMNS)).rename(columns=COLUMNS)
    return table.set_index("object_id", drop=False)


def translate(kind, label):
    return {"en": label, "ar": LABELS[kind][label]}


def to_object(row):
    return {
        **row,
        **{kind: translate(kind, row[kind]) for kind in LABELS},
        "museum": "The Met" if "metmuseum.org" in row["source_url"] else "Grand Egyptian Museum",
        "image_url": f"/objects/{row['object_id']}/image",
    }


def get_object(object_id):
    return to_object(catalog().loc[object_id].to_dict())


def filter_objects(filters, words, limit, offset):
    table = catalog()
    for column, value in filters.items():
        if value:
            table = table[table[column] == value]
    if words:
        table = table[table.title.str.contains(words, case=False, regex=False)]
    page = table.iloc[offset:offset + limit]
    return {"total": len(table), "objects": [to_object(row) for row in page.to_dict("records")]}


@lru_cache
def collection_map():
    file = require(MAP_FILE, "Run: python -m vision.build_umap train")
    points = pd.read_parquet(file, columns=["object_id", "x", "y"])
    table = points.merge(catalog().reset_index(drop=True), on="object_id")
    return table[["object_id", "x", "y", "title", *LABELS]].to_dict("list")


def timeline():
    counts = catalog().period.value_counts()
    periods = [{"name": translate("period", item["period"]), "start": item["start"], "end": item["end"],
                "about": item["about"], "objects": int(counts[item["period"]])} for item in PERIODS]
    return {"periods": periods, "without_period": int(counts["Other"])}
