"""When is the first answer sure enough to be shown alone? Chooses MIN_MARGIN of search.py on val.

    python index/choose_threshold.py

The margin is the similarity of the first answer minus that of the second object. The threshold is the
smallest margin with which 80% of the sure answers are right, on the visitor photos. Photos of objects
that are not in the catalog count as wrong answers.

Writes index/threshold_val.csv: how the choice works on each kind of photo.
"""
import pandas as pd

from build_index import ROOT, encode_files
from compare_cropper import DISTORTIONS, read_queries
from cropper import crop_files
from search import (ENCODER, MIN_MARGIN, join, load_groups, load_index, load_types, margin, nearest,
                    shared_type)

GOAL = 0.80


def search_all(queries):
    """Search every photo. Adds the first five answers, the margin, and whether the first answer is right:
    the object of the photo, or one with the same title, period and medium."""
    crops = crop_files(queries.query_path)
    vectors = join([join([encode_files(name, queries.query_path), encode_files(name, crops)])
                    for name in ENCODER.split("+")])
    groups = load_groups()
    found = [nearest(vector, *load_index(ENCODER), groups=groups) for vector in vectors]
    answers = [[answer["object_id"] for answer in five] for five in found]
    queries = queries.assign(answers=answers, margin=[margin(five) for five in found])
    queries["place"] = [place(own, five, groups) for own, five in zip(queries.object_id, answers)]
    queries["right"] = queries.in_catalog & (queries.place == 1)
    queries["shared_type"] = [shared_type(five) for five in found]
    queries["type_right"] = queries.shared_type == queries.object_id.map(load_types())
    return queries


def place(own, five, groups):
    """1 when the first answer is the object or a copy of it, 0 when none of the five is."""
    own, five = groups.get(own, own), [groups.get(answer, answer) for answer in five]
    return five.index(own) + 1 if own in five else 0


def measure(queries):
    """How well MIN_MARGIN works on each kind of photo."""
    rows = {}
    for name in ("clean", "visitor", *DISTORTIONS, "gem"):
        part = queries[queries.photos.isin(DISTORTIONS if name == "visitor" else [name])]
        sure, known = part.margin >= MIN_MARGIN, part.in_catalog
        only_type = ~sure & part.shared_type.notna()
        rows[name] = {"sure": sure[known].mean(), "right when sure": part.right[sure].mean(),
                      "right when not sure": part.right[~sure & known].mean(),
                      "not in catalog, sure": sure[~known].mean(),
                      "only type": only_type[known].mean(), "type right": part.type_right[only_type].mean(),
                      "not in catalog, only type": only_type[~known].mean()}
    return pd.DataFrame(rows).T.rename_axis("photos")


def main():
    queries = search_all(read_queries("val"))
    visitor = queries[queries.photos.isin(DISTORTIONS)].sort_values("margin", ascending=False)
    share_right = visitor.right.expanding().mean()
    print(f"chosen {visitor.margin[share_right >= GOAL].min():.4f}, search.py has {MIN_MARGIN}")
    table = measure(queries).round(3)
    table.to_csv(ROOT / "index" / "threshold_val.csv")
    print(table.to_string())


if __name__ == "__main__":
    main()
