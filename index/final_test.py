"""The final numbers of search.py, on photos that were never used to choose anything.

    python index/final_test.py

Run it once, when the encoder and MIN_MARGIN are decided on val. Writes index/final_test.csv for the test set,
and prints the real museum photos (gem_test).
"""
import sys

import pandas as pd

from build_index import ROOT
from choose_threshold import measure, search_all
from compare_cropper import DISTORTIONS, read_queries
from search import MIN_MARGIN, load_types

sys.path.insert(0, str(ROOT / "experiments"))
from gem_test import GEM_MATCH


def read_museum_photos():
    """Real visitor photos. right_ids: the objects of our catalog in the photo, mostly none."""
    labels = pd.read_csv(ROOT / "gem_test" / "labels.csv")
    pages = labels.image.str.extract(r"_(\d+)\.jpg$")[0]
    return pd.DataFrame({"query_path": "gem_test/images/" + labels.image, "object_id": 0, "photos": "museum",
                         "in_catalog": pages.isin(list(GEM_MATCH)), "right_ids": pages.map(GEM_MATCH)})


def main():
    test, museum = read_queries("test"), read_museum_photos()
    found = search_all(pd.concat([test, museum], ignore_index=True))
    found.to_parquet(ROOT / "checkpoints" / "final_test.parquet", index=False)
    test, museum = found[found.photos != "museum"], found[found.photos == "museum"]

    known = test[test.in_catalog]
    known = known.assign(**{"recall@1": known.right, "recall@5": known.place > 0,
                            "same object@1": known.answers.str[0] == known.object_id,
                            "type@1": known.answers.str[0].map(load_types()) == known.object_id.map(load_types())})
    scores = ["recall@1", "recall@5", "same object@1", "type@1"]
    recall = known.groupby("photos")[scores].mean()
    recall.loc["visitor"] = known[known.photos.isin(DISTORTIONS)][scores].mean()
    table = recall.join(measure(test)).round(3)
    table.to_csv(ROOT / "index" / "final_test.csv")
    print(table.to_string())

    sure = museum.margin >= MIN_MARGIN
    here = museum[museum.in_catalog]
    first = [five[0] in right for five, right in zip(here.answers, here.right_ids)]
    print(f"real museum photos of our objects: {sum(first)} of {len(here)} found, {sure[here.index].sum()} sure")
    print(f"real museum photos of other objects: {(~sure & ~museum.in_catalog).sum()} of "
          f"{(~museum.in_catalog).sum()} are 'not sure'")


if __name__ == "__main__":
    main()
