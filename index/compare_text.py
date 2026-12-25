"""Which encoder understands a sentence best? 20 sentences, in English and in Arabic.

    python index/compare_text.py siglip clip siglip2

An answer is right when the name and the medium of the object match the patterns in text_queries.csv.
The score is the share of right answers among the first ten. Writes index/text_scores.csv.
"""
import sys

import pandas as pd

from build_index import ROOT, encode_files, index_photos
from cropper import crop_files
from encoders import Encoder
from search import join, nearest


def right_objects(queries, object_ids):
    """For each sentence: the objects of the index that match it."""
    catalog = pd.concat([pd.read_parquet(file) for file in ROOT.glob("data/catalog*.parquet")
                         if file.stem != "catalog_raw"])
    catalog = catalog[catalog.object_id.isin(object_ids)].fillna("")
    names, medium = (catalog.title + " " + catalog.objectName).str.lower(), catalog.medium.str.lower()
    return [set(catalog.object_id[names.str.contains(name) & medium.str.contains(material)])
            for name, material in zip(queries.title, queries.medium)]


def main(encoders):
    queries, photos = pd.read_csv(ROOT / "index" / "text_queries.csv").fillna(""), index_photos()
    right, crops = right_objects(queries, photos.object_id), crop_files(photos.path)
    scores = queries[["query"]].copy()
    for name in encoders:
        encoder = Encoder(name)
        index = join([encode_files(name, photos.path), encode_files(name, crops)])
        for language, sentences in (("english", queries["query"]), ("arabic", queries.arabic)):
            vectors = encoder.encode_text(list(sentences))
            answers = [nearest(vector, index, photos.object_id.to_numpy(), k=10) for vector in join([vectors, vectors])]
            scores[f"{name} {language}"] = [sum(a["object_id"] in objects for a in ten) / 10
                                            for ten, objects in zip(answers, right)]
    scores.to_csv(ROOT / "index" / "text_scores.csv", index=False)
    print(scores.to_string())
    print(scores.drop(columns="query").mean().round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
