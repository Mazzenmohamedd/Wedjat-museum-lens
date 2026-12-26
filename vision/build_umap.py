import argparse
from functools import lru_cache

import joblib
import pandas as pd
import umap
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline

from . import CHECKPOINTS, check_embedding, embed_image, load_catalog, load_index, require

MODEL_FILE = CHECKPOINTS / "catalog_umap.joblib"
MAP_FILE = CHECKPOINTS / "catalog_umap.parquet"
LABELS = ["period_label", "material_detailed", "type_detailed"]
DIMENSIONS = 50


def build_map():
    vectors, object_ids = load_index()
    is_main = ~pd.Series(object_ids).duplicated().to_numpy()
    reducer = make_pipeline(PCA(DIMENSIONS, random_state=42), umap.UMAP(metric="cosine", random_state=42))
    points = reducer.fit_transform(vectors[is_main])

    result = pd.DataFrame({"object_id": object_ids[is_main], "x": points[:, 0], "y": points[:, 1]})
    result = result.merge(load_catalog(["object_id", *LABELS]), on="object_id", how="left", validate="one_to_one")
    joblib.dump(reducer, MODEL_FILE)
    result.to_parquet(MAP_FILE, index=False)
    return result


@lru_cache(maxsize=1)
def load_reducer():
    return joblib.load(require(MODEL_FILE, "Run: python -m vision.build_umap train"))


def project_embedding(embedding):
    reducer = load_reducer()
    x, y = reducer.transform(check_embedding(embedding, reducer.n_features_in_))[0]
    return {"x": float(x), "y": float(y)}


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train")
    commands.add_parser("predict").add_argument("image")
    args = parser.parse_args()
    if args.command == "train":
        print(f"{len(build_map())} objects, saved {MAP_FILE}")
    else:
        print(project_embedding(embed_image(args.image)))


if __name__ == "__main__":
    main()
