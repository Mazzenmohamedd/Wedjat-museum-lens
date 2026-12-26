
"""Build and use a 2D UMAP map of the museum catalog embeddings."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import umap

from . import CHECKPOINTS, ROOT, load_catalog, load_index, check_embedding


MODEL_FILE = CHECKPOINTS / "catalog_umap.joblib"
MAP_FILE = ROOT / "data" / "catalog_umap.parquet"


def build_map():
    """Fit UMAP on the existing catalog embeddings and save the 2D map."""

    vectors, object_ids = load_index()

    catalog = load_catalog(["object_id", "period", "medium"])
    catalog = catalog.drop_duplicates("object_id").set_index("object_id")

    metadata = pd.DataFrame({"object_id": object_ids})
    metadata = metadata.join(catalog, on="object_id")

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=15,
        min_dist=0.1,
        metric="cosine",
        random_state=42,
    )

    coordinates = reducer.fit_transform(vectors)

    result = pd.DataFrame({
        "object_id": object_ids,
        "x": coordinates[:, 0],
        "y": coordinates[:, 1],
    })

    result = result.join(
        catalog,
        on="object_id",
    )

    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(reducer, MODEL_FILE)
    result.to_parquet(MAP_FILE, index=False)

    print(f"Map saved: {MAP_FILE}")
    print(f"Objects mapped: {len(result)}")


def project_embedding(embedding):
    """Project one visitor embedding using the already fitted UMAP model."""

    if not MODEL_FILE.is_file():
        raise FileNotFoundError(
            "UMAP model not found. Run: python -m vision.build_umap train"
        )

    reducer = joblib.load(MODEL_FILE)
    vector = check_embedding(embedding, reducer.n_features_in_)
    coordinates = reducer.transform(vector)[0]

    return {
        "x": float(coordinates[0]),
        "y": float(coordinates[1]),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Build and query the museum UMAP map."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("train", help="Build the catalog UMAP map.")

    predict_parser = subparsers.add_parser(
        "predict",
        help="Project one embedding onto the existing map.",
    )
    predict_parser.add_argument(
        "embedding",
        help="Path to a .npy file containing one embedding.",
    )

    args = parser.parse_args()

    if args.command == "train":
        build_map()

    elif args.command == "predict":
        embedding = np.load(args.embedding)
        print(project_embedding(embedding))


if __name__ == "__main__":
    main()
