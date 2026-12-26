import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from clean import add_labels

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FRAMES = ROOT / "GEM.v1i.coco"
WRONG_FRAMES = ["Guardian Statue with Nemes Headcloth/frames2_0002",
                "Amenhotep III as Standard Bearer/frames2_0582",
                "Amenhotep III as Standard Bearer/frames2_0594"]
COLUMNS = ["path", "object_id", "x", "y", "width", "height"]


def read_frames():
    rows = []
    for part in ("train", "valid", "test"):
        data = json.loads((FRAMES / part / "_annotations.coco.json").read_text(encoding="utf-8"))
        files = {image["id"]: image["file_name"] for image in data["images"]}
        labels = {category["id"]: category["name"] for category in data["categories"]}
        for box in data["annotations"]:
            file = files[box["image_id"]]
            rows.append([f"{FRAMES.name}/{part}/{file}", labels[box["category_id"]], *box["bbox"]])
    frames = pd.DataFrame(rows, columns=["path", "label", "x", "y", "width", "height"])
    frames = frames.drop_duplicates("path")
    frames[["video", "number"]] = frames.path.str.extract(r"/([^/]*?)(\d+)_jpg\.rf\.")
    wrong = (frames.label + "/" + frames.video + frames.number).isin(WRONG_FRAMES)
    return frames[~wrong].astype({"number": int})


def pick(frames, start, end, count):
    last = len(frames) - 1
    return frames.iloc[np.linspace(start * last, end * last, count).astype(int)]


def main():
    objects = pd.read_csv(DATA / "gem_videos.csv", keep_default_na=False)
    frames = read_frames()
    index, queries = [], []
    for item in objects.itertuples():
        own = frames[(frames.label == item.label) & ((item.video == "") | (frames.video == item.video))]
        own = own.sort_values(["video", "number"]).assign(object_id=item.object_id)
        index.append(pick(own, 0, 0.4, 10))
        queries.append(pick(own, 0.7, 1, 5))
    pd.concat(index)[COLUMNS].to_csv(DATA / "gem_video_photos.csv", index=False)
    for name, part in (("val", queries[::2]), ("test", queries[1::2])):
        table = pd.concat(part)[COLUMNS].rename(columns={"path": "query_path"}).assign(in_catalog=True)
        table.to_csv(ROOT / "eval" / f"{name}_gem.csv", index=False)

    met = pd.read_parquet(DATA / "catalog.parquet")
    photos = pd.concat(index).groupby("object_id").path.agg(list)
    df = objects[objects.object_id > 91_000_000].reset_index(drop=True)
    df["image"] = [photos[i][0] for i in df.object_id]
    df["extra_images"] = [photos[i][1:] for i in df.object_id]
    df["n_images"] = df.extra_images.str.len() + 1
    df = df.assign(dynasty="", medium="", objectDate="", is_bw=False, split="index", image_group=df.object_id,
                   objectURL="https://universe.roboflow.com/gem-v1ist/gem-pmd0b")
    add_labels(df, yaml.safe_load((DATA / "label_map.yaml").read_text(encoding="utf-8")))
    df[met.columns].to_parquet(DATA / "catalog_gem_videos.parquet", index=False)
    print(df[["object_id", "title", "period_label", "type_label"]].to_string(index=False))


if __name__ == "__main__":
    main()
