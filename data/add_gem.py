"""Build a small catalog of famous Grand Egyptian Museum (GEM) objects, in the format of catalog.parquet.

    python data/add_gem.py       # put this file in data/, next to clean.py

Output: data/catalog_gem.parquet and data/images_gem/*.jpg (19 objects, 28 photos).

It is a separate file on purpose: these objects are for the search index only, never for training
(split = "index"), and catalog.parquet stays exactly as validate.py expects it. To search both:

    met = pd.read_parquet("data/catalog.parquet")
    gem = pd.read_parquet("data/catalog_gem.parquet")
    index = pd.concat([met.assign(folder="images"), gem.assign(folder="images_gem")], ignore_index=True)
    # photo path: "data/" + row.folder + "/" + row.image

object_id is 90,000,000 + the GEM number, so it never meets a Met id.

Texts and photos are (c) Grand Egyptian Museum, with no open license. Fine for a course project,
but do not push the output to a public repo. Add to .gitignore:
    data/images_gem/
    data/catalog_gem.parquet
"""
import io
import json
import time
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import yaml
from PIL import Image

from clean import add_labels

DATA = Path(__file__).resolve().parent
OUT = DATA / "images_gem"
# Records and photos collected from gem.eg, pinned to one commit
REPO = "https://raw.githubusercontent.com/AHMED996552/GEM/a7221f3aa653f32c762e89df1e1e9bff58cfcaca/data/GEM_dataset/"
ID_BASE = 90_000_000
MAX_SIDE = 512  # like the Met images

# The type rules read the start of objectName. These titles do not start with the kind of object.
OBJECT_NAMES = {
    2564: "Statuette, hawk",
    48136: "Statue, colossal, king",
    48137: "Statue, colossal, queen",
}


def fetch(*urls):
    """The first URL that answers. Each one is tried 3 times."""
    error = None
    for url in urls:
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=60, headers={"User-Agent": "Wedjat student project"})
                r.raise_for_status()
                return r.content
            except requests.RequestException as e:
                error = e
                time.sleep(2 ** attempt)
    raise SystemExit(f"could not download {urls[0]}: {error}")


def crop_border(image):
    """Cut the wide black border of the studio photos: the object fills more of the picture."""
    light = np.asarray(image.convert("L")) > 40
    rows, cols = np.where(light.mean(axis=1) > 0.01)[0], np.where(light.mean(axis=0) > 0.01)[0]
    if len(rows) == 0 or len(cols) == 0:
        return image
    pad = round(0.04 * max(image.size))
    return image.crop((max(cols[0] - pad, 0), max(rows[0] - pad, 0),
                       min(cols[-1] + pad, image.width), min(rows[-1] + pad, image.height)))


def save_photo(photo, name):
    path = OUT / name
    if path.exists():
        return
    content = fetch(REPO + quote(photo["local_path"]), photo["source_url"])
    image = crop_border(Image.open(io.BytesIO(content)).convert("RGB"))
    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    image.save(path, quality=92)


def main():

    records = json.loads(fetch(REPO + "gem_website/artefacts.json"))["artefacts"]
    OUT.mkdir(exist_ok=True)
    rows = []
    for a in records:
        number = a["gem_number"]
        object_id = ID_BASE + number
        names = [f"{object_id}.jpg" if i == 0 else f"{object_id}_{i}.jpg" for i in range(len(a["images"]))]
        for photo, name in zip(a["images"], names):
            save_photo(photo, name)
        dynasty = a["dynasty"]["number"] if a["dynasty"] else None
        rows.append({
            "object_id": object_id,
            "title": a["name"]["en"],
            "objectName": OBJECT_NAMES.get(number, a["name"]["en"]),
            "period": a["era"]["en"],
            "dynasty": f"Dynasty {dynasty}" if dynasty else "",
            "medium": a["material"]["en"],
            "objectDate": "",
            "objectURL": a["source_url"]["en"],
            "image": names[0],
            "extra_images": names[1:],
            "n_images": len(names),
            "is_bw": False,
            "image_group": object_id,
            "split": "index",
            # Not in the Met catalog: for the result page
            "title_ar": a["name"]["ar"],
            "gallery": a["gallery"]["en"],
            "description": a["description"]["en"],
            "description_ar": a["description"]["ar"],
        })
    df = pd.DataFrame(rows)
    add_labels(df, yaml.safe_load((DATA / "label_map.yaml").read_text(encoding="utf-8")))

    met = pd.read_parquet(DATA / "catalog.parquet")
    missing = set(met.columns) - set(df.columns)
    if missing or set(df.object_id) & set(met.object_id):
        raise SystemExit(f"does not fit catalog.parquet: missing columns {missing} or repeated ids")
    extra = [c for c in df.columns if c not in met.columns]
    df = df[[*met.columns, *extra]]
    df.to_parquet(DATA / "catalog_gem.parquet", index=False)
    print(df[["object_id", "title", "period_label", "material_detailed", "type_detailed"]].to_string(index=False))
    print(f"done: {len(df)} objects, {df.n_images.sum()} photos in {OUT}")


if __name__ == "__main__":
    main()
