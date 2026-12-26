import json

import pandas as pd

from vision import ROOT, load_image

from . import pipeline
from .catalog import FOLDER
from .passport import to_jpeg
from .schemas import Identification

PHOTOS = ["painted_pair_202018996.jpg", "scribe_a_180794103.jpg", "netjeraperef_180190285.jpg",
          "senusret_i_head_180794633.jpg"]
MET_PHOTO = "544227_1.jpg"
MET_CREDITS = {"title": "Hippopotamus (\"William\"), a photo that is also in the index",
               "author": "The Met", "license": "CC0",
               "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
               "page": "https://www.metmuseum.org/art/collection/search/544227"}
CREDITS = ["title", "author", "license", "license_url", "page"]


def add(name, path, credits):
    out = FOLDER / "demo"
    (out / f"{name}.jpg").write_bytes(to_jpeg(load_image(path), 1000))
    photo = load_image(out / f"{name}.jpg")
    result = pipeline.identify(photo)
    best = result["top_k"][0]
    heatmap = pipeline.explain(photo, best["object_id"], "catalog")
    (out / f"{name}_heatmap.jpg").write_bytes(to_jpeg(heatmap, 1000))
    (out / f"{name}.json").write_text(Identification(**result).model_dump_json(indent=2), encoding="utf-8")
    print(name, result["status"], best["title"])
    return {"name": name, "photo": f"/demo/{name}.jpg", "result": f"/demo/{name}.json",
            "heatmap": f"/demo/{name}_heatmap.jpg", **credits}


def main():
    credits = pd.read_csv(ROOT / "gem_test" / "labels.csv").set_index("image")[CREDITS]
    index = [add("hippo", ROOT / "data" / "images" / MET_PHOTO, MET_CREDITS)]
    for file in PHOTOS:
        index.append(add(file.rsplit("_", 1)[0], ROOT / "gem_test" / "images" / file, credits.loc[file].to_dict()))
    (FOLDER / "demo" / "index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
