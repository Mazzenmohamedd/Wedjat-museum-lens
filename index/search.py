import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import ImageOps

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "checkpoints"
ENCODER = "siglip+dinov3-base"
TEXT_ENCODER = "siglip"
MIN_MARGIN = 0.033
ONNX = bool(os.environ.get("MUSEUM_LENS_ONNX"))
PUBLIC = bool(os.environ.get("MUSEUM_LENS_KEY"))
GEM_WEBSITE = range(90_000_000, 91_000_000)


@lru_cache
def load_cropper():
    if ONNX:
        from onnx_models import OnnxCropper
        return OnnxCropper()
    from cropper import Cropper
    return Cropper()


@lru_cache
def load_encoder(name):
    if ONNX:
        from onnx_models import OnnxEncoder
        return OnnxEncoder(name)
    from encoders import Encoder
    return Encoder(name)


def join(vectors):
    return np.hstack(vectors) * len(vectors) ** -0.5


@lru_cache
def load_index(encoder, all_photos=False):
    ending = "_all.npz" if all_photos else ".npz"
    files = [np.load(CHECKPOINTS / (name + ending)) for name in encoder.split("+")]
    vectors = join([file["x"] for file in files]).astype(np.float32, copy=False)
    object_ids = files[0]["object_id"]
    if PUBLIC:
        allowed = (object_ids < GEM_WEBSITE.start) | (object_ids >= GEM_WEBSITE.stop)
        return vectors[allowed], object_ids[allowed]
    return vectors, object_ids


@lru_cache
def load_groups():
    catalog = pd.read_parquet(ROOT / "data" / "catalog.parquet")
    return dict(zip(catalog.object_id, catalog.title + " | " + catalog.period + " | " + catalog.medium))


@lru_cache
def group_sizes():
    return Counter(load_groups().values())


@lru_cache
def load_types():
    files = [file for file in ROOT.glob("data/catalog*.parquet") if file.stem != "catalog_raw"]
    catalog = pd.concat([pd.read_parquet(file, columns=["object_id", "type_detailed"]) for file in files])
    return dict(zip(catalog.object_id, catalog.type_detailed))


def nearest(vector, vectors, object_ids, k=5, groups={}):
    similarity = vectors @ vector
    order = np.argsort(-similarity)
    best = {}
    for i in order:
        object_id = int(object_ids[i])
        best.setdefault(groups.get(object_id, object_id), {"object_id": object_id, "similarity": float(similarity[i])})
        if len(best) == k:
            break
    return list(best.values())


def margin(found):
    return found[0]["similarity"] - found[1]["similarity"]


def is_sure(found):
    return margin(found) >= MIN_MARGIN


def shared_type(found):
    types = {load_types()[answer["object_id"]] for answer in found}
    return types.pop() if len(types) == 1 and types != {"Other"} else None


def find(vector, k=5, encoder=ENCODER, all_photos=False):
    found = nearest(vector, *load_index(encoder, all_photos), k, load_groups())
    for answer in found:
        answer["alike"] = group_sizes().get(load_groups().get(answer["object_id"]), 1)
    return found


def search(image, k=5, encoder=ENCODER, all_photos=False):
    image = ImageOps.exif_transpose(image).convert("RGB")
    views = [image, load_cropper().crop(image)]
    vectors = [join(load_encoder(name).encode_images(views)) for name in encoder.split("+")]
    return find(join(vectors), k, encoder, all_photos)


def search_text(text, k=10, all_photos=False):
    vector = load_encoder(TEXT_ENCODER).encode_text([text])[0]
    return nearest(join([vector, vector]), *load_index(TEXT_ENCODER, all_photos), k)
