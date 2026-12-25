"""Find the closest objects of the catalog.

    from search import search
    search(image, k=5)     # [{"object_id": 544118, "similarity": 0.91, "alike": 1}, ...], best first
    search_text("bronze cat statue", k=10)
    is_sure(found)         # True: show the first answer
    shared_type(found)     # not sure, but "Scarab": say that it is a scarab. None: "maybe one of these five"

The photo is searched twice, whole and cropped to the object (index/cropper.py), and the two
similarities are averaged. Cropping alone helps with a museum hall behind, but costs a little on clean
and on blurred photos (index/cropper_val.csv).

Two encoders together find more than each one alone (index/cropper_val.csv). "siglip+dinov3-base" means:
the similarity is the average of both.

Hundreds of objects are copies: 266 shabtis have the same title, period and medium. They count as one
answer, with the most similar one of them, and "alike" says how many there are. Otherwise five copies would
fill the five places and compete with each other (index/README.md).

The app must pass all_photos=True, to search in every photo we have. Without it, the photos of the val and
test sets are missing: that is the index for measuring.

Plain numpy: comparing with all 28,348 photos takes a few milliseconds, and gives the same answers
as FAISS IndexFlatIP, which has no version for Python 3.15.
"""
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


@lru_cache
def load_cropper():
    from cropper import Cropper
    return Cropper()


@lru_cache
def load_encoder(name):
    from encoders import Encoder
    return Encoder(name)


def join(vectors):
    """Put vectors of the same photos side by side: their product is the average similarity."""
    return np.hstack(vectors) * len(vectors) ** -0.5


@lru_cache
def load_index(encoder, all_photos=False):
    ending = "_all.npz" if all_photos else ".npz"
    files = [np.load(CHECKPOINTS / (name + ending)) for name in encoder.split("+")]
    return join([file["x"] for file in files]), files[0]["object_id"]


@lru_cache
def load_groups():
    """object_id -> title, period and medium. The GEM objects are not here: each is its own group."""
    catalog = pd.read_parquet(ROOT / "data" / "catalog.parquet")
    return dict(zip(catalog.object_id, catalog.title + " | " + catalog.period + " | " + catalog.medium))


@lru_cache
def group_sizes():
    return Counter(load_groups().values())


@lru_cache
def load_types():
    """object_id -> type, for example "Scarab" or "Vessel"."""
    files = [file for file in ROOT.glob("data/catalog*.parquet") if file.stem != "catalog_raw"]
    catalog = pd.concat([pd.read_parquet(file, columns=["object_id", "type_detailed"]) for file in files])
    return dict(zip(catalog.object_id, catalog.type_detailed))


def nearest(vector, vectors, object_ids, k=5, groups={}):
    """An object with several photos counts once, with its most similar photo. So does a group of objects."""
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
    """Is the first answer clearly better than the second one? Then it is right about 8 times out of 10."""
    return margin(found) >= MIN_MARGIN


def shared_type(found):
    """The type of the answers when all have the same one, otherwise None. "Other" says nothing to a visitor."""
    types = {load_types()[answer["object_id"]] for answer in found}
    return types.pop() if len(types) == 1 and types != {"Other"} else None


def search(image, k=5, encoder=ENCODER, all_photos=False):
    image = ImageOps.exif_transpose(image).convert("RGB")
    views = [image, load_cropper().crop(image)]
    vectors = [join(load_encoder(name).encode_images(views)) for name in encoder.split("+")]
    found = nearest(join(vectors), *load_index(encoder, all_photos), k, load_groups())
    for answer in found:
        answer["alike"] = group_sizes().get(load_groups().get(answer["object_id"]), 1)
    return found


def search_text(text, k=10, all_photos=False):
    """English works much better than Arabic (index/README.md)."""
    vector = load_encoder(TEXT_ENCODER).encode_text([text])[0]
    return nearest(join([vector, vector]), *load_index(TEXT_ENCODER, all_photos), k)
