"""Vision package: cropping, explanations, attributes and the UMAP map.

Submodules are loaded only when used, so `import vision` does not load torch.
"""
import importlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "checkpoints"

_EXPORTS = {
    "detect_and_crop": "cropper",
    "explain_match": "explain",
    "explain_object": "explain",
    "predict_attributes": "attributes",
    "train_attributes": "attributes",
    "build_map": "build_umap",
    "project_embedding": "build_umap",
}
__all__ = ["load_image", "embed_image", *_EXPORTS]


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(importlib.import_module(f".{_EXPORTS[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def load_image(source):
    """Path, bytes, file object or PIL image -> upright RGB PIL image."""
    try:
        if isinstance(source, Image.Image):
            image = source
        else:
            image = Image.open(io.BytesIO(source) if isinstance(source, bytes) else source)
        return ImageOps.exif_transpose(image).convert("RGB")
    except FileNotFoundError:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError(f"Invalid image: {error}") from error


def require(path, hint):
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing {path}. {hint}")
    return Path(path)


def project_module(name):
    """Import a module from the existing index/ folder."""
    folder = str(ROOT / "index")
    if folder not in sys.path:
        sys.path.append(folder)
    return importlib.import_module(name)


def load_index():
    """The app's existing index: (vectors, object_ids), several rows per object."""
    search = project_module("search")
    for name in search.ENCODER.split("+"):
        require(CHECKPOINTS / f"{name}_all.npz", f"Run: python index/build_index.py {name}")
    vectors, object_ids = search.load_index(search.ENCODER, True)
    if len(vectors) != len(object_ids):
        raise ValueError("Index is corrupted: vectors and object_ids differ in length")
    return np.asarray(vectors, np.float32), np.asarray(object_ids, np.int64)


def load_catalog(columns):
    """Every catalog in data/ except the raw one."""
    require(ROOT / "data" / "catalog.parquet", "See data/README.md")
    files = sorted(f for f in ROOT.glob("data/catalog*.parquet") if f.stem != "catalog_raw")
    return pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)


def check_embedding(embedding, size):
    vector = np.asarray(embedding, np.float32).squeeze()
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f"Expected a finite embedding of length {size}, got shape {vector.shape}")
    return vector[None, :]


def embed_image(image):
    """The same query vector that index/search.py builds for a visitor photo.

    It uses the existing YOLO cropper, because the index was built with it.
    """
    image = load_image(image)
    search = project_module("search")
    require(CHECKPOINTS / "yolo.pt", "Run: python index/train_yolo.py")
    views = [image, search.load_cropper().crop(image)]
    return search.join([search.join(search.load_encoder(name).encode_images(views))
                        for name in search.ENCODER.split("+")])