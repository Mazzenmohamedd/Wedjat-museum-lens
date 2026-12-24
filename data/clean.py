"""Add labels and the train/val/test split: catalog_raw.parquet -> catalog.parquet.

    python data/clean.py            # build
    python data/clean.py --counts   # only print the raw value counts
"""
import hashlib
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

DATA = Path(__file__).resolve().parent
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42
OTHER = "Other"


# ---------- labels ----------

def word_pattern(words):
    """Regex that finds any of the words as a whole word, with an optional plural "s"."""
    longest_first = sorted(words, key=len, reverse=True)
    options = "|".join(re.escape(word) for word in longest_first)
    return re.compile(rf"(?<![^\W_])(?:{options})s?(?![^\W_])", re.IGNORECASE)


def load_rules(section):
    """One section of label_map.yaml -> ({class name: pattern}, pattern of the "other" words)."""
    classes = {name: word_pattern(words) for name, words in section["classes"].items()}
    return classes, word_pattern(section["other"])


def label_period(text, classes, other):
    """The class named in the text. Unclear text, or more than one class, is Other."""
    if "?" in text or other.search(text):
        return OTHER
    found = [name for name, pattern in classes.items() if pattern.search(text)]
    return found[0] if len(found) == 1 else OTHER


def label_type(text, classes, other):
    """The first class found at the start of the name: the rest is only description."""
    start = re.split(r"[,;(]", text)[0]
    if other.search(start):
        return OTHER
    for name, pattern in classes.items():
        if pattern.search(start):
            return name
    return OTHER


def label_material(text, classes, other):
    """The material named first. "X (?)", or "X or Y" from two classes, is Other."""
    found = []
    for name, pattern in [*classes.items(), (OTHER, other)]:
        found += [(match.start(), match.end(), name) for match in pattern.finditer(text)]
    if not found:
        return OTHER
    # First in the text wins, then the longest ("fired clay" beats "fired"), then a class beats Other.
    found.sort(key=lambda f: (f[0], -f[1], f[2] == OTHER))
    _, end, material = found[0]

    rest = text[end:]
    if re.match(r"\s*\(?\s*\?", rest):
        return OTHER
    if re.match(r"\s+or\s", rest):
        next_materials = [name for start, _, name in found if start >= end]
        if next_materials and next_materials[0] != material:
            return OTHER
    return material


def add_labels(df, label_map):
    # 33 objects have no objectName, their title is used instead
    names = df.objectName.where(df.objectName.str.strip() != "", df.title)

    rules = load_rules(label_map["period"])
    df["period_label"] = [label_period(text, *rules) for text in df.period]
    rules = load_rules(label_map["material"])
    df["material_label"] = [label_material(text, *rules) for text in df.medium]
    rules = load_rules(label_map["type"])
    df["type_label"] = [label_type(text, *rules) for text in names]

    # Detailed type: a second look at the objects that are still Other
    rules = load_rules(label_map["type_detailed"])
    second_look = pd.Series([label_type(text, *rules) for text in names])
    df["type_detailed"] = df.type_label.where(df.type_label != OTHER, second_look)

    # Detailed material: the same rule with more classes
    material = label_map["material"]
    more_classes = {**material["classes"], **label_map["material_detailed"]["classes"]}
    rules = load_rules({"classes": more_classes, "other": material["other"]})
    df["material_detailed"] = [label_material(text, *rules) for text in df.medium]


# ---------- photos ----------

def read_photo(name):
    """(hash of the file, True if the photo is black and white)."""
    path = DATA / "images" / name
    with Image.open(path) as image:
        image.draft("RGB", (64, 64))  # decode at a small size, much faster
        pixels = np.asarray(image.convert("RGB").resize((64, 64)), int)
    color = (pixels.max(axis=2) - pixels.min(axis=2)).mean()  # 0 when red = green = blue
    return hashlib.md5(path.read_bytes()).hexdigest(), bool(color < 2)


def add_photo_info(df):
    """Add is_bw and image_group. Objects that share an identical photo get the same group."""
    photos = pd.DataFrame({
        "object_id": df.object_id,
        "name": [[image, *extras] for image, extras in zip(df.image, df.extra_images)],
    }).explode("name", ignore_index=True)
    with ThreadPoolExecutor(8) as pool:
        photos["hash"], photos["is_bw"] = zip(*pool.map(read_photo, photos.name))
    df["is_bw"] = df.image.map(photos.set_index("name").is_bw)

    # Every object starts as its own group. Groups that share a photo merge until nothing changes.
    group = photos.object_id
    while True:
        merged = group.groupby(photos.hash).transform("min")
        merged = merged.groupby(photos.object_id).transform("min")
        if merged.equals(group):
            break
        group = merged
    df["image_group"] = df.object_id.map(group.groupby(photos.object_id).first())


# ---------- split ----------

def make_split(df):
    """70/15/15 by image group, balanced over period, type and material."""
    first = df.drop_duplicates("image_group").set_index("image_group")
    labels = dict(zip(first.index, zip(first.period_label, first.type_label, first.material_label)))
    size = Counter(df.image_group)

    # Shuffle, then put groups with the same labels next to each other
    groups = sorted(labels)
    random.Random(SEED).shuffle(groups)
    groups.sort(key=labels.get)

    # Give each group to the split that is furthest below its share
    split_of, count, total = {}, Counter(), 0
    for group in groups:
        total += size[group]
        split = max(SPLITS, key=lambda s: SPLITS[s] * total - count[s])
        split_of[group] = split
        count[split] += size[group]
    return df.image_group.map(split_of)


def add_split(df):
    """The split is saved, so editing a label rule never moves an object between train and test."""
    path = DATA / "split.csv"
    if not path.exists():
        df.assign(split=make_split(df))[["object_id", "split"]].to_csv(path, index=False)
    saved = pd.read_csv(path).set_index("object_id").split
    df["split"] = df.object_id.map(saved)
    if df.split.isna().any():
        sys.exit("split.csv does not cover every object. Delete it to make a new split.")


# ---------- main ----------

def print_counts(df):
    for column in ("period", "medium", "objectName"):
        print(f"\n== {column}\n{df[column].value_counts().head(60).to_string()}")


def print_summary(df):
    print(f"{len(df)} objects, {df.n_images.sum()} images")
    for column in ("period_label", "material_label", "type_label", "material_detailed", "type_detailed"):
        table = pd.crosstab(df[column], df.split, margins=True)
        print("\n" + table[["train", "val", "test", "All"]].to_string())


def main():
    df = pd.read_parquet(DATA / "catalog_raw.parquet")
    if "--counts" in sys.argv:
        print_counts(df)
        return
    label_map = yaml.safe_load((DATA / "label_map.yaml").read_text(encoding="utf-8"))
    df = df.drop(columns="culture")  # always empty
    df = df.sort_values("object_id", ignore_index=True)
    add_labels(df, label_map)
    add_photo_info(df)
    add_split(df)
    df.to_parquet(DATA / "catalog.parquet", index=False)
    print_summary(df)


if __name__ == "__main__":
    main()
