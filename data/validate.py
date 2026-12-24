"""Check data/catalog.parquet against the images and the label map. Exits 1 on any problem.

    python data/validate.py
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image

DATA = Path(__file__).resolve().parent


def check_classes(df, column, classes):
    """Every split must contain exactly the classes of the label map."""
    return [f"{column}: classes in {split} differ from the label map: {set(labels) ^ classes}"
            for split, labels in df.groupby("split")[column] if set(labels) != classes]


def check_table(df, label_map, files):
    """Return a list of problems (empty when the catalog is fine)."""
    bad = []
    used = [name for image, extras in zip(df.image, df.extra_images) for name in [image, *extras]]
    if df.object_id.duplicated().any():
        bad.append("duplicate object_id")
    if len(used) != len(set(used)):
        bad.append("an image file belongs to two objects")
    if set(used) - files:
        bad.append(f"{len(set(used) - files)} images missing on disk")
    if files - set(used):
        bad.append(f"{len(files - set(used))} image files not in the catalog")
    if (df.n_images != 1 + df.extra_images.map(len)).any():
        bad.append("n_images does not match extra_images")
    if set(df.split) != {"train", "val", "test"}:
        bad.append(f"unexpected split values {set(df.split)}")
    if (df.groupby("image_group").split.nunique() > 1).any():
        bad.append("leak: objects sharing a photo are in different splits")
    share = df.split.value_counts(normalize=True)
    for name, want in (("train", 0.70), ("val", 0.15), ("test", 0.15)):
        if abs(share.get(name, 0) - want) > 0.01:
            bad.append(f"{name} is {share.get(name, 0):.1%}, expected {want:.0%}")
    for name in ("period", "material", "type"):
        bad += check_classes(df, f"{name}_label", {*label_map[name]["classes"], "Other"})
    for name in ("material", "type"):
        old, new = df[f"{name}_label"], df[f"{name}_detailed"]
        if ((old != "Other") & (old != new)).any():
            bad.append(f"{name}: the detailed label contradicts the 8-class label")
        classes = {*label_map[name]["classes"], *label_map[f"{name}_detailed"]["classes"], "Other"}
        bad += check_classes(df, f"{name}_detailed", classes)
    return bad


def unreadable(name):
    try:
        with Image.open(DATA / "images" / name) as im:
            im.load()
    except Exception:
        return name


def main():
    df = pd.read_parquet(DATA / "catalog.parquet")
    label_map = yaml.safe_load((DATA / "label_map.yaml").read_text(encoding="utf-8"))
    files = {p.name for p in (DATA / "images").iterdir()}
    problems = check_table(df, label_map, files)
    with ThreadPoolExecutor(8) as pool:
        broken = [n for n in pool.map(unreadable, sorted(files)) if n]
    if broken:
        problems.append(f"{len(broken)} unreadable images, e.g. {broken[:5]}")
    print(f"{len(df)} objects, {len(files)} images checked")
    if problems:
        sys.exit("PROBLEMS:\n- " + "\n- ".join(problems))
    print("OK")


if __name__ == "__main__":
    main()
