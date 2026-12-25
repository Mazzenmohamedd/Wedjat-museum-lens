"""Photos with a box around the object, to train the YOLO cropper.

    python index/make_yolo_data.py      # needs data/add_gem_videos.py and gem_test/images

Three kinds of photos:
  video frames of the GEM statues, with the boxes of the dataset
  Met objects cut out and pasted on a blurred museum hall, for scarabs, amulets, vessels...
  every fourth Met object stays in its studio photo
No test object is used: from GEM the objects of eval/val_gem.csv, from the Met the train split.
The halls are video frames too, not the gem_test photos that the test set uses.

Output: yolo_data/ (not in git), in the format of ultralytics: images/, labels/ and data.yaml.
"""
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "data"), str(ROOT / "eval")]
import make_visitor_set as visitor
from add_gem_videos import pick, read_frames

OUT = ROOT / "yolo_data"
FRAMES_PER_OBJECT = 100
MET_OBJECTS = 4000
CHECK_OBJECTS = 5


def gem_frames():
    """Frames of the val objects: path, object_id and box."""
    objects = pd.read_csv(ROOT / "data" / "gem_videos.csv", keep_default_na=False)
    objects = objects[objects.object_id.isin(pd.read_csv(ROOT / "eval" / "val_gem.csv").object_id)]
    frames, chosen = read_frames(), []
    for item in objects.itertuples():
        own = frames[(frames.label == item.label) & ((item.video == "") | (frames.video == item.video))]
        chosen.append(pick(own.sort_values(["video", "number"]), 0, 1, FRAMES_PER_OBJECT)
                      .assign(object_id=item.object_id))
    return pd.concat(chosen).drop_duplicates("path")


def write_label(name, part, left, top, width, height):
    """One line per photo: class 0, center and size as shares of the photo."""
    text = f"0 {left + width / 2:.5f} {top + height / 2:.5f} {width:.5f} {height:.5f}\n"
    (OUT / "labels" / part / f"{name}.txt").write_text(text)


def make_met_photo(job):
    """A Met object in its studio photo, or 20 to 80 percent of a hall and anywhere in it."""
    path, hall_path, name, part, seed = job
    rng = np.random.default_rng(seed)
    image, hall = cv2.imread(str(ROOT / path)), cv2.imread(str(ROOT / hall_path))
    mask = visitor.object_mask(image)
    rows, cols = np.where(mask.max(axis=1) > 0.5)[0], np.where(mask.max(axis=0) > 0.5)[0]
    if seed % 4 == 0:
        (big_h, big_w), h, w = image.shape[:2], np.ptp(rows) + 1, np.ptp(cols) + 1
        cv2.imwrite(str(OUT / "images" / part / f"{name}.jpg"), image)
        write_label(name, part, cols[0] / big_w, rows[0] / big_h, w / big_w, h / big_h)
        return
    around = np.s_[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    scale = min(hall.shape[0], hall.shape[1]) * rng.uniform(0.2, 0.8) / max(np.ptp(rows) + 1, np.ptp(cols) + 1)
    image = cv2.resize(image[around], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask[around], (image.shape[1], image.shape[0]))[..., None]
    hall = cv2.GaussianBlur(hall, (0, 0), rng.uniform(2, 10))
    (big_h, big_w), (h, w) = hall.shape[:2], image.shape[:2]
    top, left = rng.integers(0, big_h - h + 1), rng.integers(0, big_w - w + 1)
    place = hall[top:top + h, left:left + w]
    place[:] = image * mask + place * (1 - mask)
    cv2.imwrite(str(OUT / "images" / part / f"{name}.jpg"), hall)
    write_label(name, part, left / big_w, top / big_h, w / big_w, h / big_h)


def main():
    for kind in ("images", "labels"):
        for part in ("train", "check"):
            (OUT / kind / part).mkdir(parents=True, exist_ok=True)
    frames = gem_frames()
    check = set(frames.object_id.unique()[-CHECK_OBJECTS:])
    for i, frame in enumerate(frames.itertuples()):
        part = "check" if frame.object_id in check else "train"
        shutil.copy(ROOT / frame.path, OUT / "images" / part / f"gem_{i}.jpg")
        write_label(f"gem_{i}", part, frame.x / 480, frame.y / 640, frame.width / 480, frame.height / 640)

    met = pd.read_parquet(ROOT / "data" / "catalog.parquet")
    met = met[(met.split == "train") & ~met.is_bw].sample(MET_OBJECTS, random_state=0)
    halls = {part: frames[frames.object_id.isin(check) == (part == "check")].path for part in ("train", "check")}
    jobs = []
    for i, image in enumerate(met.image):
        part = "check" if i % 100 < CHECK_OBJECTS else "train"
        jobs.append((f"data/images/{image}", halls[part].iloc[i % len(halls[part])], f"met_{i}", part, i))
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(make_met_photo, jobs, chunksize=16))
    (OUT / "data.yaml").write_text(f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/check\nnames: [object]\n")
    print({part: len(list((OUT / "images" / part).iterdir())) for part in ("train", "check")})


if __name__ == "__main__":
    main()
