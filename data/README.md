# Museum Lens: data

Egyptian Art (department 10) from the Met Collection API: public domain objects that have a photo.
Images and metadata are Met Open Access, released under CC0.

## Get started

You need the dataset zip (0.73 GB). It is the output of the Kaggle notebook
[Met Egyptian dataset](https://www.kaggle.com/code/mazenmuhammed1/met-egyptian-dataset).
From the repo root:

```
pip install -r requirements.txt
python data/setup_data.py path/to/met_egyptian.zip
python data/clean.py
python data/validate.py
```

`validate.py` must end with `OK`.

```python
import pandas as pd
df = pd.read_parquet("data/catalog.parquet")
train = df[df.split == "train"]          # image path: "data/images/" + row.image
```

## Files

| File | What it is |
| --- | --- |
| `download_met_egyptian.py` | How the dataset was downloaded. Slow (the Met API blocks fast clients), only needed to rebuild from zero |
| `setup_data.py` | Unpacks the zip into `raw/`, `images/` and `catalog_raw.parquet` |
| `label_map.yaml` | Free text to classes. Edit this file to change a label rule |
| `clean.py` | `catalog_raw.parquet` to `catalog.parquet`: labels and split. `--counts` prints the raw value counts |
| `validate.py` | Checks the catalog and opens every image |
| `split.csv` | The saved split. Editing a label rule does not move objects between train and test |
| `raw/`, `images/` | Not in git, they come from the zip |

## Statistics

| | |
| --- | --- |
| Records downloaded | 14,264 |
| Public domain with an image | 13,506 |
| Objects in the catalog | 13,495 (11 had an image that did not download) |
| Images | 22,154, longest side at most 512 px |
| Objects with 2 images | 8,659 |

Each object has at most 2 images here, even when the Met has more. `download_more_photos.py` gets the others, up to
5 per object: 8,697 photos in `images_more/`, listed in `more_photos.csv`. They are only for the search index.
12 more are listed by the Met but do not download.

## Objects of the Grand Egyptian Museum (GEM)

Both are only for the search index, never for training. `catalog.parquet` does not change.

- `add_gem.py` makes `catalog_gem.parquet` and `images_gem/` (object_id is 90,000,000 + the GEM number). The texts and
  photos are (c) Grand Egyptian Museum, with no open license: **never push them to a public repo**.
- `add_gem_videos.py` adds 52 statues from video frames, one box in each, MIT license. Export the
  [Roboflow dataset](https://universe.roboflow.com/gem-v1ist/gem-pmd0b) as COCO and unzip it to `GEM.v1i.coco/`.
  `gem_videos.csv` lists the objects, checked by hand. It writes `catalog_gem_videos.parquet`, `gem_video_photos.csv`
  (10 photos per object for the index) and `eval/val_gem.csv`, `eval/test_gem.csv` (5 per object to search for). The
  index gets the first 40% of a video and the tests the last 30%: the folders of the dataset mix frames of the same
  second.

## `catalog.parquet`

One row per object: `object_id`, `title`, `objectName`, `period`, `dynasty`, `medium`, `objectDate`,
`objectURL`, `image`, `extra_images` (list), `n_images`, and:

- `period_label`, `material_label`, `type_label`: the classes below
- `type_detailed`, `material_detailed`: the same labels with extra classes, see below
- `split`: `train`, `val` or `test`
- `is_bw`: the main photo is black and white (1,792 objects)
- `image_group`: objects with the same value share an identical photo

| Period | Objects | Material | Objects | Type | Objects |
| --- | --: | --- | --: | --- | --: |
| New Kingdom | 5,121 | Faience | 2,769 | Jewelry | 1,261 |
| Middle Kingdom | 2,571 | Limestone | 1,713 | Vessel | 1,173 |
| Third Intermediate | 1,006 | Pottery | 1,138 | Scarab | 1,145 |
| Late Period | 951 | Bronze | 801 | Stela/Relief | 1,074 |
| Ptolemaic/Roman | 917 | Wood | 788 | Shabti | 919 |
| Predynastic | 345 | Gold/Metal | 658 | Amulet | 916 |
| Early Dynastic | 235 | Granite/Hard stone | 377 | Statue/Statuette | 746 |
| Old Kingdom | 191 | Other | 5,251 | Other | 6,261 |
| Other | 2,158 | | | | |

## Label rules

- Unclear means `Other`, never a guess.
- **Period:** a range over two classes is `Other`. The largest case is "Late Period–Ptolemaic Period" (586 objects).
  Intermediate periods without a class and modern copies are also `Other`.
- **Material:** the first material named wins. Copper alloy and cupreous metal count as `Bronze`.
- **Type:** decided by the start of `objectName` only, so a shabti box is not a `Shabti`.

## Detailed labels

The 8 classes put many clear objects in `Other`, so the `*_detailed` columns add classes for them.
An object that has one of the 8 classes keeps it.

- **Type**, `Other` goes from 46% to 22%: Seal/Sealing 1,181, Tool/Weapon 507, Funerary cone 361, Inlay/Tile 307, Facsimile 276, Ostracon/Papyrus 260, Textile 233, Coffin/Mummy/Mask 179
- **Material**, `Other` goes from 39% to 6%: Mud/Clay 1,190, Steatite 1,018, Glass 485, Semi-precious stone 374, Paper/Papyrus 367, Travertine 316, Linen 294, Ivory/Bone 262, Flint 163

Comparison with frozen DINOv2-small features and a linear classifier, on the same test objects:

| | F1 on the original classes | Correct named answer | Right when it names a class |
| --- | --: | --: | --: |
| Type, 8 classes | 0.811 | 42.5% | 84.2% |
| Type, detailed | 0.820 | 63.2% | 83.5% |
| Material, 8 classes | 0.715 | 45.7% | 78.4% |
| Material, detailed | 0.725 | 73.9% | 77.3% |

- Use the detailed labels for type and material. Period has no detailed version: training on
  date ranges was tried and made no measurable difference, so it was removed.
- Weak classes: Inlay/Tile 0.43, Semi-precious stone 0.50, Ivory/Bone 0.51, Glass 0.59, Coffin/Mummy/Mask 0.61.
- **Photo bias:** 82% of the sealings have only a black and white photo (`is_bw`). On color photos the
  F1 of Seal/Sealing falls from 0.92 to 0.43 (only 17 test objects) and Mud/Clay from 0.93 to 0.63 (30), so do not trust the high
  numbers for a visitor's photo. Always report the color photos too: `--color-photos`.

To repeat it (also needs `torch` and `transformers`):

```
python experiments/embed.py features.npz
python experiments/compare_labels.py features.npz
python experiments/compare_labels.py features.npz --color-photos
```

## Split

70/15/15 by object (9,447 / 2,024 / 2,024), balanced over the three labels, fixed seed.
All images of an object are in one split. 981 objects share a photo with another object
(289 groups), and each group also stays in one split.

## Know before you train

- `Other` is a mix of unrelated things. Leave it out of the training loss and of the accuracy
  for that label, or report it separately. Every object still belongs in the search index.
- Classes are unbalanced (Old Kingdom 191, New Kingdom 5,121): use macro F1 and class weights.
- When searching, two objects of the same `image_group` are the same photo. Count a hit on either as correct.
- Do not change the split after training has started, or test objects will leak into train.
