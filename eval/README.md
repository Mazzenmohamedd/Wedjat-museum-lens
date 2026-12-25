# Museum Lens: test and evaluation

The exam for the search: which photos it is tested with, and the scripts that give the marks.
First set up the data (see `data/README.md`), then from the repo root:

```
pip install -r requirements.txt
python data/download_more_photos.py         # more views for the index, about 25 minutes
python experiments/gem_test.py download     # real visitor photos, also used as backgrounds
python eval/make_visitor_set.py             # makes eval/visitor_images (265 MB)
```

The csv files are already in the repo. `make_test_sets.py` makes the same ones again.

## The test sets

| Set | File | Photos | What it asks |
| --- | --- | --: | --- |
| Multi-view | `test_multiview.csv` | 880 | The second photo of an object: does the search find the object? |
| Not in catalog | the same file, `in_catalog` = False | 200 | The object was taken out of the index: does the search say so? |
| Visitor-like | `test_visitor.csv` | 6,480 | The same photos with angle, blur, glare, crop, a museum hall behind, and all together |
| Real photos | `gem_test/labels.csv` | 120 | Real photos from the Grand Egyptian Museum: period, type, and not in the Met catalog |

`val_multiview.csv` (869 + 200) and `val_visitor.csv` are the same thing from the val split.

**Rules**
- Choose the encoder and the threshold on **val**. Test and the real photos are only for the final numbers.
- The index may only contain the photos of `index_photos.csv`. The queries, and all photos of the objects that
  are "not in catalog", are left out of it, and so are extra photos that show the same picture as a query.

## Score a search

```python
from evaluate import best_threshold, report, run   # inside eval/

val = run(search, "eval/val_multiview.csv")         # search(image, k) -> [{"object_id", "similarity"}, ...]
test = run(search, "eval/test_multiview.csv")
report({"test": test}, best_threshold(val, by="margin"), by="margin")
```

- `same_label@1`: the first answer has the same title, period and medium as the right object.
- `auroc`: how well the similarity, or the margin (first answer minus second), separates objects of the catalog from
  the others. 1 is perfect, 0.5 is a guess.
- `found`, `rejected`: with the threshold, the share of catalog objects that are accepted, and of the others that are not.

For period, material and type. `predictions.csv` needs `object_id, period, material, type` for the first command, and
`image, period, type` for the second, with an optional `match`: the object_id that the search found, or empty.

```
python eval/evaluate_attributes.py predictions.csv        # Met test objects, balanced accuracy
python experiments/gem_test.py score predictions.csv      # real photos, macro F1
```

## First numbers

Plain DINOv2-small, no object cropper (`baseline.py`). Every later version should beat this. 95% margin: about 3 points.

| Test photos | Recall@1 | Recall@5 | Same label@1 | AUROC |
| --- | --: | --: | --: | --: |
| Clean, other view | 50.8% | 61.8% | 70.8% | 0.64 |
| Angle | 48.5% | 60.8% | 67.8% | 0.62 |
| Glare | 47.5% | 60.0% | 66.0% | 0.61 |
| Crop | 47.3% | 59.4% | 66.4% | 0.65 |
| Blur | 39.1% | 54.2% | 58.1% | 0.56 |
| Museum hall behind | 31.0% | 41.6% | 44.4% | 0.57 |
| All together | 13.6% | 23.0% | 21.4% | 0.55 |

Two changes were measured on the way:

| | Before | After |
| --- | --: | --: |
| **More photos**, up to 5 per object: Recall@1, clean | 45.9% | 50.8% |
| the same, museum hall behind | 26.0% | 31.0% |
| the same, only the objects that got new photos | 45.6% | 55.4% |
| **Margin instead of similarity** for "not in catalog": catalog objects accepted, museum hall behind | 1% | 33% |
| the same, other objects rejected | 100% | 75% |

| Balanced accuracy, main photos of the test objects | |
| --- | --: |
| Type | 89.1% |
| Material | 78.3% |
| Period | 63.0% |

On the real photos: type macro F1 0.69 (84 objects), period 0.19 (49 objects).

**What they say**
- The background hurts most: Recall@1 goes from 51% to 31%. The object cropper is the first thing to add.
- Scarabs (6%) and shabtis (7%) are almost never found from their second photo, which often shows the back or the
  side. More photos did not help them: hundreds of them look the same from there. Statues reach 79%, vessels 76%.
- "Not in catalog" is still weak (AUROC 0.64). The margin does not separate better than the similarity, but the same
  threshold also works on photos with a background, where the similarity rejected everything. With it, 78% of the
  real photos are rejected.
- 87 of the 200 "not in catalog" objects have a twin in the index with the same title, period and medium.

`baseline/hard_cases.jpg` and `.csv` show 20 confident mistakes with the reason for each.

## Limits

- The visitor-like photos are made by a program. The real photos are the better check, but there are few of them,
  and none is Late Period or Third Intermediate.
- The time per photo is not measured yet: the features of the baseline were made in batches.
