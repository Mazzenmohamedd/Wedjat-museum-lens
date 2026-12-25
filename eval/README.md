# Museum Lens: test and evaluation

The exam for the search: which photos it is tested with, and the scripts that give the marks.
First set up the data (see `data/README.md`), then from the repo root:

```
pip install -r requirements.txt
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
  are "not in catalog", are left out of it.

## Score a search

```python
from evaluate import best_threshold, report, run   # inside eval/

val = run(search, "eval/val_multiview.csv")         # search(image, k) -> [{"object_id", "similarity"}, ...]
test = run(search, "eval/test_multiview.csv")
report({"test": test}, best_threshold(val))
```

`evaluate.py` explains each number. For period, material and type:

```
python eval/evaluate_attributes.py predictions.csv        # Met test objects, balanced accuracy
python experiments/gem_test.py score predictions.csv      # real photos, macro F1
```

## First numbers

Plain DINOv2-small, no object cropper (`baseline.py`). Every later version should beat this. 95% margin: about 3 points.

| Test photos | Recall@1 | Recall@5 | Same label@1 | AUROC |
| --- | --: | --: | --: | --: |
| Clean, other view | 45.9% | 56.2% | 65.9% | 0.63 |
| Angle | 43.2% | 54.5% | 63.0% | 0.61 |
| Crop | 42.5% | 54.4% | 62.0% | 0.62 |
| Glare | 42.2% | 53.9% | 61.1% | 0.63 |
| Blur | 35.8% | 48.4% | 55.5% | 0.60 |
| Museum hall behind | 26.0% | 36.7% | 40.1% | 0.54 |
| All together | 11.4% | 21.0% | 19.7% | 0.52 |

| Balanced accuracy, main photos of the test objects | |
| --- | --: |
| Type | 89.1% |
| Material | 78.3% |
| Period | 63.0% |

On the real photos: type macro F1 0.69 (84 objects), period 0.19 (49 objects).

**What they say**
- The background hurts most: Recall@1 goes from 46% to 26%. The object cropper is the first thing to add.
- Scarabs (6%) and shabtis (5%) are almost never found from their second photo, which often shows the back or the
  side. Stelae reach 79%, vessels 71%.
- "Not in catalog" does not work yet. One similarity threshold fails, because the similarity falls with
  every distortion: with a museum hall behind, 99% of the catalog objects are rejected too. So the 90% of
  real photos that are rejected is not a success. The mask of Tutankhamun is the first answer in all 3 of its photos
  when the GEM catalog is added to the index, but the threshold rejects it.
- 87 of the 200 "not in catalog" objects have a twin in the index with the same title, period and medium.

`baseline/hard_cases.jpg` and `.csv` show 20 confident mistakes with the reason for each.

## Limits

- The visitor-like photos are made by a program. The real photos are the better check, but there are few of them,
  and none is Late Period or Third Intermediate.
- The time per photo is not measured yet: the features of the baseline were made in batches.
