# Search

A visitor's photo goes in, the five most similar objects of the catalog come out: `search.search(image)`.
Or a sentence: `search.search_text("bronze cat statue")`.
Everything uses pretrained models. Only YOLO was trained, to find the object in the photo.

1. YOLO finds the object (`cropper.py`).
2. SigLIP and DINOv3-base turn the full photo and the cropped one into vectors (`encoders.py`).
3. The catalog has the same vectors for 28,348 photos of 13,166 objects. The average similarity decides (`search.py`).

About 0.1 second per photo on an RTX 4060.

## Use

```python
from search import is_sure, search, search_text, shared_type   # inside index/

found = search(image, all_photos=True)     # [{"object_id", "similarity", "alike"}, ...], best first
is_sure(found)                             # True: show the first answer
shared_type(found)                         # not sure: "Scarab", or None for "maybe one of these five"
search_text("bronze cat statue", all_photos=True)
```

## Run

```
pip install -r requirements.txt               # torch with CUDA: the CPU is about 40 times slower
python data/add_gem_videos.py                  # the GEM objects
python index/make_yolo_data.py                 # cropper: training photos
python index/train_yolo.py                     # cropper: training, about 20 minutes
python index/build_index.py siglip             # the catalog, once per encoder
python index/build_index.py dinov3-base
python index/compare_encoders.py resnet50 clip siglip dinov2-small dinov2-base siglip+dinov2-base
python index/compare_cropper.py val
python index/compare_text.py siglip clip siglip2
python index/choose_threshold.py              # again after every change of encoder
python index/final_test.py                    # once, at the end
```

`build_index.py` makes two indexes:

| | Photos | Objects | For |
| --- | --: | --: | --- |
| `<encoder>.npz` | 28,348 | 13,166 | Measuring. The photos of the val and test sets are not in it |
| `<encoder>_all.npz` | 31,689 | 13,566 | The app: `search(image, all_photos=True)`. More sides of the objects |

Never measure with the second one: it contains the test photos, so the numbers would be false. We cannot say how
much it helps. On the real museum photos it changes almost nothing: 12 of 15 objects are found with both.

`MODELS_DIR` can point to a folder with models that are already downloaded.

## Final results on test

The encoder and the threshold were chosen on val (`final_test.py`). In brackets: 95% interval. Copies and types were
added after the first run on test, because of the mistakes on val.

**Which object is it?**

| Photos | Exactly this object | This object or a copy | The same, in the first five |
| --- | --: | --: | --: |
| Visitor, all six distortions | **47.8%** [45.1, 50.5] | **66.0%** [63.2, 68.5] | 77.0% [74.6, 79.4] |
| Clean | 55.9% [52.6, 59.1] | 74.0% | 83.5% |
| Museum hall behind | 49.9% | 68.3% | 78.9% |
| Blur | 48.2% | 67.4% | 78.9% |
| All distortions together | 25.0% | 40.0% | 56.6% |
| GEM videos | 98.5% [96.3, 100] | 98.5% | 100% |

**What type is it?** (15 types such as scarab, vessel, jewelry.) This is another question, and an easier one: never mix
these numbers with the ones above. The type of the first answer is right in 90.9% of the visitor photos.

**What the visitor sees**, for 100 visitor photos of our objects:

| Answer | Photos | Right |
| --- | --: | --: |
| Sure: one object | 50 | 46 |
| Not sure, all five have the same type: "this is a scarab" | 25 | 24 |
| Not sure: "maybe one of these five" | 25 | - |

A copy is an object with the same title, period and medium (see "Weak classes"). Counting copies did not
make the search better at telling them apart: the column "Exactly this object" is the same before and after.

- DINOv2-base without cropping finds exactly the object in 40.6% of the visitor photos (`cropper_test.csv`).
- Real photos of museum visitors (`gem_test`): 12 of 15 photos of our objects are found, and 95 of the 105 photos of
  other objects are "not sure". The 15 photos show only 6 different pieces. The type is shown for 45 photos, and is
  right for 43 of them.
- Test is a little easier than val: the older versions also score 3 points higher on it.

## Weak classes

Val, visitor photos, Recall@1:

| | Objects | Exactly this object | This object or a copy | Diagnosis: the same photo is in the index |
| --- | --: | --: | --: | --: |
| Shabti | 106 | 9% | **91%** | 82% |
| Scarab | 132 | 2% | 13% | 89% |
| Jewelry | 61 | 44% | 69% | 93% |
| All | 869 | 44% | 62% | 91% |

- **Shabtis are copies.** 266 of them are "Worker Shabti of Nauny". The answer was nearly always one of the same set,
  so `search` now counts copies as one answer and says how many there are (`alike`).
- **Scarabs are photographed from another side.** The test photo shows the back, the index has the base with the
  inscription. A plain back hardly says which base belongs to it. The last column adds the same photo without
  distortions to the index.
- **The last column is a diagnosis, not a result.** It searches for a distorted copy of a photo that is in the index.
  It says that the missing view is the main reason, and nothing about new photos of real visitors: that would need
  two separate photos of the same side. Do not report the 89% as accuracy.
- **So we show the type.** When the first answer is not sure but all five have the same type, `shared_type` returns it.
  On test it is right in 97% of the visitor photos where it is shown, and in 95% for objects that are not in the
  catalog. For scarabs, 72% of the photos now get "this is a scarab" and 11% a sure answer. "Other" is never shown.

## Results on val

Here only exactly the same object counts.

Visitor photos: the six distortions of `eval/make_visitor_set.py` together (5,214 photos of 869 objects).

| | Recall@1, no crop | Recall@1, full + crop | Recall@5, no crop | Recall@5, full + crop |
| --- | --: | --: | --: | --: |
| CLIP | 30.2% | 34.4% | 42.4% | 46.7% |
| SigLIP | 32.5% | 36.5% | 44.0% | 47.5% |
| DINOv2-base | 37.1% | 40.0% | 48.4% | 49.9% |
| SigLIP 2 | 31.0% | 34.5% | 41.8% | 44.8% |
| DINOv3-base | 39.7% | 42.9% | 51.6% | 53.8% |
| SigLIP + DINOv2-base | 39.6% | 41.4% | 50.5% | 52.1% |
| **SigLIP + DINOv3-base** | 41.5% | **44.2%** | 52.3% | **53.9%** |

All groups of photos are in `cropper_val.csv`, and ResNet50 and DINOv2-small in `comparison.csv`.

- DINOv3-base is the best single encoder on visitor photos. On clean photos CLIP is a little better.
- SigLIP adds 1.2 points of Recall@1 to DINOv3-base, and nothing to Recall@5. When all distortions come together,
  DINOv3-base alone is better: 23.6% and 21.3%.
- SigLIP 2 is weaker than SigLIP here.
- Scarabs and shabtis (27% of the objects) are the weak point: Recall@1 is 5%. The other objects reach 59%.
- Full + crop is better than the crop alone, which loses on blurred photos.
- An earlier cropper, OWLv2 without training, did not help: it often chose a statue in the background.
- `cropper_test.csv` compares only with and without cropping. Full + crop and DINOv3 were chosen on val and are not
  in it.

The numbers are a little too good in two places: YOLO was trained on photos pasted on a background in a similar way
as the visitor photos, and on the GEM objects of val. The GEM photos of the index and of the tests come from the
same videos.

## Search with words

SigLIP also understands sentences. `compare_text.py` tries 20 of them and counts the right answers among the first ten,
by the name and the medium of the object:

| | English | Arabic |
| --- | --: | --: |
| CLIP | 59% | 1% |
| **SigLIP** | 71% | 35% |
| SigLIP 2 | 76% | 45% |

SigLIP 2 is a little better, but the photo search already uses SigLIP, and a third model is not worth 5 points.
Translate Arabic sentences to English first.

- Good: things with a clear shape or material (cat, falcon, boat, mirror, gold earrings, alabaster vase).
- Bad: names that need knowledge. "Heart scarab" gives other scarabs, "funerary mask" gives heads of statues.

## When is the search sure?

`is_sure(found)` compares the first answer with the second one. When the similarity differs by 0.033 or more, show
the first answer alone. Otherwise show the type if `shared_type(found)` gives one, or all five as "maybe one of these".

`choose_threshold.py` chose the number on the visitor photos of val: 80% of the sure answers should be right. Since
copies count as one answer, 0.027 would be enough for that. We keep 0.033, because more objects that are not in the
catalog would be "sure" otherwise.

| Photos | Sure | Right when sure | Right when not sure | Not in the catalog, but sure |
| --- | --: | --: | --: | --: |
| Visitor | 46% | 83% | 36% | 23% |
| Museum hall behind | 45% | 85% | 40% | 22% |
| All distortions together | 20% | 74% | 26% | 10% |
| Clean | 58% | 85% | 37% | 29% |
| GEM | 87% | 99% | 72% | - |

"Sure" and the last but one column are about objects of the catalog. "Right when sure" also counts the photos of
objects that are not in the catalog as mistakes: 19% of the visitor photos. But in 56% of those that are "sure" the
answer is a copy of the object, so the title, period and medium are right.

It does not say "this object is not in the catalog": the margin hardly separates that (AUROC 0.62). It says whether
the first answer is right (AUROC 0.88).

## Licenses

DINOv3 has its own [license](https://ai.meta.com/resources/models-and-libraries/dinov3-license): name DINOv3 in
publications, and pass the license on with the model. YOLO11 (ultralytics) is AGPL-3.0.
