# Museum Lens: vision

What the app says about a photo besides the search: the period, material and type, a heatmap that shows which parts look
alike, and a place on the map of the catalog.

## Run

From the repo root. It needs `pip install -r requirements.txt`, the data (`data/README.md`), and `siglip_all.npz`,
`dinov3-base_all.npz` and `yolo.pt` in `checkpoints/` (`index/README.md`). Training the classifiers also needs the photos
of `eval/make_visitor_set.py`.

```
python -m vision.attributes train                     # checkpoints/attributes.joblib
python -m vision.build_umap train                     # checkpoints/catalog_umap.joblib and .parquet
python -m vision.attributes predict photo.jpg
python -m vision.explain photo.jpg 544118 --out heatmap.jpg
python -m vision.build_umap predict photo.jpg
python -m vision.final_test                           # vision/final_test.csv
python -m vision.crop_examples                        # vision/crop_examples.jpg
```

## Use

```python
import vision

embedding = vision.embed_image(image)
vision.predict_attributes(embedding)       # {"period": {"label", "confidence", "sure", "probabilities"}, ...}
vision.project_embedding(embedding)        # {"x", "y"} on the map of catalog_umap.parquet
vision.explain_object(image, object_id)    # the catalog photo with the heatmap, a PIL image
```

Show a label only when `sure` is true. Otherwise say "not sure".

## Period, material and type

One logistic regression per label, on the vectors of the search index (SigLIP + DINOv3, full photo + crop). It learns from
the train objects only. `Other` is not a class.

Balanced accuracy on the test objects:

| | Baseline, clean | Clean | Visitor photos | Visitor photos, not in the catalog |
| --- | --: | --: | --: | --: |
| Type | 89.1% | 91.5% | 79.7% | 78.1% |
| Material | 78.3% | 86.4% | 75.4% | 76.1% |
| Period | 63.0% | 70.6% | 57.7% | 57.1% |

The thresholds of `sure` were chosen on the visitor photos of val: 80% of the sure answers should be right, and a label for
an object whose true label is `Other` counts as wrong. On the visitor photos of test:

| | Threshold | Sure | Right when sure | Right when sure, `Other` counts as wrong |
| --- | --: | --: | --: | --: |
| Type | 0.62 | 64% | 95% | 81% |
| Material | 0.57 | 84% | 84% | 80% |
| Period | 0.85 | 21% | 88% | 81% |

On the real museum photos (`gem_test`), compared with the labels that are not `Other`:

| | Photos | Right | Sure | Right when sure |
| --- | --: | --: | --: | --: |
| Type | 106 | 87% | 76% | 98% |
| Period | 72 | 42% | 13% | 64% |

- **The period is weak on real photos.** Few of them are sure, so 64% is a handful of photos. Show it as "probably".
- With all distortions together, a sure period is right only 38% of the time.

## Heatmap

Both photos are cropped to the object, and each patch of the catalog photo gets the similarity of its closest patch in the
visitor's photo (DINOv3). Red is most similar. The colors compare the parts of one photo: they are not a score.

It explains the DINOv3 half of the search, not SigLIP. Four versions on 54 visitor photos of val with a museum hall behind:

| | Hottest 10% that is on the object |
| --- | --: |
| DINOv2, full photos | 43% |
| DINOv3, full photos | 75% |
| DINOv2, cropped | 71% |
| **DINOv3, cropped** | 79% |

Hiding the hottest fifth of the object lowers the DINOv3 similarity by 0.080, hiding the coldest fifth by 0.028.

## Map

One point per object (13,566), from its main photo: PCA to 50 dimensions, then UMAP. The file has the three labels for the
colors. On average 76% of the 10 neighbours of a point have the same type, and 63% for a visitor's photo placed on the map
(200 photos of val, angle and museum hall).

## Cropper

The search and this folder use the YOLO of `index/cropper.py`. OWLv2 was tried again on 300 visitor photos of val: the
right object came first in 36.7%, and in 39.7% with YOLO. It found no object in 32% of the photos.

`crop_examples.jpg`: photo above, crop below. The first two rows work. The last two are failures: two heads in one crop, one
statue of three, and three photos where nothing is found, so the whole photo is used. They were picked by hand.

Museum photos from Wikimedia Commons: red royal head by Amr F.Nagy and two royal heads by دنيا (public domain); painted
pair, carved stela, grain grinders and servant figurines by Alena Belova for Exhibo
([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)), cropped and resized. The others are Met Open Access (CC0)
objects on a blurred background made from `gem_test` photos.
