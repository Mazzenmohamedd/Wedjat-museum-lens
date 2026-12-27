# Backend

One server that puts the search and the vision models together. The frontend talks only to this server.

## Run

```
pip install -r requirements.txt
uvicorn backend.main:app
```

Then open http://127.0.0.1:8000/docs to try every endpoint. The server is ready after about 20 seconds, because it loads
the models first. Set `MODELS_DIR` to use models that are already on the disk.

On Windows use `127.0.0.1` in the frontend, not `localhost`: `localhost` adds 2 seconds to every request.

These files are not on GitHub, get them from the team Drive:

- `checkpoints/`: `siglip_all.npz`, `dinov3-base_all.npz`, `yolo.pt`, `attributes.joblib`, `catalog_umap.joblib`,
  `catalog_umap.parquet`
- `data/catalog_gem.parquet`: without it the server stops with a message, because the index has its 19 objects
- the photos: `data/images`, `data/images_gem` and `GEM.v1i.coco`

`pip install` on Windows gives a torch that uses the CPU only. For the GPU:

```
pip install "torch==2.16.0+cu132" "torchvision==0.29.2+cu132" --index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://pypi.org/simple
```

## Open it to the internet

Set `MUSEUM_LENS_KEY` before the server is reachable from outside. With a key the server:

- answers only requests that send the key in the `x-api-key` header
- accepts at most 60 `POST` requests in a minute
- hides the 19 objects of the GEM website, because their photos have no open license

Put `MODELS_DIR` and `MUSEUM_LENS_KEY` in `.env` (not in git), then:

```
uvicorn backend.main:app --env-file .env
```

In VS Code open Ports, forward port 8000 and make it public. In the secrets of the Streamlit app set
`MUSEUM_LENS_API` to the forwarded address and `MUSEUM_LENS_KEY` to the same key.

## Run it inside Streamlit, without a server

With `MUSEUM_LENS_ONNX=1` the site starts the backend by itself. The models run with ONNX Runtime on the CPU, so
`torch` is not installed. `frontend/server.py` downloads the files it needs (1.5 GB) from the GitHub release `onnx-v1`
the first time, and `index/export_onnx.py` makes the ONNX files.

```
MUSEUM_LENS_ONNX=1 streamlit run frontend/app.py
```

On Streamlit Community Cloud put `MUSEUM_LENS_ONNX = "1"` in the secrets.

- SigLIP for photos is compressed to int8, which makes it twice as fast. DINOv3 and the text model are not, because
  compressing them changed the answers

| 300 validation photos | Original | ONNX | DINOv3 also int8 |
| --- | --: | --: | --: |
| Right first answer | 95.7% | 95.7% | 88.0% |
| Same first answer as the original | | 99.3% | 89.0% |

These photos only compare the versions. The accuracy of the project is in `index/README.md`.

- memory: 1.9 GB, 1.96 GB at most. Streamlit allows 2.7 GB. A photo takes about 3 seconds on two cores
- the star of your photo on the map is the middle of its 5 nearest objects, not the exact UMAP position
- the 19 objects of the GEM website are not included, because their photos have no open license
- saved passports are lost when the app restarts

## Endpoints

| Page | Endpoint | Gives |
| --- | --- | --- |
| Identify | `POST /identify` | the five closest objects, the predicted period, material and type, the point on the map |
| Identify | `POST /explain` | the heatmap for one object, a JPEG |
| Explore | `POST /search/text` | objects for an English sentence |
| Explore | `GET /objects` | objects by `period`, `material`, `type` and `title`, in pages (`limit`, `offset`) |
| Explore | `GET /objects/{id}`, `/objects/{id}/image`, `/similar/{id}` | one object, its photo, the objects like it |
| Collection map | `GET /map` | 13,566 points with title, period, material and type |
| Timeline | `GET /timeline` | the eight periods with years, one sentence and the number of objects |
| Passport | `POST /passports` | saves a passport and returns its `passport_id` |
| Passport | `GET`, `DELETE /passports/{id}`, `GET /passports/{id}/pdf` | reads it, deletes it, exports it |
| Passport | `POST /visit/pdf` | one PDF with a page for each passport of the visit |
| All | `GET /labels`, `GET /health` | the Arabic names of the labels, the state of the server |

### Identify

`status` is `match` when the first answer is clearly ahead of the second one, otherwise `not_sure`. Write "closest match",
never "this is": on visitor photos 83% of the sure answers are right, and 23% of the objects that are not in the catalog
also get `match`. The painted pair in the demo is one of them. There is no `not_in_catalog`, because the search cannot
tell (AUROC 0.62).

- `match`: show the first of `top_k`. `alike` is the number of objects with the same title, period and medium.
- `not_sure`: show `shared_type` if there is one, and all of `top_k` as "maybe one of these".
- `predicted` comes from the photo, not from the object that was found. When `sure` is false write "maybe". The period is
  the weak one.

### Heatmap

`/explain` compares the patches of the two photos with DINOv3. `show=catalog` (the default) colors the museum photo, and
is the version that was measured: 79% of the hottest part is on the object. `show=visitor` colors the photo of the
visitor. It was only looked at on five photos, and it also colors the background around the object.

It is a second request, so the answer appears first and the heatmap follows. Call it again when the visitor picks another
object of the five.

### Collection map

`/map` gives columns, ready for `pandas.DataFrame(...)` and plotly. Color by `period`, `material` or `type`. Put the
visitor on it with `map_point` of `/identify`. Near means similar, but the axes and long distances have no meaning.

### Timeline

Draw `/timeline`, then call `/objects?period=New Kingdom` when a period is chosen. Years before Christ are negative. They
are rounded years for drawing (`timeline.yaml`), each object has its own `date`. `without_period` counts the 2,171
objects that belong to no single period, such as the intermediate periods or "Late Period–Ptolemaic".

### Passport

Send `object_id`, and if you have them `recognition` (`status`, `similarity` and `predicted` from `/identify`) and
`photo_b64`. The server keeps one JSON file per passport in `saved/`, which is not on GitHub. The photo is made smaller
and loses its hidden data, such as the location.

There are no accounts: whoever has the `passport_id` can read and delete the passport, so the frontend keeps the ids of
the visit. Photos sent to `/identify` are not saved.

## Demo

`/demo/index.json` lists five photos with their answer and heatmap already computed, for the presentation or for
building the pages without waiting for the models. `hippo` is a photo that is also in the index, so its match is certain.
The other four are photos from the Grand Egyptian Museum of objects that are **not** in the catalog, and `senusret_i_head`
gets a wrong type. The authors and licenses are in the same file (CC BY-SA photos were made smaller), show them with the photos.

Rebuild it with `python -m backend.build_demo`. It needs the photos of `gem_test/images`.

## Speed

Middle of 9 requests, one at a time, on an RTX 4060 laptop:

| | GPU |
| --- | --: |
| `/identify` | 0.24 s |
| `/explain` | 0.27 s |
| `/search/text` | 0.05 s |
| `/map` | 0.22 s (0.36 MB) |
| the others | below 0.04 s |

On the CPU the photo takes about 2.5 s and the heatmap 1.7 s. The models answer one request at a time.

## Tests

`python -m pytest backend/tests` runs every endpoint with the real models and files, in about a minute.

## Before putting it on the internet

- The 19 objects of `catalog_gem.parquet` use photos of the GEM website, which have no open license. Remove them first.
- There are no accounts and no limit on the number of requests.
