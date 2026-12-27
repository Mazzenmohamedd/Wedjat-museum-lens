# Museum Lens (Wedjat): find the story of an ancient Egyptian object from one photo

**Take a photo of an ancient Egyptian object. Museum Lens finds the closest object among 13,566, shows its period, material and type, and says so when it is not sure.**

The photo is compared with 31,689 photos from the Metropolitan Museum of Art and the Grand Egyptian Museum. YOLO11n finds the object, SigLIP and DINOv3 turn the photo into numbers, and the closest numbers win. A FastAPI backend runs the models, and a Streamlit website in English and Arabic shows the answer, a 3D view, a heatmap, a map of the collection, a timeline and a PDF passport of the visit.

**Try it online: [wedjat-museum-lens.streamlit.app](https://wedjat-museum-lens.streamlit.app)**

![The home page: "Every artifact has a story"](docs/images/home.jpg)

---

## Contents

1. [The problem](#the-problem)
2. [The idea](#the-idea)
3. [How to run it on your computer](#how-to-run-it-on-your-computer)
4. [A tour of the website](#a-tour-of-the-website)
5. [The data](#the-data)
6. [Preparing the data](#preparing-the-data)
7. [The test photos](#the-test-photos)
8. [The models](#the-models)
9. [Results](#results)
10. [When is the answer sure?](#when-is-the-answer-sure)
11. [How the system is built](#how-the-system-is-built)
12. [The online version: ONNX](#the-online-version-onnx)
13. [Project structure](#project-structure)
14. [Tests](#tests)
15. [Limitations and next steps](#limitations-and-next-steps)
16. [Licenses and credits](#licenses-and-credits)

---

## The problem

In a museum hall most objects have a short label: a name, a date and a number. A visitor who wants to know more has no words to search with, because they do not know what the object is called.

## The idea

The photo itself is the question. We **search** for the object instead of classifying it: a classifier needs many photos of every object, and most of ours have one or two. With search, a new object only needs its photos added to the index.

```mermaid
flowchart LR
    A["Visitor's photo"] --> B["YOLO11n<br/>finds the object"]
    B --> C["SigLIP + DINOv3<br/>full photo and crop<br/>3,072 numbers"]
    C --> D["Search<br/>31,689 photos"]
    D --> E{"First answer<br/>clearly ahead?"}
    E -->|"yes"| F["Closest match"]
    E -->|"no, but all five<br/>have one type"| G["Not sure:<br/>it is a scarab"]
    E -->|"no"| H["Maybe one of<br/>these five"]
```

---

## How to run it on your computer

### What you need

- **Python 3.11 or newer** ([python.org](https://www.python.org/downloads/)). On Windows, tick *Add Python to PATH* when installing.
- **Git** ([git-scm.com](https://git-scm.com/downloads)).
- About 4 GB of free disk space.
- No GPU needed. The models are downloaded, so nothing has to be trained.

### Step 1: get the code

```bash
git clone https://github.com/Mazzenmohamedd/Wedjat-museum-lens.git
cd Wedjat-museum-lens
```

### Step 2: create a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell refuses to run the script, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first. This allows scripts for the current window only.

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: install the packages

```bash
pip install -r frontend/requirements.txt
```

### Step 4: start Museum Lens

**Windows (PowerShell):**

```powershell
$env:MUSEUM_LENS_ONNX = "1"
streamlit run frontend/app.py
```

**macOS / Linux:**

```bash
MUSEUM_LENS_ONNX=1 streamlit run frontend/app.py
```

Open http://localhost:8501. The first start downloads the models and photos (1.5 GB) from the [`onnx-v1` release](https://github.com/Mazzenmohamedd/Wedjat-museum-lens/releases/tag/onnx-v1), so it takes some minutes. Press `Ctrl+C` in the terminal to stop.

### The full version, with PyTorch and a GPU

This is the version we develop and measure with. It also needs files that are not on GitHub (`checkpoints/`, `data/images`, `data/images_gem`, `data/catalog_gem.parquet`, `GEM.v1i.coco`). The team has them on Drive, and [backend/README.md](backend/README.md) lists them. Without `MUSEUM_LENS_ONNX`, use two terminals:

```bash
pip install -r requirements.txt
pip install -r frontend/requirements.txt

uvicorn backend.main:app            # terminal 1: the API, docs at http://127.0.0.1:8000/docs
streamlit run frontend/app.py       # terminal 2: the website
```

### Troubleshooting

| Problem | Fix |
|---|---|
| *The backend is not reachable* | Full version: start `uvicorn backend.main:app` in another terminal, then refresh the page |
| *The backend did not start* | Read the error in the terminal (online: *Manage app*, then *Reboot*) |
| `Address already in use` | Another copy is still running: close it, or stop it with `Ctrl+C` |
| `ModuleNotFoundError` | The virtual environment is not active (step 2), or the packages are not installed (step 3) |
| The GPU is not used | On Windows `pip` installs a CPU version of torch. The GPU command is in [backend/README.md](backend/README.md) |

---

## A tour of the website

Seven pages, with a button that switches between English and Arabic.

### Identify: the photo gets an answer

![A blue faience hippopotamus: "Closest match", with its period, material and type and a 3D view](docs/images/identify.jpg)

Upload a photo or use the camera. First comes an honest message, *closest match* or *not sure*, then the object with its period, material, type and museum page. The **3D view** is a relief made from one photo with three.js. It is approximate, and the page says so.

Three tabs give more:

- **Heatmap:** which parts of the museum photo look like yours. Red is the most alike. It is not a score.
- **AI reading of your photo:** the period, material and type predicted from the photo itself, with *maybe* when the model is not sure.
- **Similar:** other objects that look like this one.

![Your photo of a carved stela, and the museum photo colored by the parts that look alike](docs/images/heatmap.jpg)

### Explore: search with words

![Twelve cat statues found with the words "bronze cat statue"](docs/images/explore.jpg)

Describe an object in English, or filter by period, material and type.

### Map: the whole collection

![Every object as a point, colored by type](docs/images/map.jpg)

Objects that look alike are close to each other. After an identification, a star shows where your photo falls. The axes have no meaning.

### Timeline

![Objects of the Predynastic period, 4400 BC to 3100 BC](docs/images/timeline.jpg)

Eight periods, from 4400 BC to Roman times, with the objects of each.

### Passport

![A passport with one saved object](docs/images/passport.jpg)

Save the objects you met, and download one of them or the whole visit as a PDF.

### Results

Our test scores, including the weak ones.

---

## The data

| Source | Objects | Used for | License |
|---|---:|---|---|
| [The Met](https://metmuseum.github.io/), Egyptian Art | 13,495 | Training, tests and search | CC0 |
| Grand Egyptian Museum, [video frames](https://universe.roboflow.com/gem-v1ist/gem-pmd0b) | 52 | Search and its tests | MIT |
| Grand Egyptian Museum, website | 19 | Search on our own computers only, never online | No open license |

The Met gave 14,264 records. 13,506 are public domain with a photo, and 13,495 photos downloaded. Each object has at most two photos at first (22,154), and we added 8,697 more views for the index.

## Preparing the data

| Decision | What and why |
|---|---|
| **Unclear means `Other`** | The museum writes free text. Rules in `data/label_map.yaml` turn it into classes, and never guess |
| **More detailed classes** | Many clear objects were hidden in `Other`. New classes cut it from 46% to 22% for the type, and from 39% to 6% for the material |
| **Split by object, 70 / 15 / 15** | 9,447 objects to train, 2,024 to validate, 2,024 to test. All photos of an object stay in one part |
| **Twins stay together** | 981 objects share a photo with another object. Each group stays in one part |

Details: [data/README.md](data/README.md).

## The test photos

The exam was made before the models were chosen.

| Test set | Photos | The question |
|---|---:|---|
| Another view | 880 | Does the search find the object from its second photo? |
| Simulated visitor photos | 6,480 | The same, with angle, blur, glare, a cut-off object, a museum hall behind, and all together |
| Not in the catalog | 200 | The object was removed from the index. Is the search still "sure"? |
| Real photos | 120 | Photos from the Grand Egyptian Museum, labeled by hand |

Models and limits are chosen on **validation** photos only. Details: [eval/README.md](eval/README.md).

## The models

| Model | Its job | Trained by us |
|---|---|---|
| **YOLO11n** | Finds the object and cuts it out | Yes: 10 epochs on objects pasted on museum halls, and GEM video frames |
| **SigLIP base** | Photo or English sentence to 768 numbers | No |
| **DINOv3 ViT-B** | Photo to 768 numbers, and the heatmap | No |
| **Logistic regression** (3) | Period, material and type from the same numbers | Yes |
| **PCA + UMAP** | The map of the collection | Fitted on the catalog |

Each encoder reads the full photo and the crop: 2 × 2 × 768 = 3,072 numbers. We compared seven options on 5,214 simulated visitor photos of validation. The exact object is the first answer in:

| Encoder | Full photo only | Full photo + crop |
|---|---:|---:|
| CLIP | 30.2% | 34.4% |
| SigLIP 2 | 31.0% | 34.5% |
| SigLIP | 32.5% | 36.5% |
| DINOv2 | 37.1% | 40.0% |
| SigLIP + DINOv2 | 39.6% | 41.4% |
| DINOv3 | 39.7% | 42.9% |
| **SigLIP + DINOv3** | 41.5% | **44.2%** |

- **The crop helps every encoder.** The full photo is kept too, for when YOLO finds nothing.
- **SigLIP adds about one point** to DINOv3, and it also gives the search with words.

Details: [index/README.md](index/README.md) and [vision/README.md](vision/README.md).

---

## Results

Two different questions, so **two separate numbers**. Both are measured on 5,280 simulated visitor photos of test objects:

| Question | Right |
|---|---:|
| **Which object is it?** The first answer is exactly this object | **47.8%** |
| **What type is it?** The first answer has the right type, such as scarab or vessel | **90.9%** |

### Which object is it?

| Photos | First version | Final: exactly this object | Final: this object or a copy | Final: same, in the first five |
|---|---:|---:|---:|---:|
| Simulated visitor photos | | **47.8%** | 66.0% | 77.0% |
| Clean | 50.8% | 55.9% | 74.0% | 83.5% |
| Museum hall behind | 31.0% | 49.9% | 68.3% | 78.9% |
| Blur | 39.1% | 48.2% | 67.4% | 78.9% |
| All problems together | 13.6% | 25.0% | 40.0% | 56.6% |

The first version is DINOv2-small without a cropper. A copy is an object with the same title, period and medium: ancient workshops made sets, and 266 objects are the same "Worker Shabti of Nauny".

### Period, material and type from the photo

Balanced accuracy on test objects, where every class counts the same:

| | Clean photos | Simulated visitor photos | Right when it says sure |
|---|---:|---:|---:|
| Type | 91.5% | 79.7% | 95% |
| Material | 86.4% | 75.4% | 84% |
| Period | 70.6% | 57.7% | 88%, but sure in only 21% |

**The period is the weak one:** on real museum photos only 42% of 72 are right (type: 87% of 106).

### Where it fails

| Validation photos | Exact object | Object or a copy | Why |
|---|---:|---:|---|
| Shabti | 9% | 91% | They were made in sets of copies |
| Scarab | 2% | 13% | The test photo shows the back, the index has the base |
| All objects | 44% | 62% | |

## When is the answer sure?

The similarity alone does not say if an answer is right. The gap between the first and the second answer does it better. With a gap of 0.033 or more the site shows one object. For 100 simulated visitor photos of objects from the catalog:

| The site says | Photos | Right (a copy counts) |
|---|---:|---:|
| Closest match | 50 | 46 |
| Not sure, but all five have the same type | 25 | 24 |
| Not sure, maybe one of these five | 25 | no single answer |

It **cannot** tell that an object is missing from the catalog: 25% of such photos still get "closest match". This is why the site never writes "this is".

---

## How the system is built

```mermaid
flowchart TB
    U["Visitor"] <--> F["Website, Streamlit<br/>frontend/"]
    F <-->|"HTTP / JSON"| B["API, FastAPI<br/>backend/main.py"]
    B --> P["pipeline.py<br/>one photo at a time"]
    P --> C["index/cropper.py<br/>YOLO11n"]
    P --> S["index/search.py<br/>SigLIP + DINOv3"]
    P --> A["vision/<br/>labels, heatmap, map"]
    S --> I[("Index<br/>31,689 photos")]
    B --> K["catalog.py<br/>objects, timeline"]
    B --> J["passport.py<br/>saved visits, PDF"]
```

| Request | Gives |
|---|---|
| `POST /identify` | The five closest objects, sure or not, the predicted labels, the point on the map |
| `POST /explain` | The heatmap for one object |
| `POST /search/text` | Objects for an English sentence |
| `GET /objects`, `/objects/{id}`, `/similar/{id}` | The catalog |
| `GET /map`, `/timeline` | The map and the eight periods |
| `POST /passports`, `GET /passports/{id}/pdf`, `POST /visit/pdf` | Saves the visit and exports it |

- On an RTX 4060 laptop, identifying a photo takes 0.24 s and the heatmap 0.27 s.
- A photo sent to Identify is not saved. A photo in a passport loses its hidden data, such as the location.
- A bad file gets a clear message (422, or 413 above 15 MB) instead of a crash.
- With `MUSEUM_LENS_KEY` set, the server refuses strangers and more than 60 uploads a minute.

## The online version: ONNX

The free Streamlit server has no GPU and 2.7 GB of memory. So the same models run with ONNX Runtime on the CPU, and the backend starts inside the Streamlit app.

| | Our laptop | Online |
|---|---|---|
| Models run with | PyTorch on the GPU | ONNX Runtime on the CPU |
| One photo | 0.24 s | About 3 s, measured on two CPU cores |
| Memory | | About 1.9 GB |

- The SigLIP photo model is compressed to int8. Compressing DINOv3 changed the answers, so it stays full.
- On 300 validation photos the first answer is the same as with PyTorch in 99.3%. This compares the two versions. It is not the accuracy of the project.
- Saved passports are lost when the app restarts, and the app sleeps after 12 hours without visitors.

To deploy your own copy on Streamlit Community Cloud: choose `frontend/app.py` as the main file and put `MUSEUM_LENS_ONNX = "1"` in the secrets.

## Project structure

```
data/         catalog, label rules, split, download and checks
eval/         test sets, simulated visitor photos, scores
index/        cropper, encoders, search, threshold, ONNX export
vision/       period, material and type, heatmap, map
backend/      FastAPI server, PDF passport, demo photos, tests
frontend/     Streamlit website
experiments/  label comparison and real museum photos
docs/images/  the pictures of this page
```

The project has six parts, one for each member. Each folder has its own README with the details:

| Role | Folder |
|---|---|
| Data Engineer | [data/](data/README.md) |
| Test and Evaluation Engineer | [eval/](eval/README.md) |
| Retrieval Engineer | [index/](index/README.md) |
| Vision Engineer | [vision/](vision/README.md) |
| Backend Engineer | [backend/](backend/README.md) |
| Frontend Engineer | `frontend/` |

## Tests

```bash
python -m pytest backend/tests
```

24 tests run the endpoints with the real models and files, including wrong inputs, the key, and that the GEM website objects stay hidden online. They need the files of the full version.

## Limitations and next steps

- It finds the exact object in about half of the simulated visitor photos, and it cannot tell that an object is missing from the catalog.
- The visitor photos are made by a program. There are only 120 real ones.
- Only 71 objects are from the Grand Egyptian Museum, and 52 of them are online.
- The search with words works in English. Arabic reached only 35%, English 71%.

Next: photograph objects from every side, test on more real visitor photos, fine-tune the encoder on several views of each object, add GEM objects with a license, and translate Arabic sentences before the search.

## Licenses and credits

- Met photos and texts: [CC0](https://creativecommons.org/publicdomain/zero/1.0/).
- DINOv3: its own [license](https://ai.meta.com/resources/models-and-libraries/dinov3-license). YOLO11 (Ultralytics): AGPL-3.0.
- Museum photos in the screenshots, all [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) and resized: painted pair by Alena Belova for Exhibo, head of a king by Habib M'henni, stela of Netjeraperef by Udimu.
