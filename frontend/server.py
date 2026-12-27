import os
import sys
import time
import zipfile
from pathlib import Path
from threading import Thread

import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "https://github.com/Mazzenmohamedd/Wedjat-museum-lens/releases/download/onnx-v1"
FILES = ["photos.zip", "siglip_all.npz", "dinov3-base_all.npz", "attributes.joblib", "catalog_umap.parquet",
         "onnx/yolo.onnx", "onnx/siglip_photo.onnx", "onnx/siglip_text.onnx", "onnx/dinov3.onnx",
         "onnx/tokenizer.json", "onnx/DINOV3_LICENSE.md"]
PORT = 8600
ADDRESS = f"http://127.0.0.1:{PORT}"
RUNS_HERE = bool(os.environ.get("MUSEUM_LENS_ONNX"))


def download(name):
    path = ROOT / "checkpoints" / name
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    with requests.get(f"{RELEASE}/{path.name}", stream=True, timeout=60) as response:
        response.raise_for_status()
        with partial.open("wb") as file:
            for chunk in response.iter_content(1 << 20):
                file.write(chunk)
    if name.endswith(".zip"):
        with zipfile.ZipFile(partial) as archive:
            archive.extractall(ROOT)
    partial.replace(path)


@st.cache_resource(show_spinner="Opening the museum. The first visit takes a few minutes.")
def start():
    for name in FILES:
        download(name)
    sys.path.append(str(ROOT))
    import uvicorn
    server = uvicorn.Server(uvicorn.Config("backend.main:app", port=PORT))
    thread = Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        if not thread.is_alive():
            raise RuntimeError("The backend did not start, see the logs")
        time.sleep(0.5)
