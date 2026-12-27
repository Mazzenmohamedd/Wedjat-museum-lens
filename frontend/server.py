import os
import socket
import sys
import time
import zipfile
from pathlib import Path
from threading import Thread, enumerate as running_threads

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


def is_open():
    with socket.socket() as connection:
        connection.settimeout(1)
        return connection.connect_ex(("127.0.0.1", PORT)) == 0


def run_backend():
    import uvicorn
    uvicorn.run("backend.main:app", port=PORT)


@st.cache_resource(show_spinner="Opening the museum. The first visit takes a few minutes.")
def start():
    for name in FILES:
        download(name)
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    thread = next((thread for thread in running_threads() if thread.name == "backend"), None)
    if thread is None:
        thread = Thread(target=run_backend, name="backend", daemon=True)
        thread.start()
    while not is_open():
        if not thread.is_alive():
            raise RuntimeError("The backend did not start, see the logs")
        time.sleep(0.5)
