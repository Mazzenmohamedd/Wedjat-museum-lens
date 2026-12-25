"""DINOv2 features of the main photo of every object. Runs on CPU or GPU, needs torch and transformers.

    python experiments/embed.py features.npz [--gray] [--model facebook/dinov2-small] [--limit N]
    python experiments/embed.py features.npz --photos eval/index_photos.csv eval/test_multiview.csv

With --photos: the photos in the first column of these files. The output then has "path" instead of "object_id".
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from transformers import Dinov2Model

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


class Photos(torch.utils.data.Dataset):
    def __init__(self, paths, gray):
        self.paths, self.gray = paths, gray

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(ROOT / self.paths[i]).convert("RGB")
        if self.gray:
            im = im.convert("L").convert("RGB")
        im = ImageOps.pad(im, (224, 224), Image.Resampling.BICUBIC, color=(128, 128, 128))  # keep the whole object
        x = (np.asarray(im) / 255 - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1).astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--gray", action="store_true")
    ap.add_argument("--model", default="facebook/dinov2-small")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--photos", nargs="+", help="csv files with the photo paths in the first column")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.photos:
        paths = pd.concat([pd.read_csv(file).iloc[:, 0] for file in args.photos])
        keys = {"path": paths[:args.limit].to_numpy(str)}
    else:
        df = pd.read_parquet(DATA / "catalog.parquet", columns=["object_id", "image"])[:args.limit]
        paths = "data/images/" + df.image
        keys = {"object_id": df.object_id.to_numpy()}
    paths = paths[:args.limit].tolist()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Dinov2Model.from_pretrained(args.model).eval().to(device)
    out, start = [], time.time()
    with torch.inference_mode():
        for n, batch in enumerate(torch.utils.data.DataLoader(Photos(paths, args.gray), 32), 1):
            out.append(model(batch.to(device)).pooler_output.float().cpu().numpy())      # CLS token
            if n % 20 == 0:
                print(f"{n * 32}/{len(paths)}  {n * 32 / (time.time() - start):.0f} images/s", flush=True)
    np.savez(args.out, **keys, x=np.concatenate(out))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
