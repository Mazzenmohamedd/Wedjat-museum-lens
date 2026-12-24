"""DINOv2 features of the main photo of every object. Runs on CPU or GPU, needs torch and transformers.

    python experiments/embed.py features.npz [--gray] [--model facebook/dinov2-small] [--limit N]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from transformers import Dinov2Model

DATA = Path(__file__).resolve().parents[1] / "data"
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


class Photos(torch.utils.data.Dataset):
    def __init__(self, names, gray):
        self.names, self.gray = names, gray

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        im = Image.open(DATA / "images" / self.names[i]).convert("RGB")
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
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    df = pd.read_parquet(DATA / "catalog.parquet", columns=["object_id", "image"])[:args.limit]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Dinov2Model.from_pretrained(args.model).eval().to(device)
    out, start = [], time.time()
    with torch.inference_mode():
        for n, batch in enumerate(torch.utils.data.DataLoader(Photos(df.image.tolist(), args.gray), 32), 1):
            out.append(model(batch.to(device)).pooler_output.float().cpu().numpy())      # CLS token
            if n % 20 == 0:
                print(f"{n * 32}/{len(df)}  {n * 32 / (time.time() - start):.0f} images/s", flush=True)
    np.savez(args.out, object_id=df.object_id.to_numpy(), x=np.concatenate(out))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
