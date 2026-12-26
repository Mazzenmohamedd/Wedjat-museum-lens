import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from download_met_egyptian import WORKERS, codes, save_image, web_large

DATA = Path(__file__).resolve().parent
OUT = DATA / "images_more"
MAX_PHOTOS = 5


def missing_photos(df):
    photos = []
    for object_id, extras in zip(df.object_id, df.extra_images):
        record = json.loads((DATA / "raw" / f"{object_id}.json").read_text(encoding="utf-8"))
        urls = (record.get("additionalImages") or [])[:MAX_PHOTOS - 1]
        for number, url in enumerate(urls, start=1):
            name = f"{object_id}_{number}.jpg"
            if name not in extras:
                photos.append((object_id, web_large(url), name))
    return photos


def main():
    OUT.mkdir(exist_ok=True)
    photos = missing_photos(pd.read_parquet(DATA / "catalog.parquet"))
    with ThreadPoolExecutor(WORKERS) as pool:
        saved = list(tqdm(pool.map(lambda p: save_image(p[1], OUT / p[2]), photos), total=len(photos)))
    rows = [("data/images_more/" + name, object_id)
            for (object_id, _, name), ok in zip(photos, saved) if ok]
    pd.DataFrame(rows, columns=["path", "object_id"]).to_csv(DATA / "more_photos.csv", index=False)
    print(f"{len(rows)} of {len(photos)} photos, answers of the server: {dict(codes)}")
    if len(rows) < len(photos):
        print("run it again to retry the missing ones")


if __name__ == "__main__":
    main()
