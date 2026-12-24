"""
Museum Lens: download the Met Egyptian Art catalog (department 10).  v2

v2 changes:
  - Slower and steady (the Met blocks bursts even under its stated 80 req/s).
  - On 403 / 429 the whole downloader pauses for a minute instead of retrying fast.
  - Only fetches objects that have images (search with hasImages=true), about half the work.
  - Prints a status-code summary so problems are visible.
  - Resumes from the cache in raw/ and images/ if stopped.
"""
import argparse, json, time, threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

API = "https://collectionapi.metmuseum.org/public/collection"
DEPT_EGYPTIAN = 10
MAX_SIDE = 512        # resize images to this longest side
MAX_EXTRA = 1         # extra views per object (for the Multi-view test set)
API_RPS = 4           # requests / second to the collection API
IMG_RPS = 8           # requests / second to the image server
WORKERS = 4
COOLDOWN = 60         # seconds to pause everything after a 403 / 429

session = requests.Session()
session.headers["User-Agent"] = "MuseumLens-student-project (educational, Kaggle)"
codes = Counter()

class Limiter:
    def __init__(self, rps):
        self.gap, self.last, self.lock = 1.0 / rps, 0.0, threading.Lock()
    def wait(self):
        with self.lock:
            d = self.last + self.gap - time.time()
            if d > 0:
                time.sleep(d)
            self.last = time.time()

api_lim, img_lim = Limiter(API_RPS), Limiter(IMG_RPS)
pause_lock = threading.Lock()
pause_until = [0.0]

def get(url, limiter, as_json=True, tries=5):
    for i in range(tries):
        d = pause_until[0] - time.time()
        if d > 0:
            time.sleep(d)
        limiter.wait()
        try:
            r = session.get(url, timeout=30)
            codes[r.status_code] += 1
            if r.status_code == 200:
                return r.json() if as_json else r.content
            if r.status_code == 404:
                return None
            if r.status_code in (403, 429):
                with pause_lock:
                    pause_until[0] = max(pause_until[0], time.time() + COOLDOWN)
                continue
        except requests.RequestException:
            codes["net_error"] += 1
        time.sleep(2 ** i)
    return None

SEARCH_CAP = 10000   # the search stops returning results after 10,000

def search_page(extra):
    """All IDs for one search query, paged. Returns (ids, total)."""
    ids, offset, total = [], 0, None
    while True:
        url = (f"{API}/v1.1/search?departmentId={DEPT_EGYPTIAN}&hasImages=true&q=*"
               f"{extra}&offset={offset}&limit=1000")
        res = get(url, api_lim)
        if not res:
            break
        total = res.get("total") or 0
        batch = res.get("objectIDs") or []
        if not batch:
            break
        ids.extend(batch)
        offset += len(batch)
        if offset >= total:
            break
    return ids, (total or 0)

def search_range(lo, hi, depth=0):
    """IDs dated between lo and hi. Splits the range while it has more than
    SEARCH_CAP results, so the cap never cuts anything off."""
    ids, total = search_page(f"&dateBegin={lo}&dateEnd={hi}")
    if total <= SEARCH_CAP or hi - lo <= 1 or depth > 20:
        return ids
    mid = (lo + hi) // 2
    return search_range(lo, mid, depth + 1) + search_range(mid + 1, hi, depth + 1)

def ids_with_images():
    """Object IDs in Egyptian Art that have images."""
    ids, total = search_page("")
    print(f"search total with images: {total}")
    if total > len(ids):                       # hit the 10,000 cap: split by date
        print("search is capped, splitting by date range...")
        ids = ids + search_range(-400000, 2100)
    return list(dict.fromkeys(ids))

def web_large(url):
    return url.replace("/original/", "/web-large/")

def save_image(url, path):
    if path.exists():
        return True
    data = get(url, img_lim, as_json=False)
    if data is None and "/web-large/" in url:
        data = get(url.replace("/web-large/", "/original/"), img_lim, as_json=False)
    if data is None:
        return False
    try:
        img = Image.open(BytesIO(data)).convert("RGB")
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        img.save(path, "JPEG", quality=90)
        return True
    except Exception:
        return False

def main(out):
    out = Path(out)
    raw_dir, img_dir = out / "raw", out / "images"
    raw_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    # 1. IDs (objects with images only; falls back to the full list)
    ids_file = out / "ids_with_images.json"
    if ids_file.exists():
        ids = json.loads(ids_file.read_text())
    else:
        ids = ids_with_images()
        if len(ids) < 1000:
            print("search did not return the list, using all department IDs instead")
            ids = get(f"{API}/v1/objects?departmentIds={DEPT_EGYPTIAN}", api_lim)["objectIDs"]
        ids_file.write_text(json.dumps(ids))
    print(f"objects to fetch: {len(ids)}")

    # 2. records (cached in raw/)
    def fetch_obj(oid):
        f = raw_dir / f"{oid}.json"
        if f.exists():
            return json.loads(f.read_text())
        rec = get(f"{API}/v1/objects/{oid}", api_lim)
        if rec is not None:
            f.write_text(json.dumps(rec))
        return rec

    records, missing = [], []
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(fetch_obj, i): i for i in ids}
        bar = tqdm(as_completed(futs), total=len(futs), desc="records")
        for fu in bar:
            r = fu.result()
            (records.append(r) if r else missing.append(futs[fu]))
            bar.set_postfix(codes=dict(codes), refresh=False)
    print(f"records ok: {len(records)} | failed: {len(missing)} (run again to retry them)")

    # 3. public domain with image
    keep = [r for r in records if r.get("isPublicDomain") and r.get("primaryImageSmall")]
    print(f"public domain with image: {len(keep)}")

    # 4. images
    jobs = []
    for r in keep:
        oid = r["objectID"]
        jobs.append((r["primaryImageSmall"], img_dir / f"{oid}.jpg"))
        for k, u in enumerate((r.get("additionalImages") or [])[:MAX_EXTRA], start=1):
            jobs.append((web_large(u), img_dir / f"{oid}_{k}.jpg"))

    ok = set()
    codes.clear()
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(save_image, u, p): p for u, p in jobs}
        bar = tqdm(as_completed(futs), total=len(futs), desc="images")
        for fu in bar:
            if fu.result():
                ok.add(futs[fu].name)
            bar.set_postfix(codes=dict(codes), refresh=False)

    # 5. catalog table
    rows = []
    for r in keep:
        oid = r["objectID"]
        if f"{oid}.jpg" not in ok:
            continue
        extras = [f"{oid}_{k}.jpg" for k in range(1, MAX_EXTRA + 1) if f"{oid}_{k}.jpg" in ok]
        rows.append({
            "object_id": oid, "title": r.get("title"), "objectName": r.get("objectName"),
            "period": r.get("period"), "dynasty": r.get("dynasty"), "medium": r.get("medium"),
            "culture": r.get("culture"), "objectDate": r.get("objectDate"),
            "objectURL": r.get("objectURL"), "image": f"{oid}.jpg",
            "extra_images": extras, "n_images": 1 + len(extras),
        })
    df = pd.DataFrame(rows)
    df.to_parquet(out / "catalog_raw.parquet", index=False)

    size_gb = sum(p.stat().st_size for p in img_dir.glob("*.jpg")) / 1e9
    print("\n===== stats =====")
    print(f"objects in catalog : {len(df)}")
    print(f"with extra views   : {(df.n_images > 1).sum() if len(df) else 0}")
    print(f"total images       : {int(df.n_images.sum()) if len(df) else 0}")
    print(f"images size        : {size_gb:.2f} GB")
    print(f"saved              : {out/'catalog_raw.parquet'}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="met_egyptian")
    main(ap.parse_args().out)
