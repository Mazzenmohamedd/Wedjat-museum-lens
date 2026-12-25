"""Test set of visitor photos from the Grand Egyptian Museum, labeled for Wedjat.

    pip install requests pandas scikit-learn
    python experiments/gem_test.py download               # gem_test/images/*.jpg and gem_test/labels.csv
    python experiments/gem_test.py score predictions.csv  # macro F1 for period and type

In a notebook: paste this file in one cell, then call download() or score("predictions.csv") in the next.

predictions.csv needs the columns: image, period, type
and optionally: match = the object_id that the app found, empty when it says "not in the catalog".

No object here is in the Met catalog, so match should be empty. After data/add_gem.py, a few photos
show objects of the GEM catalog: use --gem (or gem=True) and those must get the right object_id.

Do not train on these photos and do not tune a threshold on them.
Photos: Wikimedia Commons. labels.csv keeps the author and license of each one: credit them.
"""
import argparse
import csv
import html
import re
import sys
import time
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"
# Wikimedia asks for a contact link here, and limits clients that do not give one
UA = "WedjatGEMTest/1.1 (https://github.com/Mazzenmohamedd/Wedjat-museum-lens; student project)"
PAUSE = 2  # seconds between photos
LONGEST_WAIT = 90  # if Wikimedia asks for more than this, stop and say so

# Commons page id | object | period | type | where the period comes from
# "object" is the same for photos of the same piece: they share one vote in the score.
# period "" = the source does not say, so the photo is not used for the period score.
# source: commons = category or file name on Commons, known = a well-known piece recognized by eye.
PHOTOS = """
203068978|royal_head_white|Old Kingdom|Statue/Statuette|commons
180795626|pair_statue_a|Old Kingdom|Statue/Statuette|commons
180691171|standing_man_a|Old Kingdom|Statue/Statuette|commons
180794305|standing_man_b|Old Kingdom|Statue/Statuette|commons
180794406|seated_man_a|Old Kingdom|Statue/Statuette|commons
180794066|standing_man_c|Old Kingdom|Statue/Statuette|commons
180794576|standing_man_d|Old Kingdom|Statue/Statuette|commons
180794103|scribe_a|Old Kingdom|Statue/Statuette|commons
180794046|scribe_a|Old Kingdom|Statue/Statuette|commons
180819868|prince_itysen|Old Kingdom|Statue/Statuette|commons
180794468|slab_figure|Old Kingdom|Stela/Relief|commons
180190285|netjeraperef|Old Kingdom|Stela/Relief|commons
180794512|small_obelisk|Old Kingdom|Other|commons
180212977|writing_board|Old Kingdom|Other|commons
180794298|royal_head_mk|Middle Kingdom|Statue/Statuette|commons
180794706|royal_statue_mk|Middle Kingdom|Statue/Statuette|commons
180794633|senusret_i_head|Middle Kingdom|Statue/Statuette|commons
203069458|senusret_i_head|Middle Kingdom|Statue/Statuette|commons
180795613|seated_man_mk_a|Middle Kingdom|Statue/Statuette|commons
180794163|seated_man_mk_b|Middle Kingdom|Statue/Statuette|commons
180794774|man_head_mk|Middle Kingdom|Statue/Statuette|commons
189853666|amenemhat_i|Middle Kingdom|Statue/Statuette|commons
180113008|khakaura_seneb|Middle Kingdom|Statue/Statuette|commons
183532073|mentuhotep|Middle Kingdom|Statue/Statuette|commons
184896006|neferhotep|Middle Kingdom|Statue/Statuette|commons
179897208|dedumonth|Middle Kingdom|Statue/Statuette|commons
181944690|wadi_el_hudi_stela|Middle Kingdom|Stela/Relief|commons
203435621|wadi_el_hudi_stela|Middle Kingdom|Stela/Relief|commons
180940366|siese_relief|Middle Kingdom|Stela/Relief|commons
179895619|zamonth_stela|Middle Kingdom|Stela/Relief|commons
199464358|khenemet_anklet|Middle Kingdom|Jewelry|commons
199464617|khenemet_anklet|Middle Kingdom|Jewelry|commons
181043845|khenemet_anklet|Middle Kingdom|Jewelry|commons
181514173|soldier_models|Middle Kingdom|Other|commons
181944723|soldier_models|Middle Kingdom|Other|commons
181692249|offering_table|Middle Kingdom|Other|commons
180644919|hatshepsut_kneeling|New Kingdom|Statue/Statuette|commons
177719989|hatshepsut_kneeling|New Kingdom|Statue/Statuette|commons
188697090|hatshepsut_kneeling|New Kingdom|Statue/Statuette|commons
188697164|hatshepsut_kneeling|New Kingdom|Statue/Statuette|commons
180794611|akhenaten_head|New Kingdom|Statue/Statuette|commons
177169424|akhenaten_head|New Kingdom|Statue/Statuette|commons
189874633|red_royal_head|New Kingdom|Statue/Statuette|commons
182316714|red_royal_head|New Kingdom|Statue/Statuette|commons
182316797|white_crown_head|New Kingdom|Statue/Statuette|commons
188697147|two_royal_heads|New Kingdom|Statue/Statuette|commons
202757401|horemheb_ka_statues|New Kingdom|Statue/Statuette|commons
202757460|horemheb_anubis|New Kingdom|Statue/Statuette|commons
181351867|tut_guardian|New Kingdom|Statue/Statuette|commons
181351869|tut_guardian|New Kingdom|Statue/Statuette|commons
181351876|tut_cow_head|New Kingdom|Statue/Statuette|commons
180637307|tut_mask|New Kingdom|Coffin/Mummy/Mask|commons
177924011|tut_mask|New Kingdom|Coffin/Mummy/Mask|commons
177924014|tut_mask|New Kingdom|Coffin/Mummy/Mask|commons
181351861|tut_coffin|New Kingdom|Coffin/Mummy/Mask|commons
181351866|tut_coffin|New Kingdom|Coffin/Mummy/Mask|commons
177924009|tut_coffin|New Kingdom|Coffin/Mummy/Mask|commons
187587060|tut_coffin|New Kingdom|Coffin/Mummy/Mask|commons
184343579|canopic_jar|New Kingdom|Vessel|commons
177264750|akhenaten_talatat|New Kingdom|Stela/Relief|commons
181351885|tut_painted_box|New Kingdom|Other|commons
181351886|tut_painted_box|New Kingdom|Other|commons
181351890|tut_ritual_bed|New Kingdom|Other|commons
177264410|predynastic_figure|Predynastic|Statue/Statuette|commons
180393555|sabef_stela|Early Dynastic|Stela/Relief|known
202019323|early_bracelets|Early Dynastic|Jewelry|known
181514168|ptolemaic_pair|Ptolemaic/Roman|Statue/Statuette|known
130971864|ptolemaic_pair|Ptolemaic/Roman|Statue/Statuette|known
175626032|ptolemaic_pair|Ptolemaic/Roman|Statue/Statuette|known
175626034|ptolemaic_pair|Ptolemaic/Roman|Statue/Statuette|known
202019222|royal_head_white|Old Kingdom|Statue/Statuette|commons
202019338|dark_seated_statue||Statue/Statuette|
202019249|headless_seated||Statue/Statuette|
202019137|limestone_group||Statue/Statuette|
202019413|grain_grinders||Statue/Statuette|
202018973|servant_figurines||Statue/Statuette|
202018996|painted_pair||Statue/Statuette|
202018921|painted_standing_pair||Statue/Statuette|
202019103|couple_statue||Statue/Statuette|
202018932|granite_scribe||Statue/Statuette|
202019383|limestone_king||Statue/Statuette|
202019255|hathor_emblem||Statue/Statuette|
177717887|staircase_statue||Statue/Statuette|
175626079|hall_statue||Statue/Statuette|
202019332|carved_stela||Stela/Relief|
202019123|relief_blocks||Stela/Relief|
202019416|granite_stela||Stela/Relief|
202018982|inscribed_block_a||Stela/Relief|
202019375|inscribed_block_b||Stela/Relief|
202019247|limestone_stela||Stela/Relief|
202019251|relief_block||Stela/Relief|
202018943|relief_fragment_a||Stela/Relief|
202018950|slab_figure|Old Kingdom|Stela/Relief|commons
202018961|painted_slab||Stela/Relief|
202019378|painted_panel||Stela/Relief|
202019077|painted_panels||Stela/Relief|
202019191|relief_fragment_b||Stela/Relief|
202019054|official_relief||Stela/Relief|
202019117|king_deity_relief||Stela/Relief|
202019318|cartouche_relief||Stela/Relief|
202019352|two_relief_blocks||Stela/Relief|
202019204|votive_stelae||Stela/Relief|
202019170|stelae_plaques||Stela/Relief|
202019207|gold_inlay_jewelry||Jewelry|
202019312|gold_necklaces_a||Jewelry|
202019260|gold_necklaces_b||Jewelry|
202019100|broad_collar||Jewelry|
202019209|anthropoid_coffin||Coffin/Mummy/Mask|
180690613|nesptah_sarcophagus||Coffin/Mummy/Mask|
180069507|usermonth_sarcophagus||Coffin/Mummy/Mask|
187588292|tjet_coffin||Coffin/Mummy/Mask|
187588293|tjet_coffin||Coffin/Mummy/Mask|
202019234|faience_shabtis||Shabti|
202019360|stone_vessel||Vessel|
202019219|false_door_a||Other|
202019297|false_door_b||Other|
202019084|false_door_c||Other|
202019012|boat_model||Other|
202019308|soul_houses||Other|
202019107|mirrors||Other|
"""

# Commons page id -> object_id in catalog_gem.parquet (90,000,000 + GEM number)
KING, QUEEN, MASK = 90048136, 90048137, 90000008
GEM_MATCH = {
    "180637307": [MASK], "177924011": [MASK], "177924014": [MASK],
    "181514168": [KING, QUEEN], "130971864": [KING, QUEEN],  # both statues are in the photo
    "175626032": [QUEEN], "175626034": [KING],
}

FIELDS = ["image", "object", "period_label", "type_label", "period_source",
          "title", "author", "license", "license_url", "page"]


def photos():
    return [line.split("|") for line in PHOTOS.strip().splitlines()]


class SlowDown(Exception):
    """Wikimedia asked for a long break."""


def get(session, url, **kw):
    import requests
    for attempt in range(4):
        wait = 5 * 2 ** attempt
        try:
            r = session.get(url, timeout=(10, 40), **kw)
            if r.status_code == 200:
                return r
            if r.status_code not in (429, 500, 502, 503, 504):
                r.raise_for_status()
            why = f"error {r.status_code}"
            after = r.headers.get("Retry-After", "")
            wait = int(after) if after.isdigit() else wait
            if wait > LONGEST_WAIT:
                raise SlowDown(f"Wikimedia asks to wait {wait / 60:.0f} minutes")
        except (requests.ConnectionError, requests.Timeout) as e:
            why = type(e).__name__
        if attempt < 3:
            print(f"  {why}, trying again in {wait} s", flush=True)
            time.sleep(wait)
    raise RuntimeError(why)


def download(out="gem_test"):
    import requests
    session = requests.Session()
    session.headers["User-Agent"] = UA
    todo = photos()
    pages = {}
    for i in range(0, len(todo), 40):
        data = get(session, API, params={
            "action": "query", "format": "json", "formatversion": 2,
            "pageids": "|".join(p[0] for p in todo[i:i + 40]),
            "prop": "imageinfo", "iiprop": "url|mime|extmetadata", "iiurlwidth": 960,
            "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist",
        }).json()
        pages.update({str(p["pageid"]): p for p in data["query"]["pages"]})

    # Labels that you corrected by hand in labels.csv are kept
    labels, edited = Path(out) / "labels.csv", {}
    if labels.exists():
        with open(labels, newline="", encoding="utf-8-sig") as f:
            edited = {row["image"]: row for row in csv.DictReader(f)}

    images = Path(out) / "images"
    images.mkdir(parents=True, exist_ok=True)
    failed_in_a_row, stopped = 0, ""
    for i, (pid, obj, *_) in enumerate(todo, 1):
        info = (pages.get(pid, {}).get("imageinfo") or [None])[0]
        path = images / f"{obj}_{pid}.jpg"
        if path.exists() or info is None:
            continue
        try:
            content = get(session, info.get("thumburl") or info["url"]).content
        except SlowDown as e:
            stopped = str(e)
        except (RuntimeError, requests.HTTPError) as e:
            print(f"{i}/{len(todo)} skipped {path.name}: {e}", flush=True)
            failed_in_a_row += 1
            if failed_in_a_row == 3:
                stopped = "3 photos in a row failed: Wikimedia is limiting you, or the connection is down"
        else:
            failed_in_a_row = 0
            tmp = path.with_suffix(".part")
            tmp.write_bytes(content)
            tmp.replace(path)
            print(f"{i}/{len(todo)} {path.name}", flush=True)
            time.sleep(PAUSE)
        if stopped:
            break

    rows = []
    for pid, obj, period, kind, source in todo:
        page, name = pages.get(pid, {}), f"{obj}_{pid}.jpg"
        info = (page.get("imageinfo") or [None])[0]
        if info is None or not (images / name).exists():
            continue
        meta = {k: v.get("value", "") for k, v in (info.get("extmetadata") or {}).items()}
        rows.append(dict(zip(FIELDS, [
            name, obj, period, kind, source,
            re.sub(r"\.jpe?g$", "", page["title"].removeprefix("File:"), flags=re.I),
            html.unescape(re.sub(r"<[^>]+>", "", meta.get("Artist", ""))).strip(),
            meta.get("LicenseShortName", ""), meta.get("LicenseUrl", ""),
            info.get("descriptionurl", ""),
        ])))
        if name in edited:
            rows[-1].update({k: edited[name][k] for k in ("period_label", "type_label")})
    with open(labels, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} of {len(todo)} photos are in {images.resolve()}")
    if stopped:
        print(f"stopped: {stopped}.\nTry again later: it continues from where it stopped.")
    elif len(rows) < len(todo):
        print("run it again to retry the missing ones")


def score(predictions, out="gem_test", gem=False):
    import pandas as pd
    from sklearn.metrics import classification_report

    truth = pd.read_csv(Path(out) / "labels.csv", keep_default_na=False)
    pred = pd.read_csv(predictions, keep_default_na=False)
    if pred.image.duplicated().any():
        raise SystemExit("predictions.csv has the same image more than once")
    df = truth.merge(pred, on="image", how="left")
    lost = df[pred.columns.drop("image")[0]].isna().sum()
    if lost:
        print(f"warning: {lost} photos have no prediction, counted as wrong")
    df = df.fillna("")
    for name in ("period", "type"):
        d = df[~df[f"{name}_label"].isin(["", "Other"])]
        classes = sorted(d[f"{name}_label"].unique())
        # photos of the same object share one vote
        weight = 1 / d.groupby("object").image.transform("size")
        print(f"\n== {name}: {len(d)} photos, {d.object.nunique()} objects "
              "(support = objects) ==")
        print(classification_report(d[f"{name}_label"], d[name].astype(str), labels=classes,
                                    sample_weight=weight, zero_division=0))
    if "match" in df:
        page = df.image.str.extract(r"_(\d+)\.jpg$")[0]
        match = pd.to_numeric(df["match"].replace("", None), errors="coerce")
        known = page.isin(GEM_MATCH) if gem else page.isin([])
        unknown = match[~known & df.image.isin(pred.image)]
        print(f"\n== catalog ==\nnot in the catalog, and the app says so: {unknown.isna().sum()} of {len(unknown)}")
        if gem:
            right = sum(m in GEM_MATCH[p] for m, p in zip(match[known], page[known]))
            print(f"in the GEM catalog, and the app finds it: {right} of {known.sum()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["download", "score"])
    ap.add_argument("predictions", nargs="?")
    ap.add_argument("--out", default="gem_test")
    ap.add_argument("--gem", action="store_true", help="the app also searches catalog_gem.parquet")
    args = ap.parse_args()
    if args.command == "download":
        download(args.out)
    elif args.predictions:
        score(args.predictions, args.out, args.gem)
    else:
        ap.error("score needs predictions.csv")


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    main()
