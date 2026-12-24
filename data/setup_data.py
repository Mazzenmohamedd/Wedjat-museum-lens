"""Unpack the shared dataset zip into data/ (raw/, images/, catalog_raw.parquet).

    python data/setup_data.py path/to/met_egyptian.zip
"""
import re
import sys
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parent
ALLOWED = re.compile(r"catalog_raw\.parquet|images/\d+(_\d+)?\.jpg|raw/\d+\.json")


def main(path):
    with zipfile.ZipFile(path) as z:
        files = [i for i in z.infolist() if ALLOWED.fullmatch(i.filename)]
        if not any(i.filename == "catalog_raw.parquet" for i in files):
            sys.exit("This zip has no catalog_raw.parquet: is it the right file?")
        for n, info in enumerate(files, 1):
            target = DATA / info.filename
            if not (target.exists() and target.stat().st_size == info.file_size):
                z.extract(info, DATA)
            if n % 5000 == 0:
                print(f"{n}/{len(files)}")
    print(f"done: {len(files)} files in {DATA}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
