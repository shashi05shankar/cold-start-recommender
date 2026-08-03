"""Download and extract the MovieLens 100k dataset into data/ml-100k/."""

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DEST = Path(__file__).resolve().parents[1] / "data"


def main() -> int:
    target = DEST / "ml-100k"
    if (target / "u.data").exists():
        print(f"Already present: {target}")
        return 0

    DEST.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL} ...")
    with urllib.request.urlopen(URL, timeout=120) as resp:
        blob = resp.read()
    print(f"Downloaded {len(blob) / 1e6:.1f} MB, extracting ...")
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        zf.extractall(DEST)
    print(f"Extracted to {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
