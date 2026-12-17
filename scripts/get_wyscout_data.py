"""Download the Wyscout open event data (Pappalardo et al., 2019) into data/wyscout/.

Source: figshare collection 4415000, "Soccer match event dataset" (CC BY 4.0).
About 85 MB to download, about 1 GB once the event files are unzipped.

Usage, from the repository root:
    python scripts/get_wyscout_data.py

StatsBomb data needs no manual step: the sb_*/sbx_* extract scripts download it
from github.com/statsbomb/open-data themselves.
"""
import os
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "wyscout")

# name: (figshare download URL, expected size in bytes)
FILES = {
    "events.zip":       ("https://ndownloader.figshare.com/files/14464685", 77323413),
    "matches.zip":      ("https://ndownloader.figshare.com/files/14464622", 645097),
    "players.json":     ("https://ndownloader.figshare.com/files/15073721", 1737347),
    "teams.json":       ("https://ndownloader.figshare.com/files/15073697", 27404),
    "competitions.json": ("https://ndownloader.figshare.com/files/15073685", 1209),
    "playerank.json":   ("https://ndownloader.figshare.com/files/16972010", 6241757),
    "eventid2name.csv": ("https://ndownloader.figshare.com/files/21385245", 1001),
    "tags2name.csv":    ("https://ndownloader.figshare.com/files/21385239", 1754),
}


def fetch(name, url, size):
    path = os.path.join(OUT, name)
    if os.path.exists(path) and os.path.getsize(path) == size:
        print(f"  {name}: already here")
        return path
    print(f"  {name}: downloading {size / 1e6:.1f} MB ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "red-card-networks"})
    with urllib.request.urlopen(req) as r, open(path + ".part", "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    got = os.path.getsize(path + ".part")
    if got != size:
        sys.exit(f"  {name}: expected {size} bytes, got {got}. Try again.")
    os.replace(path + ".part", path)
    return path


def main():
    os.makedirs(OUT, exist_ok=True)
    print(f"Wyscout open data -> {OUT}")
    for name, (url, size) in FILES.items():
        path = fetch(name, url, size)
        if name.endswith(".zip"):
            dest = os.path.join(OUT, name[:-4])
            os.makedirs(dest, exist_ok=True)
            with zipfile.ZipFile(path) as z:
                z.extractall(dest)
            print(f"    unzipped into {os.path.relpath(dest, ROOT)}/")
    print("Done. Next: python code/01_count_red_cards.py")


if __name__ == "__main__":
    main()
