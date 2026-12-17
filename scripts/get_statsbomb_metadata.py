"""Download the StatsBomb open-data competition and match lists the sb_*/sbx_* scripts expect.

The extract scripts download the event and 360 files themselves, but they read the
match lists from these local folders:

    data/statsbomb/matches/{cid}_{sid}.json      2015/16 EPL, La Liga, Serie A, Ligue 1  (sb_02, sb_07)
    data/statsbomb_all/matches/{cid}_{sid}.json  every open competition-season         (sbx_02)
    data/statsbomb360/competitions.json          competition index                     (sbx_02)
    data/statsbomb360/matches/{cid}_{sid}.json   competition-seasons with 360 data      (sb_09)

Usage, from the repository root:
    python scripts/get_statsbomb_metadata.py

Note: StatsBomb keeps adding competitions to the open data. The original run used the
repository as of 12 Dec 2026; a later download can include more matches, so the
extended-sample (sbx) and 360 results may shift slightly. The 2015/16 league seasons
used by the main replication are complete and do not change.
"""
import json
import os
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
MAIN = {(2, 27), (11, 27), (12, 27), (7, 27)}  # 2015/16: England, Spain, Italy, France


def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception:
            if attempt == 3:
                raise


def main():
    d_all = os.path.join(ROOT, "data", "statsbomb_all", "matches")
    d_main = os.path.join(ROOT, "data", "statsbomb", "matches")
    d_360 = os.path.join(ROOT, "data", "statsbomb360", "matches")
    for d in (d_all, d_main, d_360):
        os.makedirs(d, exist_ok=True)

    comps_raw = get(f"{RAW}/competitions.json")
    with open(os.path.join(ROOT, "data", "statsbomb360", "competitions.json"), "wb") as f:
        f.write(comps_raw)
    comps = json.loads(comps_raw)
    print(f"competition-seasons in StatsBomb open data: {len(comps)}")

    def one(c):
        cid, sid = c["competition_id"], c["season_id"]
        path = os.path.join(d_all, f"{cid}_{sid}.json")
        if not os.path.exists(path):
            with open(path, "wb") as f:
                f.write(get(f"{RAW}/matches/{cid}/{sid}.json"))
        if (cid, sid) in MAIN:
            shutil.copyfile(path, os.path.join(d_main, f"{cid}_{sid}.json"))
        if c.get("match_available_360"):
            shutil.copyfile(path, os.path.join(d_360, f"{cid}_{sid}.json"))

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(one, comps))
    print(f"match lists: {len(os.listdir(d_all))} all, {len(os.listdir(d_main))} main 2015/16, "
          f"{len(os.listdir(d_360))} with 360 data")
    print("Done. Next: python code/sb_02_extract.py")


if __name__ == "__main__":
    main()
