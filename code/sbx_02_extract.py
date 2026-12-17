"""EXTENDED StatsBomb sample (sb_x): every other open competition where teams play 3+ matches
(tournaments, women's leagues, ISL, NWSL). Same reduction as sb_02.

Original docstring follows. StatsBomb replication, step 2: download 2015/16 event files and reduce them to the
same compact match records the Wyscout pipeline uses (data/derived/sb_matches.pkl).

Leagues: Premier League, La Liga, Serie A, Ligue 1, 2015/16 (complete seasons in the
StatsBomb open data). The 2015/16 Bundesliga is skipped: only 34 matches are public.

Differences from the Wyscout extraction, all in StatsBomb's favour:
  pass receiver   explicit (pass.recipient), not inferred
  xG              StatsBomb's own model (shot.statsbomb_xg)
  flow chain      StatsBomb possession id, not a reconstructed move
  substitutions   exact event clock
Record layout matches 02_extract.py, with two extra shot fields: [10] xG, [11] key passer,
plus each player's most-used position and names.
Raw event files are deleted after reduction. Re-running skips matches already reduced.
"""
import json, os, pickle, subprocess, sys, glob
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SB = os.path.join(ROOT, "data", "statsbomb_all")
CACHE = os.path.join(ROOT, "data", "derived", "sb_cache_x"); os.makedirs(CACHE, exist_ok=True)
RAW = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
_comps = json.load(open(os.path.join(ROOT, "data", "statsbomb360", "competitions.json"), encoding="utf-8"))
_done = {(2, 27), (11, 27), (12, 27), (7, 27)}
def _usable(cid, sid):
    p = os.path.join(ROOT, "data", "statsbomb_all", "matches", f"{cid}_{sid}.json")
    if not os.path.exists(p): return False
    t = {}
    for x in json.load(open(p, encoding="utf-8")):
        for k in (x["home_team"]["home_team_id"], x["away_team"]["away_team_id"]): t[k] = t.get(k, 0) + 1
    return sum(1 for v in t.values() if v >= 3) >= 2
LEAGUES = {(c["competition_id"], c["season_id"]): f'{c["competition_name"]} {c["season_name"]}'
           for c in _comps if (c["competition_id"], c["season_id"]) not in _done and _usable(c["competition_id"], c["season_id"])}

def fetch(url, path):
    for _ in range(4):
        r = subprocess.run(["curl", "-s", "-f", "--max-time", "120", "-o", path, url])
        if r.returncode == 0: return True
    return False

def secs(ts):
    h, m, s = ts.split(":"); return int(h) * 3600 + int(m) * 60 + float(s)

def reduce_match(mi, comp):
    mid = mi["match_id"]; out = os.path.join(CACHE, f"{mid}.pkl")
    if os.path.exists(out): return mid, True
    raw = os.path.join(CACHE, f"{mid}.json")
    if not fetch(f"{RAW}/events/{mid}.json", raw): return mid, False
    ev = json.load(open(raw, encoding="utf-8")); os.remove(raw)
    ev = [e for e in ev if e["period"] <= 4]
    plen = {p: 0.0 for p in (1, 2, 3, 4)}
    for e in ev: plen[e["period"]] = max(plen[e["period"]], secs(e["timestamp"]))
    off, acc = {}, 0.0
    for p in (1, 2, 3, 4): off[p] = acc; acc += plen[p]
    T = lambda e: off[e["period"]] + secs(e["timestamp"])
    home, away = mi["home_team"]["home_team_id"], mi["away_team"]["away_team_id"]
    teams = {home: dict(side="home", score=mi["home_score"], lineup=[], bench=[], subs=[], has_formation=True),
             away: dict(side="away", score=mi["away_score"], lineup=[], bench=[], subs=[], has_formation=True)}
    names, passes, shots, owngoals, cards = {}, [], [], [], {}
    poss_passers, poscount = {}, {}
    for e in ev:
        t, tn, typ = T(e), e["team"]["id"], e["type"]["name"]
        if "player" in e:
            names[e["player"]["id"]] = e["player"]["name"]
            if "position" in e:
                pc = poscount.setdefault(e["player"]["id"], {})
                pc[e["position"]["name"]] = pc.get(e["position"]["name"], 0) + 1
        if typ == "Starting XI":
            teams[tn]["lineup"] = [p["player"]["id"] for p in e["tactics"]["lineup"]]
            for p in e["tactics"]["lineup"]: names[p["player"]["id"]] = p["player"]["name"]
        elif typ == "Substitution":
            teams[tn]["subs"].append((e["substitution"]["replacement"]["id"], e["player"]["id"], None, t))
            names[e["substitution"]["replacement"]["id"]] = e["substitution"]["replacement"]["name"]
        elif typ == "Pass":
            p = e["pass"]
            if "outcome" not in p and "recipient" in p:
                passes.append((t, tn, e["player"]["id"], p["recipient"]["id"]))
                poss_passers.setdefault((e["possession"], tn), set()).add(e["player"]["id"])
        elif typ == "Shot":
            s = e["shot"]; loc = e.get("location", [108, 40])
            shots.append((t, tn, e["player"]["id"], loc[0] / 120 * 100, loc[1] / 80 * 100,
                          s.get("body_part", {}).get("name") == "Head", s["type"]["name"] == "Free Kick",
                          s["type"]["name"] == "Penalty", s["outcome"]["name"] == "Goal",
                          tuple(sorted(poss_passers.get((e["possession"], tn), ()))),
                          float(s.get("statsbomb_xg", 0.0)), s.get("key_pass_id")))
        elif typ == "Own Goal For":
            owngoals.append((t, tn))
        for k in ("foul_committed", "bad_behaviour"):
            c = e.get(k, {}).get("card", {}).get("name")
            if c in ("Red Card", "Second Yellow") and "player" in e and e["player"]["id"] not in cards:
                cards[e["player"]["id"]] = (t, tn, e["player"]["id"], "red" if c == "Red Card" else "second_yellow")
    # key-pass ids -> passer ids
    kp = {e["id"]: e["player"]["id"] for e in ev if e["type"]["name"] == "Pass"}
    shots = [s[:11] + (kp.get(s[11]),) for s in shots]
    rec = dict(comp=comp, periods={"1H": plen[1], "2H": plen[2], "E1": plen[3], "E2": plen[4]},
               duration=acc, passes=passes, shots=shots, owngoals=owngoals, cards=sorted(cards.values()),
               n_events=len(ev), teams=teams, date=mi["match_date"], gameweek=mi.get("match_week"),
               label=f"{mi['home_team']['home_team_name']} - {mi['away_team']['away_team_name']}, "
                     f"{mi['home_score']} - {mi['away_score']}",
               names=names, positions={p: max(c, key=c.get) for p, c in poscount.items()}, team_names={home: mi["home_team"]["home_team_name"], away: mi["away_team"]["away_team_name"]})
    pickle.dump(rec, open(out, "wb"), protocol=4)
    return mid, True

jobs = []
for (c, s), comp in LEAGUES.items():
    for mi in json.load(open(os.path.join(SB, "matches", f"{c}_{s}.json"), encoding="utf-8")):
        jobs.append((mi, comp))
print("matches to process:", len(jobs), flush=True)
done = fail = 0
with ThreadPoolExecutor(max_workers=12) as ex:
    for mid, ok in ex.map(lambda j: reduce_match(*j), jobs):
        done += ok; fail += (not ok)
        if (done + fail) % 100 == 0: print(done + fail, "processed,", fail, "failed", flush=True)
M = {}
for f in glob.glob(os.path.join(CACHE, "*.pkl")):
    M[int(os.path.basename(f)[:-4])] = pickle.load(open(f, "rb"))
pickle.dump(M, open(os.path.join(ROOT, "data", "derived", "sb_matches_x.pkl"), "wb"), protocol=4)
print("matches:", len(M), "failed:", fail, " passes:", sum(len(m["passes"]) for m in M.values()),
      " shots:", sum(len(m["shots"]) for m in M.values()),
      " sendings-off:", sum(len(m["cards"]) for m in M.values()))
