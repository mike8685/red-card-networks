"""360 coverage, step 1: download StatsBomb events + 360 freeze frames for every open competition
with 360 data and keep, per match:

  passes   (t, team, passer, recipient, completed)
  shots    (t, team, player, xg, penalty, goal), owngoals, cards, subs, lineups, minutes per player
  frames   for every event with a freeze frame: (t, team, actor_id, event_type, actor_xy,
           teammates_xy[k,2], opponents_xy[k,2])  (float16; teammate = event team's side)

Freeze frames identify only the actor. Off-ball positions are inferred later (sb_10).
Output: data/derived/sb360_cache/<match>.pkl and data/derived/sb360.pkl
"""
import json, os, pickle, subprocess, glob
import numpy as np
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SB = os.path.join(ROOT, "data", "statsbomb360")
CACHE = os.path.join(ROOT, "data", "derived", "sb360_cache"); os.makedirs(CACHE, exist_ok=True)
RAW = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"

def fetch(url, path):
    for _ in range(4):
        if subprocess.run(["curl", "-s", "-f", "--max-time", "180", "-o", path, url]).returncode == 0:
            return True
    return False

def secs(ts):
    h, m, s = ts.split(":"); return int(h) * 3600 + int(m) * 60 + float(s)

def reduce_match(mi, comp):
    mid = mi["match_id"]; out = os.path.join(CACHE, f"{mid}.pkl")
    if os.path.exists(out): return True
    ej, fj = os.path.join(CACHE, f"{mid}.e.json"), os.path.join(CACHE, f"{mid}.f.json")
    ev = fr = None
    for _ in range(4):
        try:
            if not (fetch(f"{RAW}/events/{mid}.json", ej) and fetch(f"{RAW}/three-sixty/{mid}.json", fj)): continue
            ev = json.load(open(ej, encoding="utf-8")); fr = json.load(open(fj, encoding="utf-8")); break
        except ValueError:
            ev = fr = None
    for f in (ej, fj):
        if os.path.exists(f): os.remove(f)
    if ev is None: return False
    ev = [e for e in ev if e["period"] <= 4]
    plen = {p: 0.0 for p in (1, 2, 3, 4)}
    for e in ev: plen[e["period"]] = max(plen[e["period"]], secs(e["timestamp"]))
    off, acc = {}, 0.0
    for p in (1, 2, 3, 4): off[p] = acc; acc += plen[p]
    T = lambda e: off[e["period"]] + secs(e["timestamp"])
    frames = {f["event_uuid"]: f["freeze_frame"] for f in fr}
    home, away = mi["home_team"]["home_team_id"], mi["away_team"]["away_team_id"]
    R = dict(comp=comp, home=home, away=away, duration=acc, passes=[], shots=[], owngoals=[], cards=[],
             subs=[], lineups={}, frames=[], positions={})
    seen = set(); poscount = {}
    for e in ev:
        t, tn, typ = T(e), e["team"]["id"], e["type"]["name"]
        pid = e.get("player", {}).get("id")
        if pid is not None and "position" in e:
            pc = poscount.setdefault(pid, {}); pc[e["position"]["name"]] = pc.get(e["position"]["name"], 0) + 1
        if typ == "Starting XI":
            R["lineups"][tn] = [p["player"]["id"] for p in e["tactics"]["lineup"]]
            for p in e["tactics"]["lineup"]:
                pc = poscount.setdefault(p["player"]["id"], {}); pc[p["position"]["name"]] = pc.get(p["position"]["name"], 0) + 1
        elif typ == "Substitution":
            R["subs"].append((t, tn, pid, e["substitution"]["replacement"]["id"]))
        elif typ == "Pass":
            p = e["pass"]
            R["passes"].append((t, tn, pid, p.get("recipient", {}).get("id"), "outcome" not in p))
        elif typ == "Shot":
            s = e["shot"]
            R["shots"].append((t, tn, pid, float(s.get("statsbomb_xg", 0)), s["type"]["name"] == "Penalty",
                               s["outcome"]["name"] == "Goal"))
        elif typ == "Own Goal For":
            R["owngoals"].append((t, tn))
        for k in ("foul_committed", "bad_behaviour"):
            c = e.get(k, {}).get("card", {}).get("name")
            if c in ("Red Card", "Second Yellow") and pid and pid not in seen:
                seen.add(pid); R["cards"].append((t, tn, pid))
        ff = frames.get(e["id"])
        if ff and pid is not None:
            act = [q["location"] for q in ff if q.get("actor")]
            tm = [q["location"] for q in ff if q["teammate"] and not q.get("actor") and not q.get("keeper")]
            op = [q["location"] for q in ff if not q["teammate"] and not q.get("keeper")]
            R["frames"].append((t, tn, pid, typ, np.array(act[0] if act else e.get("location", [np.nan, np.nan]), np.float16),
                                np.array(tm, np.float16).reshape(-1, 2), np.array(op, np.float16).reshape(-1, 2)))
    R["positions"] = {p: max(c, key=c.get) for p, c in poscount.items()}
    pickle.dump(R, open(out, "wb"), protocol=4)
    return True

jobs = []
for f in sorted(glob.glob(os.path.join(SB, "matches", "*.json"))):
    comp = os.path.basename(f)[:-5]
    for mi in json.load(open(f, encoding="utf-8")):
        if mi.get("match_status_360") == "available": jobs.append((mi, comp))
print("matches with 360:", len(jobs), flush=True)
with ThreadPoolExecutor(max_workers=10) as ex:
    ok = list(ex.map(lambda j: reduce_match(*j), jobs))
print("reduced:", sum(ok), "failed:", len(ok) - sum(ok), flush=True)
M = {int(os.path.basename(f)[:-4]): pickle.load(open(f, "rb")) for f in glob.glob(os.path.join(CACHE, "*.pkl"))}
pickle.dump(M, open(os.path.join(ROOT, "data", "derived", "sb360.pkl"), "wb"), protocol=4)
print("frames:", sum(len(m["frames"]) for m in M.values()), " passes:", sum(len(m["passes"]) for m in M.values()))
