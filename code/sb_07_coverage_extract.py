"""Coverage study, step 1: re-download StatsBomb 2015/16 events (same 1,517 matches) and keep
what the coverage test needs, which the step-2 reduction dropped:

  receipts  (t, team, player, ok, under_pressure)   every Ball Receipt* event
  passes    (t, team, passer, recipient, completed, under_pressure)  recipient may be None
  pressures (t, team, presser, target)               target = opposing on-ball player linked
                                                     through related_events (None if unlinked)
  onball    (t, team, player, under_pressure)        receipts, carries, passes, dribbles, shots
  shots     (t, team, player, xg, penalty, goal)
  owngoals, cards, subs, lineups, period lengths

Output: data/derived/sb_cov_cache/<match>.pkl, then data/derived/sb_cov.pkl.
Raw JSON is deleted after reduction.
"""
import json, os, pickle, subprocess, glob
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SB = os.path.join(ROOT, "data", "statsbomb")
CACHE = os.path.join(ROOT, "data", "derived", "sb_cov_cache"); os.makedirs(CACHE, exist_ok=True)
RAW = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
LEAGUES = {(2, 27): "England", (11, 27): "Spain", (12, 27): "Italy", (7, 27): "France"}
ONBALL = {"Ball Receipt*", "Carry", "Pass", "Dribble", "Shot", "Miscontrol", "Dispossessed"}

def fetch(url, path):
    for _ in range(4):
        if subprocess.run(["curl", "-s", "-f", "--max-time", "120", "-o", path, url]).returncode == 0:
            return True
    return False

def secs(ts):
    h, m, s = ts.split(":"); return int(h) * 3600 + int(m) * 60 + float(s)

def reduce_match(mi, comp):
    mid = mi["match_id"]; out = os.path.join(CACHE, f"{mid}.pkl")
    if os.path.exists(out): return True
    raw = os.path.join(CACHE, f"{mid}.json")
    if not fetch(f"{RAW}/events/{mid}.json", raw): return False
    ev = json.load(open(raw, encoding="utf-8")); os.remove(raw)
    ev = [e for e in ev if e["period"] <= 4]
    plen = {p: 0.0 for p in (1, 2, 3, 4)}
    for e in ev: plen[e["period"]] = max(plen[e["period"]], secs(e["timestamp"]))
    off, acc = {}, 0.0
    for p in (1, 2, 3, 4): off[p] = acc; acc += plen[p]
    T = lambda e: off[e["period"]] + secs(e["timestamp"])
    byid = {e["id"]: e for e in ev}
    home, away = mi["home_team"]["home_team_id"], mi["away_team"]["away_team_id"]
    R = dict(comp=comp, home=home, away=away, duration=acc,
             score={home: mi["home_score"], away: mi["away_score"]},
             receipts=[], passes=[], pressures=[], onball=[], shots=[], owngoals=[], cards=[],
             subs=[], lineups={}, half2_start=off[2])
    seen_card = set()
    for e in ev:
        t, tn, typ = T(e), e["team"]["id"], e["type"]["name"]
        pid = e.get("player", {}).get("id"); up = bool(e.get("under_pressure", False))
        if typ == "Starting XI":
            R["lineups"][tn] = [p["player"]["id"] for p in e["tactics"]["lineup"]]
        elif typ == "Substitution":
            R["subs"].append((t, tn, pid, e["substitution"]["replacement"]["id"]))
        elif typ == "Ball Receipt*":
            R["receipts"].append((t, tn, pid, "ball_receipt" not in e, up))
        elif typ == "Pass":
            p = e["pass"]
            R["passes"].append((t, tn, pid, p.get("recipient", {}).get("id"), "outcome" not in p, up))
        elif typ == "Pressure":
            tgt = None
            for rid in e.get("related_events", []):
                r = byid.get(rid)
                if r and r["team"]["id"] != tn and "player" in r and r["type"]["name"] in ONBALL:
                    tgt = r["player"]["id"]; break
            R["pressures"].append((t, tn, pid, tgt))
        elif typ == "Shot":
            s = e["shot"]
            R["shots"].append((t, tn, pid, float(s.get("statsbomb_xg", 0)), s["type"]["name"] == "Penalty",
                               s["outcome"]["name"] == "Goal"))
        elif typ == "Own Goal For":
            R["owngoals"].append((t, tn))
        if typ in ONBALL and pid is not None:
            R["onball"].append((t, tn, pid, up))
        for k in ("foul_committed", "bad_behaviour"):
            c = e.get(k, {}).get("card", {}).get("name")
            if c in ("Red Card", "Second Yellow") and pid and pid not in seen_card:
                seen_card.add(pid); R["cards"].append((t, tn, pid))
    pickle.dump(R, open(out, "wb"), protocol=4)
    return True

jobs = [(mi, comp) for (c, s), comp in LEAGUES.items()
        for mi in json.load(open(os.path.join(SB, "matches", f"{c}_{s}.json"), encoding="utf-8"))]
print("matches:", len(jobs), flush=True)
with ThreadPoolExecutor(max_workers=12) as ex:
    ok = list(ex.map(lambda j: reduce_match(*j), jobs))
print("reduced:", sum(ok), "failed:", len(ok) - sum(ok), flush=True)
M = {int(os.path.basename(f)[:-4]): pickle.load(open(f, "rb")) for f in glob.glob(os.path.join(CACHE, "*.pkl"))}
pickle.dump(M, open(os.path.join(ROOT, "data", "derived", "sb_cov.pkl"), "wb"), protocol=4)
n_pr = sum(len(m["pressures"]) for m in M.values())
n_lk = sum(1 for m in M.values() for p in m["pressures"] if p[3] is not None)
print("pressures:", n_pr, "linked to a target:", n_lk, f"({n_lk / max(n_pr, 1):.0%})",
      " receipts:", sum(len(m["receipts"]) for m in M.values()))
