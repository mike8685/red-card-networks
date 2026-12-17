"""Step 1: count dismissals in the Wyscout open dataset (Pappalardo et al., 2019).

Sources of truth:
  - events: tags 1701 (red card) and 1703 (second yellow) on any event
  - matches: teamsData.formation lineup/bench entries with redCards != "0"
Outputs output/red_cards.csv (one row per dismissal) and prints a summary.
"""
import json, glob, os, sys, csv
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, "data", "wyscout")
OUT = os.path.join(ROOT, "output")
os.makedirs(OUT, exist_ok=True)

RED, SECOND_YELLOW = 1701, 1703
players = {p["wyId"]: p for p in json.load(open(os.path.join(W, "players.json"), encoding="utf-8"))}

rows = []
match_count = {}
for mf in sorted(glob.glob(os.path.join(W, "matches", "matches_*.json"))):
    comp = os.path.basename(mf)[8:-5]
    matches = json.load(open(mf, encoding="utf-8"))
    match_count[comp] = len(matches)
    # dismissals recorded in match sheets
    sheet = {}
    for m in matches:
        for tid, td in m["teamsData"].items():
            f = td.get("formation") or {}
            for p in (f.get("lineup") or []) + (f.get("bench") or []):
                if str(p.get("redCards", "0")) not in ("0", ""):
                    sheet[(m["wyId"], p["playerId"])] = (int(tid), int(p["redCards"]))
    # dismissals tagged in event stream
    ev_hits = {}
    ef = os.path.join(W, "events", f"events_{comp}.json")
    for e in json.load(open(ef, encoding="utf-8")):
        tags = {t["id"] for t in e.get("tags", [])}
        if RED in tags or SECOND_YELLOW in tags:
            key = (e["matchId"], e["playerId"])
            if key not in ev_hits:
                ev_hits[key] = dict(team=e["teamId"], period=e["matchPeriod"],
                                    sec=e["eventSec"],
                                    kind="second_yellow" if SECOND_YELLOW in tags else "red")
    for key in set(sheet) | set(ev_hits):
        mid, pid = key
        ev = ev_hits.get(key, {})
        team, sheet_min = sheet.get(key, (ev.get("team"), None))
        if ev:
            minute = ev["sec"] / 60 + (45 if ev["period"] == "2H" else 90 if ev["period"] in ("E1", "E2") else 0)
        else:
            minute = sheet_min
        p = players.get(pid, {})
        rows.append(dict(competition=comp, matchId=mid, teamId=team, playerId=pid,
                         player=p.get("shortName", ""), role=(p.get("role") or {}).get("name", ""),
                         kind=ev.get("kind", "sheet_only"), minute=round(minute, 1) if minute is not None else "",
                         in_events=bool(ev), in_sheet=key in sheet))

rows.sort(key=lambda r: (r["competition"], r["matchId"]))
with open(os.path.join(OUT, "red_cards.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

by = defaultdict(list)
for r in rows: by[r["competition"]].append(r)
print(f"{'competition':28s} matches  dismissals  usable(min 15-80)")
tot_m = tot_d = tot_u = 0
for comp, n in match_count.items():
    d = by[comp]
    u = [r for r in d if r["minute"] != "" and 15 <= float(r["minute"]) <= 80]
    print(f"{comp:28s} {n:7d} {len(d):11d} {len(u):12d}")
    tot_m += n; tot_d += len(d); tot_u += len(u)
print(f"{'TOTAL':28s} {tot_m:7d} {tot_d:11d} {tot_u:12d}")
kinds = defaultdict(int); roles = defaultdict(int); src = defaultdict(int)
for r in rows:
    kinds[r["kind"]] += 1; roles[r["role"]] += 1; src[(r["in_events"], r["in_sheet"])] += 1
print("by kind:", dict(kinds)); print("by role:", dict(roles))
print("source agreement (in_events, in_sheet):", dict(src))
matches_both = defaultdict(set)
for r in rows: matches_both[r["matchId"]].add(r["teamId"])
print("matches with dismissals on both teams:", sum(len(v) > 1 for v in matches_both.values()))
