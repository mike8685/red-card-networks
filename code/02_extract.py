"""Step 2: reduce the raw Wyscout event stream to compact per-match records.

For every match this keeps:
  periods   actual length of each period in seconds (playing clock)
  passes    (t, team, passer, receiver) for accurate passes with an identified receiver
  shots     (t, team, player, x, y, header, freekick, penalty, goal, chain_passers)
  owngoals  (t, benefiting_team)
  cards     (t, team, player, kind)   first sending-off event per player
  sheet     lineup, substitutions, side and final score from the match file

Clock: t = seconds of play since kickoff, periods laid end to end (1H, 2H, E1, E2).
Penalty shootouts (period "P") are dropped.
Writes data/derived/matches.pkl
"""
import json, glob, os, pickle
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, "data", "wyscout")
DER = os.path.join(ROOT, "data", "derived")
os.makedirs(DER, exist_ok=True)

PERIODS = ["1H", "2H", "E1", "E2"]
ACCURATE, GOAL, OWN_GOAL, HEAD = 1801, 101, 102, 403
RED, SECOND_YELLOW = 1701, 1703
CHAIN_BREAKERS = {"Interruption", "Foul", "Offside"}   # play is dead
LOOKAHEAD, LOOKAHEAD_SEC = 3, 15.0
CHAIN_MAX_EVENTS, CHAIN_MAX_GAP = 80, 30.0

out = {}
for mf in sorted(glob.glob(os.path.join(W, "matches", "matches_*.json"))):
    comp = os.path.basename(mf)[8:-5]
    sheets = {}
    for m in json.load(open(mf, encoding="utf-8")):
        teams = {}
        for tid, td in m["teamsData"].items():
            f = td.get("formation") or {}
            teams[int(tid)] = dict(
                side=td["side"], score=td["score"] ,
                lineup=[p["playerId"] for p in (f.get("lineup") or [])],
                bench=[p["playerId"] for p in (f.get("bench") or [])],
                subs=[(s["playerIn"], s["playerOut"], s["minute"]) for s in (f.get("substitutions") or [])
                      if isinstance(s, dict)] if isinstance(f.get("substitutions"), list) else [],
                has_formation=bool(td.get("hasFormation")))
        sheets[m["wyId"]] = dict(teams=teams, date=m["dateutc"], gameweek=m["gameweek"], label=m["label"])

    events = json.load(open(os.path.join(W, "events", f"events_{comp}.json"), encoding="utf-8"))
    by_match = defaultdict(list)
    for e in events:
        if e["matchPeriod"] in PERIODS:
            by_match[e["matchId"]].append(e)
    del events

    for mid, evs in by_match.items():
        evs.sort(key=lambda e: (PERIODS.index(e["matchPeriod"]), e["eventSec"]))
        plen = {p: 0.0 for p in PERIODS}
        for e in evs:
            plen[e["matchPeriod"]] = max(plen[e["matchPeriod"]], e["eventSec"])
        offset, acc = {}, 0.0
        for p in PERIODS:
            offset[p] = acc; acc += plen[p]
        T = [offset[e["matchPeriod"]] + e["eventSec"] for e in evs]
        tags = [{t["id"] for t in e.get("tags", [])} for e in evs]

        passes, shots, owngoals, cards = [], [], [], {}
        n = len(evs)
        for i, e in enumerate(evs):
            name, sub, tg = e["eventName"], e["subEventName"], tags[i]
            if OWN_GOAL in tg:
                other = [t for t in sheets[mid]["teams"] if t != e["teamId"]]
                if other: owngoals.append((T[i], other[0]))
            if (RED in tg or SECOND_YELLOW in tg) and e["playerId"] not in cards and e["playerId"] != 0:
                cards[e["playerId"]] = (T[i], e["teamId"], e["playerId"],
                                        "second_yellow" if SECOND_YELLOW in tg else "red")
            is_fk_shot = name == "Free Kick" and sub in ("Free kick shot", "Penalty")
            if (name == "Pass" or (name == "Free Kick" and not is_fk_shot)) and ACCURATE in tg and e["playerId"] != 0:
                # receiver = next on-ball event by a team-mate (opponent duels skipped)
                for j in range(i + 1, min(i + 1 + LOOKAHEAD, n)):
                    f = evs[j]
                    if f["matchPeriod"] != e["matchPeriod"] or T[j] - T[i] > LOOKAHEAD_SEC: break
                    if f["teamId"] == e["teamId"]:
                        if f["playerId"] not in (0, e["playerId"]):
                            passes.append((T[i], e["teamId"], e["playerId"], f["playerId"]))
                        break
                    if f["eventName"] != "Duel": break
            if name == "Shot" or is_fk_shot:
                pos = e["positions"][0] if e.get("positions") else {"x": 88, "y": 50}
                # possession chain leading to the shot: team-mates who passed in the move
                chain, k, last_t = set(), i - 1, T[i]
                steps = 0
                while k >= 0 and steps < CHAIN_MAX_EVENTS:
                    g = evs[k]
                    if g["matchPeriod"] != e["matchPeriod"] or last_t - T[k] > CHAIN_MAX_GAP: break
                    if g["eventName"] in CHAIN_BREAKERS: break
                    if g["teamId"] != e["teamId"]:
                        if g["eventName"] != "Duel": break
                    else:
                        if g["eventName"] in ("Pass", "Free Kick") and ACCURATE in tags[k] and g["playerId"] != 0:
                            chain.add(g["playerId"])
                        last_t = T[k]
                        if g["eventName"] == "Free Kick": break   # restart = start of move
                    k -= 1; steps += 1
                shots.append((T[i], e["teamId"], e["playerId"], pos["x"], pos["y"],
                              HEAD in tg, sub == "Free kick shot", sub == "Penalty",
                              GOAL in tg, tuple(sorted(chain))))
        out[mid] = dict(comp=comp, periods=plen, duration=acc, passes=passes, shots=shots,
                        owngoals=owngoals, cards=sorted(cards.values()), n_events=n, **sheets[mid])
    print(comp, len(by_match), "matches", flush=True)
    del by_match

pickle.dump(out, open(os.path.join(DER, "matches.pkl"), "wb"), protocol=4)
print("matches:", len(out), " passes:", sum(len(m["passes"]) for m in out.values()),
      " shots:", sum(len(m["shots"]) for m in out.values()),
      " sendings-off:", sum(len(m["cards"]) for m in out.values()))
