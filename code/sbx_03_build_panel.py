"""EXTENDED sample (output/statsbomb_x): same code as sb_03_build_panel.py on sb_matches_x.pkl."""
"""StatsBomb replication, step 3 (same definitions as 03_build_panel.py; differences listed below)

Differences: StatsBomb xG instead of the fitted model; substitution times from the event clock;
roles from each player's most-used StatsBomb position; xA/90 (xG of shots he set up) is added
and PlayeRank does not exist here, so the star score is z(npxG/90) and z(xA/90).
Outputs go to output/statsbomb/.

Original step 3 notes: xG model, passing networks, player centrality, and the dismissal panel.

Outputs (output/):
  xg_model.json            coefficients and calibration of the shot model
  player_match.csv         one row per player per team-match (11v11 window)
  team_match.csv           one row per team-match (11v11 window)
  dismissal_panel.csv      one row per first sending-off in a match (the analysis table)

Definitions
  11v11 window   kickoff until the first sending-off in the match (either side), or full time.
  pass network   directed, weighted by accurate passes passer -> receiver inside a window.
  pass_share     (passes made + received) / (2 x team passes while the player was on the pitch)
  betweenness    weighted (distance = 1/passes), directed, normalised
  pagerank       weighted
  flow           share of the team's shot-ending moves (player on pitch) in which he made a pass
  *_z            z-score against team-mates in the same window (>= 30 min on pitch)
  season values  minutes-weighted mean over the player's OTHER matches (leave-one-out),
                 so nothing from the red-card match leaks into the predictor.
  npxG           expected goals excluding penalties (model fitted below)
"""
import os, pickle, json, math
from collections import defaultdict
import numpy as np, pandas as pd, networkx as nx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, "data", "wyscout")
OUT = os.path.join(ROOT, "output", "statsbomb_x"); os.makedirs(OUT, exist_ok=True)
M = pickle.load(open(os.path.join(ROOT, "data", "derived", "sb_matches_x.pkl"), "rb"))
from collections import Counter
def _role(pos):
    if pos == "Goalkeeper": return "Goalkeeper"
    if "Back" in pos: return "Defender"
    if "Midfield" in pos: return "Midfielder"
    if "Wing" in pos or "Forward" in pos: return "Forward"
    return ""
_pc, _names = defaultdict(Counter), {}
for m in M.values():
    _names.update(m["names"])
    for p, pos in m["positions"].items(): _pc[p][pos] += 1
players = {p: {"shortName": _names.get(p, ""), "role": {"name": _role(c.most_common(1)[0][0])}} for p, c in _pc.items()}
for p in _names: players.setdefault(p, {"shortName": _names[p], "role": {"name": ""}})
teams_meta = {}
for m in M.values(): teams_meta.update(m["team_names"])

MIN_WINDOW = 45 * 60      # a team-match counts toward season values if 11v11 lasted >= 45 min
MIN_ON_PITCH = 30 * 60    # a player-match counts if he was on the pitch >= 30 min of it
MIN_SEASON_MIN = 270      # leave-one-out season value needs >= 270 other minutes

# ---------------------------------------------------------------- xG: StatsBomb's own model
for m in M.values():
    m["shot_xg"] = [s[10] for s in m["shots"]]
_np = [(s[10], s[8]) for m in M.values() for s in m["shots"] if not s[7]]
json.dump(dict(source="statsbomb_xg", n_shots=len(_np), goals=int(sum(g for _, g in _np)),
               sum_xg=float(sum(x for x, _ in _np))), open(os.path.join(OUT, "xg_summary.json"), "w"), indent=1)
print("xG: non-penalty shots", len(_np), "goals", int(sum(g for _, g in _np)), "sum xG", round(sum(x for x, _ in _np), 1))

# ---------------------------------------------------------------- helpers
def clock_of_minute(m, minute):
    l1, l2 = m["periods"]["1H"], m["periods"]["2H"]
    if minute <= 45: return min(minute * 60.0, l1)
    if minute <= 90: return l1 + min((minute - 45) * 60.0, l2)
    return min(l1 + l2 + (minute - 90) * 60.0, m["duration"])

def nominal_minute(m, t):
    l1, l2 = m["periods"]["1H"], m["periods"]["2H"]
    if t <= l1: return min(t / 60.0, 45.0)
    if t <= l1 + l2: return 45 + min((t - l1) / 60.0, 45.0)
    return 90 + (t - l1 - l2) / 60.0

def intervals(m, team):
    """on-pitch [start, end] per player from the match sheet, cut at any sending-off"""
    td = m["teams"][team]; iv = {p: [0.0, m["duration"]] for p in td["lineup"]}
    for pin, pout, minute, t in sorted(td["subs"], key=lambda s: s[3]):
        if pout in iv: iv[pout][1] = min(iv[pout][1], t)
        iv[pin] = [t, m["duration"]]
    for (t, tm, p, kind) in m["cards"]:
        if tm == team and p in iv: iv[p][1] = min(iv[p][1], t)
    return iv

def window_stats(m, team, t0, t1, need_network=True):
    """team and player numbers for one team inside [t0, t1)"""
    iv = intervals(m, team)
    P = [(t, a, b) for (t, tm, a, b) in m["passes"] if tm == team and t0 <= t < t1]
    pt = np.array([p[0] for p in P])
    res = dict(passes=len(P), minutes=(t1 - t0) / 60.0)
    f = a = sf = sa = gf = ga = 0.0
    shots_team = []
    for s, x in zip(m["shots"], m["shot_xg"]):
        if not (t0 <= s[0] < t1): continue
        npx = 0.0 if s[7] else x
        if s[1] == team:
            f += npx; sf += (not s[7]); gf += (s[8] and not s[7]); shots_team.append((s, npx))
        else:
            a += npx; sa += (not s[7]); ga += (s[8] and not s[7])
    res.update(npxg_for=f, npxg_against=a, shots_for=sf, shots_against=sa, npg_for=gf, npg_against=ga)
    if not need_network: return res, {}
    G = nx.DiGraph(); made = defaultdict(int); recv = defaultdict(int)
    for t, p, q in P:
        made[p] += 1; recv[q] += 1
        if G.has_edge(p, q): G[p][q]["w"] += 1
        else: G.add_edge(p, q, w=1)
    for u, v, d in G.edges(data=True): d["dist"] = 1.0 / d["w"]
    btw = nx.betweenness_centrality(G, weight="dist", normalized=True) if G.number_of_nodes() > 2 else {}
    try: pr = nx.pagerank(G, weight="w", max_iter=500) if G.number_of_nodes() > 2 else {}
    except Exception: pr = {}
    pl = {}
    for p, (s0, s1) in iv.items():
        o0, o1 = max(s0, t0), min(s1, t1)
        on = max(0.0, o1 - o0)
        if on <= 0: continue
        team_passes_on = int(np.searchsorted(pt, o1) - np.searchsorted(pt, o0)) if len(pt) else 0
        moves = [(s, npx) for (s, npx) in shots_team if o0 <= s[0] < o1 and not s[7]]
        pl[p] = dict(on_sec=on, made=made.get(p, 0), recv=recv.get(p, 0),
                     pass_share=(made.get(p, 0) + recv.get(p, 0)) / (2.0 * team_passes_on) if team_passes_on else np.nan,
                     betweenness=btw.get(p, 0.0), pagerank=pr.get(p, 0.0),
                     flow_num=sum(1 for s, _ in moves if p in s[9]), flow_den=len(moves),
                     npxg=sum(npx for s, npx in moves if s[2] == p),
                     shots=sum(1 for s, _ in moves if s[2] == p),
                     goals=sum(1 for s, _ in moves if s[2] == p and s[8]),
                     xa=sum(npx for s, npx in moves if s[11] == p))
    for d in pl.values():
        d["flow"] = d["flow_num"] / d["flow_den"] if d["flow_den"] else np.nan
    return res, pl

def add_z(pl, min_on):
    keys = ["pass_share", "betweenness", "pagerank", "flow"]
    elig = [p for p, d in pl.items() if d["on_sec"] >= min_on]
    for k in keys:
        v = np.array([pl[p][k] for p in elig], float)
        mu, sd = np.nanmean(v) if len(v) else np.nan, np.nanstd(v) if len(v) else np.nan
        for p in pl:
            pl[p][k + "_z"] = (pl[p][k] - mu) / sd if (p in elig and sd and sd > 0) else np.nan

# ---------------------------------------------------------------- 11v11 windows for every team-match
pm_rows, tm_rows = [], []
for mid, m in M.items():
    first_card = m["cards"][0][0] if m["cards"] else m["duration"]
    for team in m["teams"]:
        res, pl = window_stats(m, team, 0.0, first_card)
        add_z(pl, MIN_ON_PITCH)
        tm_rows.append(dict(matchId=mid, comp=m["comp"], teamId=team, window_sec=first_card, **res))
        for p, d in pl.items():
            pm_rows.append(dict(matchId=mid, comp=m["comp"], teamId=team, playerId=p, window_sec=first_card, **d))
pm = pd.DataFrame(pm_rows); tm = pd.DataFrame(tm_rows)

pm["playerankScore"] = np.nan; pm["minutesPlayed"] = pm.on_sec / 60
pm["player"] = pm.playerId.map(lambda p: players.get(p, {}).get("shortName", ""))
pm["role"] = pm.playerId.map(lambda p: (players.get(p, {}).get("role") or {}).get("name", ""))
pm.to_csv(os.path.join(OUT, "player_match.csv"), index=False)
tm.to_csv(os.path.join(OUT, "team_match.csv"), index=False)
print("player-match rows", len(pm), " team-match rows", len(tm))

# ---------------------------------------------------------------- leave-one-out season values
Z = ["pass_share", "betweenness", "pagerank", "flow"]
pm_ok = pm[(pm.window_sec >= MIN_WINDOW) & (pm.on_sec >= MIN_ON_PITCH)].copy()

def loo_player(pid, mid, comp):
    d = pm_ok[(pm_ok.playerId == pid) & (pm_ok.matchId != mid) & (pm_ok.comp == comp)]
    mins = d.on_sec.sum() / 60.0
    r = dict(season_min=mins, season_matches=len(d))
    if mins < MIN_SEASON_MIN: return r
    w = d.on_sec.values
    for k in Z:
        for suf in ("", "_z"):
            v = d[k + suf].values; ok = ~np.isnan(v)
            r["s_" + k + suf] = float(np.average(v[ok], weights=w[ok])) if ok.any() else np.nan
    r["s_npxg90"] = d.npxg.sum() / mins * 90; r["s_shots90"] = d.shots.sum() / mins * 90
    r["s_goals90"] = d.goals.sum() / mins * 90
    r["s_xa90"] = d.xa.sum() / mins * 90
    k = d.playerankScore.notna()
    r["s_playerank"] = float(np.average(d.playerankScore[k], weights=d.minutesPlayed[k].clip(lower=1))) if k.any() else np.nan
    return r

def loo_team(team, mid, comp):
    d = tm[(tm.teamId == team) & (tm.matchId != mid) & (tm.comp == comp)]
    mins = d.minutes.sum()
    return dict(npxg_for90=d.npxg_for.sum() / mins * 90, npxg_against90=d.npxg_against.sum() / mins * 90,
                shots_for90=d.shots_for.sum() / mins * 90, shots_against90=d.shots_against.sum() / mins * 90,
                passes90=d.passes.sum() / mins * 90)

# ---------------------------------------------------------------- dismissal panel
rows = []
for mid, m in M.items():
    if not m["cards"]: continue
    T, team, pid, kind = m["cards"][0]
    opp = [t for t in m["teams"] if t != team][0]
    t_end = m["cards"][1][0] if len(m["cards"]) > 1 else m["duration"]
    same_time_second = len(m["cards"]) > 1 and m["cards"][1][0] - T < 60
    pre, pl = window_stats(m, team, 0.0, T); add_z(pl, 0.5 * T)
    post, _ = window_stats(m, team, T, t_end, need_network=False)
    # score at the moment of the card
    gf = sum(1 for s in m["shots"] if s[8] and s[0] < T and s[1] == team) + sum(1 for t, tm_ in m["owngoals"] if t < T and tm_ == team)
    ga = sum(1 for s in m["shots"] if s[8] and s[0] < T and s[1] == opp) + sum(1 for t, tm_ in m["owngoals"] if t < T and tm_ == opp)
    iv = intervals(m, team)
    started = pid in m["teams"][team]["lineup"]
    on_before = T - iv[pid][0] if pid in iv else np.nan
    r = dict(matchId=mid, comp=m["comp"], label=m["label"], teamId=team, team=teams_meta.get(team, ""), oppId=opp,
             playerId=pid, player=players.get(pid, {}).get("shortName", ""),
             role=(players.get(pid, {}).get("role") or {}).get("name", ""), kind=kind, started=started,
             card_min=nominal_minute(m, T), pre_min=T / 60.0, post_min=(t_end - T) / 60.0,
             on_pitch_before_min=on_before / 60.0 if on_before == on_before else np.nan,
             home=int(m["teams"][team]["side"] == "home"), score_diff=gf - ga,
             n_cards_in_match=len(m["cards"]), second_card_within_60s=same_time_second,
             penalty_within_3min=any(s[7] and s[1] == opp and T - 30 <= s[0] <= T + 180 for s in m["shots"]))
    for k in ("npxg_for", "npxg_against", "shots_for", "shots_against", "passes", "npg_for", "npg_against"):
        r["pre_" + k] = pre[k]; r["post_" + k] = post[k]
    if pid in pl:
        for k in Z:
            r["m_" + k] = pl[pid][k]; r["m_" + k + "_z"] = pl[pid][k + "_z"]
    r.update(loo_player(pid, mid, m["comp"]))
    for pref, tt in (("team_", team), ("opp_", opp)):
        for k, v in loo_team(tt, mid, m["comp"]).items(): r[pref + k] = v
    # placebo: a random team-mate (outfield, on the pitch at the card and after it)
    rng = np.random.default_rng(mid)
    mates = [q for q, (s0, s1) in iv.items() if q != pid and s0 <= T - 600 and s1 > T
             and (players.get(q, {}).get("role") or {}).get("name") != "Goalkeeper"]
    if mates:
        q = int(rng.choice(sorted(mates)))
        for k, v in loo_player(q, mid, m["comp"]).items(): r["placebo_" + k] = v
    rows.append(r)

panel = pd.DataFrame(rows)
per90 = lambda x, mins: x / mins * 90
for k in ("npxg_for", "npxg_against", "shots_for", "shots_against", "passes"):
    panel["post_" + k + "90"] = per90(panel["post_" + k], panel.post_min)
    panel["pre_" + k + "90"] = per90(panel["pre_" + k], panel.pre_min)
# expectation at 11v11 from both teams' other matches
panel["exp_npxg_for90"] = (panel.team_npxg_for90 + panel.opp_npxg_against90) / 2
panel["exp_npxg_against90"] = (panel.team_npxg_against90 + panel.opp_npxg_for90) / 2
panel["exp_shots_for90"] = (panel.team_shots_for90 + panel.opp_shots_against90) / 2
panel["exp_shots_against90"] = (panel.team_shots_against90 + panel.opp_shots_for90) / 2
panel["attack_change"] = panel.post_npxg_for90 - panel.exp_npxg_for90          # negative = attack got worse
panel["defence_change"] = panel.post_npxg_against90 - panel.exp_npxg_against90  # positive = conceded more
panel["net_change"] = panel.attack_change - panel.defence_change
panel["shots_change"] = panel.post_shots_for90 - panel.exp_shots_for90
panel["passes_change_pct"] = panel.post_passes90 / panel.team_passes90 - 1
panel.to_csv(os.path.join(OUT, "dismissal_panel.csv"), index=False)
print("first sendings-off:", len(panel), " with season centrality:", int(panel.s_pass_share_z.notna().sum()))
print(panel[["post_min", "attack_change", "defence_change", "net_change", "passes_change_pct"]].describe().round(3))
