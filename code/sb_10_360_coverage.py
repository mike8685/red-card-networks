"""360 coverage, step 2: measure how tightly the hub is marked from defender positions, on and off
the ball, and rerun the rerouting tests.

Hub       per team-match, the starter with the highest leave-one-out hub score (mean of within-
          team-match z of pass share, betweenness, PageRank; other matches in the same competition;
          >= 180 other minutes; goalkeepers excluded). Teams with one match in the data drop out,
          so the club seasons contribute only their focal team.
On ball   frames where the hub is the actor: distance to the nearest opponent (yards) and
          opponents within 5 yards.
Off ball  frames of his team's on-ball events where someone else is the actor. The hub is not
          labelled in these frames, so he is placed at the teammate dot nearest to his own
          location from his closest event within 3 s (accepted if within 5 yards). Then: distance
          from that dot to the nearest opponent. Accuracy is checked on frames where he IS the
          actor (location predicted from his other events, error reported).
Marking   per window: off_mark = -(mean nearest-opponent distance off the ball), on_mark = mean
          opponents within 5 yards on the ball; z-scored; coverage360 = z-mean of the two.
Tests     as in sb_08: within team-match, marking in window w vs hub share / next-two share /
          team npxG / shots in w+1 (and same window); placebo on the 5th-ranked connector;
          plus whether opponents mark hubs tighter than other connectors at all.
Writes output/statsbomb360/coverage360.txt, coverage360.json, windows360.csv
"""
import os, json, pickle
import numpy as np, pandas as pd, networkx as nx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output", "statsbomb360"); os.makedirs(OUT, exist_ok=True)
M = pickle.load(open(os.path.join(ROOT, "data", "derived", "sb360.pkl"), "rb"))
log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.append(s)
z = lambda v: (v - v.mean()) / v.std()

COMPNAME = {"11_90": "La Liga 20/21 (Barcelona)", "7_108": "Ligue 1 21/22 (PSG)", "7_235": "Ligue 1 22/23 (PSG)",
            "9_281": "Bundesliga 23/24 (Leverkusen)", "43_106": "World Cup 2022", "55_43": "Euro 2020",
            "55_282": "Euro 2024", "72_107": "Women's World Cup 2023", "53_106": "Women's Euro 2022",
            "53_315": "Women's Euro 2025", "44_107": "MLS 2023", "1267_107": "AFCON 2023"}

# ---------- per team-match centrality ----------
rows = []
for mid, m in M.items():
    end = min([c[0] for c in m["cards"]], default=m["duration"])
    for T in (m["home"], m["away"]):
        st = m["lineups"].get(T, [])
        on = {p: 0.0 for p in st}; offt = {}
        for t, tm, out, inn in m["subs"]:
            if tm == T: offt[out] = t; on[inn] = t
        mins = {p: max(0.0, min(offt.get(p, end), end) - on[p]) / 60 for p in on}
        P = [p for p in m["passes"] if p[1] == T and p[4] and p[3] is not None and p[0] < end]
        if len(P) < 50: continue
        G = nx.DiGraph(); cnt = {}
        for _, _, a, b, _ in P:
            G.add_edge(a, b, w=G[a][b]["w"] + 1 if G.has_edge(a, b) else 1)
            cnt[a] = cnt.get(a, 0) + 1; cnt[b] = cnt.get(b, 0) + 1
        for a, b, d in G.edges(data=True): d["dist"] = 1.0 / d["w"]
        btw = nx.betweenness_centrality(G, weight="dist", normalized=True)
        pr = nx.pagerank(G, weight="w")
        for p in mins:
            if mins[p] < 1: continue
            rows.append(dict(matchId=mid, comp=m["comp"], teamId=T, playerId=p, minutes=mins[p],
                             pass_share=cnt.get(p, 0) / (2 * len(P)), btw=btw.get(p, 0.0), pr=pr.get(p, 0.0),
                             gk=m["positions"].get(p) == "Goalkeeper", starter=p in st))
C = pd.DataFrame(rows)
for k in ("pass_share", "btw", "pr"):
    C[k + "_z"] = C.groupby(["matchId", "teamId"])[k].transform(lambda v: (v - v.mean()) / (v.std() or 1))
C["hubraw"] = C[["pass_share_z", "btw_z", "pr_z"]].mean(axis=1)
C["wx"] = C.hubraw * C.minutes
g = C.groupby(["comp", "teamId", "playerId"])[["minutes", "wx"]].transform("sum")
C["loo_min"] = g.minutes - C.minutes
C["loo_hub"] = (g.wx - C.wx) / C.loo_min.replace(0, np.nan)
C.loc[(C.loo_min < 180) | C.gk, "loo_hub"] = np.nan

# ---------- frame geometry helpers ----------
def nearest(pt, arr):
    if arr.shape[0] == 0 or np.isnan(pt).any(): return np.nan, 0
    d = np.sqrt(((arr.astype(np.float32) - pt) ** 2).sum(1))
    return float(d.min()), int((d <= 5).sum())

def locate(times, locs, t, maxdt=3.0):
    if len(times) == 0: return None
    i = np.searchsorted(times, t)
    best = None
    for j in (i - 1, i):
        if 0 <= j < len(times) and abs(times[j] - t) <= maxdt and (best is None or abs(times[j] - t) < abs(times[best] - t)):
            best = j
    return None if best is None else locs[best]

WIN = 600.0
wrows, perr, pm_mark = [], [], []
for mid, m in M.items():
    end_card = min([c[0] for c in m["cards"]], default=m["duration"])
    goals = [(s[0], s[1]) for s in m["shots"] if s[5]] + list(m["owngoals"])
    for T in (m["home"], m["away"]):
        O = m["away"] if T == m["home"] else m["home"]
        sub = C[(C.matchId == mid) & (C.teamId == T) & C.starter & C.loo_hub.notna()].sort_values("loo_hub", ascending=False)
        if len(sub) < 5: continue
        ranked = list(sub.playerId); hub, nxt, plc = ranked[0], ranked[1:3], ranked[4]
        off = [t for t, tm, out, _ in m["subs"] if tm == T and out == hub]
        end = min(end_card, off[0] if off else m["duration"], m["duration"])
        F = [f for f in m["frames"] if f[1] == T and f[0] < end]
        meas = {}
        for who in (hub, plc):
            own = [(f[0], f[4].astype(np.float32)) for f in F if f[2] == who and not np.isnan(f[4].astype(np.float32)).any()]
            ot = np.array([o[0] for o in own]); ol = [o[1] for o in own]
            on_rec, off_rec = [], []
            for k, f in enumerate(F):
                if f[2] == who:
                    d, n5 = nearest(f[4].astype(np.float32), f[6]); on_rec.append((f[0], d, n5))
                    if who == hub and len(own) > 2:   # accuracy check: predict from his OTHER events
                        idx = np.searchsorted(ot, f[0]); cands = [j for j in (idx - 1, idx + 1) if 0 <= j < len(ot) and abs(ot[j] - f[0]) <= 3 and ot[j] != f[0]]
                        if cands:
                            j = min(cands, key=lambda j: abs(ot[j] - f[0])); guess = ol[j]
                            if f[5].shape[0]:
                                allp = np.vstack([f[5].astype(np.float32), f[4].astype(np.float32)[None]])
                                dd = np.sqrt(((allp - guess) ** 2).sum(1)); jj = dd.argmin()
                                perr.append((dd[jj] <= 5, jj == len(allp) - 1, float(np.sqrt(((guess - f[4].astype(np.float32)) ** 2).sum()))))
                elif f[3] in ("Pass", "Carry", "Ball Receipt*", "Dribble") and f[5].shape[0]:
                    g0 = locate(ot, ol, f[0])
                    if g0 is None: continue
                    dd = np.sqrt(((f[5].astype(np.float32) - g0) ** 2).sum(1)); jj = dd.argmin()
                    if dd[jj] > 5: continue
                    d, n5 = nearest(f[5][jj].astype(np.float32), f[6]); off_rec.append((f[0], d, n5))
            meas[who] = (np.array(on_rec).reshape(-1, 3), np.array(off_rec).reshape(-1, 3))
        for who, lab in ((hub, "hub"), (plc, "plc")):
            on_a, off_a = meas[who]
            pm_mark.append(dict(matchId=mid, comp=m["comp"], teamId=T, who=lab,
                                off_dist=np.nanmean(off_a[:, 1]) if len(off_a) else np.nan,
                                on_n5=np.nanmean(on_a[:, 2]) if len(on_a) else np.nan,
                                on_dist=np.nanmean(on_a[:, 1]) if len(on_a) else np.nan))
        P = [p for p in m["passes"] if p[1] == T]; OP = [p for p in m["passes"] if p[1] == O]
        S = [s for s in m["shots"] if s[1] == T]
        k = 0
        while k * WIN + 300 <= end:
            a, b = k * WIN, min((k + 1) * WIN, end)
            cr = [p for p in P if a <= p[0] < b and p[4] and p[3] is not None]; n = len(cr)
            cnt = {}
            for p in cr: cnt[p[3]] = cnt.get(p[3], 0) + 1
            def wm(arr, col):
                if not len(arr): return np.nan, 0
                s_ = arr[(arr[:, 0] >= a) & (arr[:, 0] < b)]
                return (np.nanmean(s_[:, col]) if len(s_) else np.nan), len(s_)
            off_d, n_off = wm(meas[hub][1], 1); on_n, n_on = wm(meas[hub][0], 2)
            poff_d, _ = wm(meas[plc][1], 1); pon_n, _ = wm(meas[plc][0], 2)
            ownc = sum(1 for p in P if a <= p[0] < b and p[4]); oppc = sum(1 for p in OP if a <= p[0] < b and p[4])
            wrows.append(dict(matchId=mid, comp=m["comp"], teamId=T, win=k, minute=a / 60, dur=(b - a) / 60, n_rec=n,
                              hub_share=cnt.get(hub, 0) / n if n else np.nan,
                              next2_share=sum(cnt.get(p, 0) for p in nxt) / n if n else np.nan,
                              plc_share=cnt.get(plc, 0) / n if n else np.nan,
                              off_dist=off_d, n_off=n_off, on_n5=on_n, n_on=n_on, plc_off_dist=poff_d, plc_on_n5=pon_n,
                              npxg=sum(s[3] for s in S if a <= s[0] < b and not s[4]),
                              shots=sum(1 for s in S if a <= s[0] < b),
                              poss=ownc / max(1, ownc + oppc),
                              score_diff=sum(1 for t, tm in goals if t < a and tm == T) - sum(1 for t, tm in goals if t < a and tm != T)))
            k += 1

E = np.array(perr)
say(f"360 matches: {len(M)}; team-matches with a hub: {len(pm_mark)//2}; windows: {len(wrows)}")
say(f"Off-ball placement check (frames where the hub is the actor, location guessed from his other events "
    f"within 3 s): a teammate dot within 5 yd found in {E[:,0].mean():.0%}; nearest dot is actually him in "
    f"{E[:,1].mean():.0%}; median guess error {np.median(E[:,2]):.1f} yd (n={len(E)})")

W = pd.DataFrame(wrows).sort_values(["matchId", "teamId", "win"])
W.loc[W.n_off < 3, "off_dist"] = np.nan; W.loc[W.n_on < 3, "on_n5"] = np.nan
W["off_mark"] = z(-W.off_dist); W["on_mark"] = z(W.on_n5)
W["coverage360"] = z(W[["off_mark", "on_mark"]].mean(axis=1, skipna=False))
W["plc_off_mark"] = z(-W.plc_off_dist); W["plc_on_mark"] = z(W.plc_on_n5)
W["plc_coverage360"] = z(W[["plc_off_mark", "plc_on_mark"]].mean(axis=1, skipna=False))
gk = W.groupby(["matchId", "teamId"])
for c in ("hub_share", "next2_share", "plc_share", "npxg", "shots", "poss", "score_diff", "minute", "dur"):
    W[c + "_n"] = gk[c].shift(-1)
W["gid"] = W.matchId.astype(str) + "_" + W.teamId.astype(str)
W.to_csv(os.path.join(OUT, "windows360.csv"), index=False)

PM = pd.DataFrame(pm_mark)
say("\nDo opponents mark the hub tighter than the 5th-ranked connector? (team-match means, paired)")
pv = PM.pivot_table(index=["matchId", "teamId"], columns="who", values=["off_dist", "on_n5", "on_dist"]).dropna()
from scipy.stats import ttest_rel
for k, lab in [("off_dist", "off-ball distance to nearest opponent (yd)"), ("on_dist", "on-ball distance to nearest opponent (yd)"),
               ("on_n5", "opponents within 5 yd on the ball")]:
    h, p_ = pv[(k, "hub")], pv[(k, "plc")]; t = ttest_rel(h, p_)
    say(f"  {lab:<44} hub {h.mean():.2f}  5th {p_.mean():.2f}  diff {(h - p_).mean():+.2f}  (p={t.pvalue:.3g}, n={len(pv)})")
say(f"  window means: off-ball nearest opponent {W.off_dist.mean():.2f} yd; on-ball opponents within 5 yd {W.on_n5.mean():.2f}; "
    f"hub receipt share {W.hub_share.mean():.3f}")


# ---------- same-position comparison: hub vs teammates in his own position group ----------
def pgroup(sname):
    s_ = (sname or "").lower()
    return ("CB" if "center back" in s_ else "FB" if "back" in s_ else
            "DM/CM" if ("defensive" in s_ or "center midfield" in s_) else "AM/W" if ("attacking" in s_ or "wing" in s_ or "midfield" in s_) else "FW")
def measure(who, F):
    own = [(f[0], f[4].astype(np.float32)) for f in F if f[2] == who and not np.isnan(f[4].astype(np.float32)).any()]
    ot = np.array([o[0] for o in own]); ol = [o[1] for o in own]; on_d, off_d = [], []
    for f in F:
        if f[2] == who:
            on_d.append(nearest(f[4].astype(np.float32), f[6])[0])
        elif f[3] in ("Pass", "Carry", "Ball Receipt*", "Dribble") and f[5].shape[0]:
            g0 = locate(ot, ol, f[0])
            if g0 is None: continue
            dd = np.sqrt(((f[5].astype(np.float32) - g0) ** 2).sum(1)); jj = dd.argmin()
            if dd[jj] <= 5: off_d.append(nearest(f[5][jj].astype(np.float32), f[6])[0])
    return (np.nanmean(on_d) if on_d else np.nan), (np.nanmean(off_d) if off_d else np.nan)
peer = []
for mid, m in M.items():
    end_card = min([c[0] for c in m["cards"]], default=m["duration"])
    for T in (m["home"], m["away"]):
        sub = C[(C.matchId == mid) & (C.teamId == T) & C.starter & C.loo_hub.notna()].sort_values("loo_hub", ascending=False)
        if len(sub) < 5: continue
        hub = sub.playerId.iloc[0]; hg = pgroup(m["positions"].get(hub))
        mates = [p for p in m["lineups"].get(T, []) if p != hub and pgroup(m["positions"].get(p)) == hg
                 and m["positions"].get(p) != "Goalkeeper"]
        if not mates: continue
        F = [f for f in m["frames"] if f[1] == T and f[0] < end_card]
        h_on, h_off = measure(hub, F)
        pm_ = [measure(p, F) for p in mates]
        peer.append(dict(group=hg, h_on=h_on, h_off=h_off, p_on=np.nanmean([x[0] for x in pm_]), p_off=np.nanmean([x[1] for x in pm_])))
PE = pd.DataFrame(peer).dropna()
say("\nSame-position comparison: hub vs teammates in his own position group (team-match means, paired)")
for k, lab in [("off", "off-ball distance to nearest opponent (yd)"), ("on", "on-ball distance to nearest opponent (yd)")]:
    t = ttest_rel(PE["h_" + k], PE["p_" + k])
    say(f"  {lab:<44} hub {PE['h_'+k].mean():.2f}  same-position mates {PE['p_'+k].mean():.2f}  diff {(PE['h_'+k]-PE['p_'+k]).mean():+.2f}  (p={t.pvalue:.3g}, n={len(PE)})")
for gname, gg in PE.groupby("group"):
    if len(gg) >= 30:
        say(f"    {gname:<6} off-ball diff {(gg.h_off - gg.p_off).mean():+.2f} yd, on-ball diff {(gg.h_on - gg.p_on).mean():+.2f} yd (n={len(gg)})")

def within(d, y, x, ctrl, g="gid", cl="teamId"):
    cols = [y] + x + ctrl
    d = d.dropna(subset=cols).copy(); d = d[d.groupby(g)[y].transform("size") >= 2]
    dm = d[cols] - d.groupby(g)[cols].transform("mean")
    ctrl = [c for c in ctrl if dm[c].std() > 1e-12]
    X = dm[x + ctrl].values; Y = dm[y].values
    XtX = np.linalg.inv(X.T @ X); b = XtX @ X.T @ Y; e = Y - X @ b
    meat = np.zeros((X.shape[1],) * 2)
    for _, idx in d.groupby(cl).indices.items():
        s = X[idx].T @ e[idx]; meat += np.outer(s, s)
    G = d[cl].nunique(); N = len(d); K = X.shape[1] + d[g].nunique()
    V = XtX @ meat @ XtX * G / (G - 1) * (N - 1) / max(N - K, 1)
    from scipy.stats import norm
    return {k: dict(b=float(b[i]), se=float(np.sqrt(V[i, i])), p=float(2 * norm.sf(abs(b[i]) / np.sqrt(V[i, i]))), n=N)
            for i, k in enumerate(x)}

res = {"models": {}}
def show(name, r, k):
    v = r[k]; say(f"  {name:<52} {v['b']:+.4f}  (se {v['se']:.4f}, p={v['p']:.3f}, n={v['n']})"); res["models"][name] = v
CN = ["minute_n", "score_diff_n", "poss_n", "dur_n"]; C0 = ["minute", "score_diff", "poss", "dur"]
for x, lab in [("coverage360", "combined marking"), ("off_mark", "off-ball marking"), ("on_mark", "on-ball crowding")]:
    say(f"\n{lab.capitalize()} on the hub, per 1 SD (within team-match):")
    for y, lag, nm in [("hub_share", None, "hub share, same window"), ("next2_share", None, "2nd+3rd share, same window"),
                       ("npxg", None, "team npxG, same window"), ("hub_share_n", "hub_share", "hub share, next window"),
                       ("next2_share_n", "next2_share", "2nd+3rd share, next window"),
                       ("npxg_n", "npxg", "team npxG, next window"), ("shots_n", "shots", "team shots, next window")]:
        show(f"[{lab}] {nm}", within(W, y, [x], C0 if lag is None else [lag] + CN), x)
say("\nPlacebo, the same marking measured on the 5th-ranked connector:")
show("[placebo] his share, same window", within(W, "plc_share", ["plc_coverage360"], C0), "plc_coverage360")
show("[placebo] his share, next window", within(W, "plc_share_n", ["plc_coverage360"], ["plc_share"] + CN), "plc_coverage360")
show("[placebo] team npxG, next window", within(W, "npxg_n", ["plc_coverage360"], ["npxg"] + CN), "plc_coverage360")
say("\nTournaments only (national teams, several matches per team):")
TW = W[~W.comp.isin(["11_90", "7_108", "7_235", "9_281"])]
show("[tournaments] hub share, next window", within(TW, "hub_share_n", ["coverage360"], ["hub_share"] + CN), "coverage360")
show("[tournaments] team npxG, next window", within(TW, "npxg_n", ["coverage360"], ["npxg"] + CN), "coverage360")
say("\nWindows by competition: " + ", ".join(f"{COMPNAME.get(c, c)} {n}" for c, n in W.comp.value_counts().items()))
open(os.path.join(OUT, "coverage360.txt"), "w").write("\n".join(log) + "\n")
json.dump(res, open(os.path.join(OUT, "coverage360.json"), "w"), indent=1)
