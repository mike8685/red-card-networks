"""Coverage study, steps 2-3: do teams reroute when their hub is covered, and does that
explain the red-card null?

Hub      per team-match, the starter with the highest leave-one-out season hub score
         (mean of pass-share, betweenness and PageRank z, other matches only, >= 270 min).
Windows  10-minute blocks of match clock while 11v11 (before the first sending-off) and the
         hub is on the pitch; blocks shorter than 5 minutes are dropped.
Coverage in window w (opponent's treatment of the hub):
         press_share  share of the hub's on-ball actions made under pressure
         fail_share   share of passes aimed at the hub that failed
         target_share share of all opponent pressures in w aimed at the hub
         coverage     z-mean of press_share and fail_share (target_share as alternative)
Outcomes in the NEXT window w+1 (so a failed pass in w can't mechanically lower w's share):
         hub_share    hub's share of team completed-pass receipts
         next2_share  share received by the team's 2nd and 3rd ranked connectors
         hhi          concentration of receipts among the team's players
         npxg, shots, passes (team, per window)
Model    within (team-match) estimator, controls: outcome in w, minute, score difference at
         start of w+1, team possession share in w+1; SE clustered by team.
Step 3   per team-season rerouting slope (hub_share_{w+1} on coverage_w, matches other than
         the dismissal match, shrunk to the league mean), used to moderate the red-card loss.
Writes output/statsbomb/coverage_windows.csv, coverage.txt, coverage.json
"""
import os, json, pickle
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output", "statsbomb")
M = pickle.load(open(os.path.join(ROOT, "data", "derived", "sb_cov.pkl"), "rb"))
pm = pd.read_csv(os.path.join(OUT, "player_match.csv"))
log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.append(s)

# ---------- leave-one-out season hub score ----------
pm["hubraw"] = pm[["pass_share_z", "betweenness_z", "pagerank_z"]].mean(axis=1)
pm["w"] = pm["on_sec"] / 60.0
pm["wx"] = pm.w * pm.hubraw
g = pm.groupby(["comp", "teamId", "playerId"])[["w", "wx"]].transform("sum")
pm["loo_min"] = g.w - pm.w
pm["loo_hub"] = (g.wx - pm.wx) / pm.loo_min.replace(0, np.nan)
pm.loc[pm.loo_min < 270, "loo_hub"] = np.nan
pm.loc[pm.role == "Goalkeeper", "loo_hub"] = np.nan
loo = {(r.matchId, r.teamId, r.playerId): r.loo_hub for r in pm.itertuples() if pd.notna(r.loo_hub)}

WIN = 600.0
rows = []
for mid, m in M.items():
    first_card = min([c[0] for c in m["cards"]], default=m["duration"])
    goals = [(s[0], s[1]) for s in m["shots"] if s[5]] + \
            [(t, tm) for t, tm in m["owngoals"]]
    for T in (m["home"], m["away"]):
        O = m["away"] if T == m["home"] else m["home"]
        starters = m["lineups"].get(T, [])
        ranked = sorted([p for p in starters if (mid, T, p) in loo], key=lambda p: -loo[(mid, T, p)])
        if len(ranked) < 5: continue
        hub, nxt, plc = ranked[0], ranked[1:3], ranked[4]
        off = [t for t, tm, out, _ in m["subs"] if tm == T and out == hub]
        end = min(first_card, off[0] if off else m["duration"], m["duration"])
        # pre-sort per event list
        rec = [r for r in m["receipts"] if r[1] == T]
        pas = [p for p in m["passes"] if p[1] == T]
        opp_pas = [p for p in m["passes"] if p[1] == O]
        onb = [o for o in m["onball"] if o[1] == T]
        prs = [p for p in m["pressures"] if p[1] == O]
        sh = [s for s in m["shots"] if s[1] == T]
        k = 0
        while k * WIN + 300 <= end:
            a, b = k * WIN, min((k + 1) * WIN, end)
            inw = lambda L: [x for x in L if a <= x[0] < b]
            R, P, OP, OB, PR, S = inw(rec), inw(pas), inw(opp_pas), inw(onb), inw(prs), inw(sh)
            comp_rec = [p for p in P if p[4] and p[3] is not None]
            n = len(comp_rec)
            cnt = {}
            for p in comp_rec: cnt[p[3]] = cnt.get(p[3], 0) + 1
            hub_ob = [o for o in OB if o[2] == hub]
            plc_ob = [o for o in OB if o[2] == plc]
            aimed = [p for p in P if p[3] == hub]
            aimed_plc = [p for p in P if p[3] == plc]
            gf = sum(1 for t, tm in goals if t < a and tm == T); ga = sum(1 for t, tm in goals if t < a and tm != T)
            rows.append(dict(
                matchId=mid, comp=m["comp"], teamId=T, hub=hub, win=k, minute=a / 60, dur=(b - a) / 60,
                n_rec=n, hub_rec=cnt.get(hub, 0), next2_rec=sum(cnt.get(p, 0) for p in nxt),
                opp_pr=len(PR), opp_pr_hub=sum(1 for p in PR if p[3] == hub),
                hub_up=sum(o[3] for o in hub_ob), aimed_n=len(aimed), aimed_fail=sum(1 for p in aimed if not p[4]),
                opp=O, opp_npxg=sum(s[3] for s in [x for x in m['shots'] if x[1] == O and a <= x[0] < b] if not s[4]),
                hub_share=cnt.get(hub, 0) / n if n else np.nan,
                next2_share=sum(cnt.get(p, 0) for p in nxt) / n if n else np.nan,
                plc_share=cnt.get(plc, 0) / n if n else np.nan,
                hhi=sum((v / n) ** 2 for v in cnt.values()) if n else np.nan,
                hub_onball=len(hub_ob),
                press_share=np.mean([o[3] for o in hub_ob]) if hub_ob else np.nan,
                fail_share=np.mean([not p[4] for p in aimed]) if aimed else np.nan,
                target_share=sum(1 for p in PR if p[3] == hub) / len(PR) if PR else np.nan,
                plc_press_share=np.mean([o[3] for o in plc_ob]) if plc_ob else np.nan,
                plc_fail_share=np.mean([not p[4] for p in aimed_plc]) if aimed_plc else np.nan,
                npxg=sum(s[3] for s in S if not s[4]), shots=len(S),
                passes=sum(1 for p in P if p[4]),
                poss=sum(1 for p in P if p[4]) / max(1, sum(1 for p in P if p[4]) + sum(1 for p in OP if p[4])),
                score_diff=gf - ga))
            k += 1
W = pd.DataFrame(rows)
say(f"team-matches with a hub: {W.groupby(['matchId','teamId']).ngroups}; windows: {len(W)}")
z = lambda v: (v - v.mean()) / v.std()
W["coverage"] = z((z(W.press_share) + z(W.fail_share)) / 2)
W["coverage_t"] = z(W.target_share)
W["plc_coverage"] = z((z(W.plc_press_share) + z(W.plc_fail_share)) / 2)
W = W.sort_values(["matchId", "teamId", "win"])
gk = W.groupby(["matchId", "teamId"])
for c in ("hub_share", "next2_share", "plc_share", "hhi", "npxg", "shots", "passes", "poss", "score_diff", "minute", "dur"):
    W[c + "_n"] = gk[c].shift(-1)
W["gid"] = W.matchId.astype(str) + "_" + W.teamId.astype(str)
W.to_csv(os.path.join(OUT, "coverage_windows.csv"), index=False)
say(f"mean hub receipt share {W.hub_share.mean():.3f}; mean press share on hub {W.press_share.mean():.3f}; "
    f"mean fail share into hub {W.fail_share.mean():.3f}; mean pressure-target share {W.target_share.mean():.3f}")

# ---------- within estimator with clustered SE ----------
def within(d, y, x, ctrl, g="gid", cl="teamId"):
    cols = [y] + x + ctrl
    d = d.dropna(subset=cols).copy()
    d = d[d.groupby(g)[y].transform("size") >= 2]
    dm = d[cols] - d.groupby(g)[cols].transform("mean")
    ctrl = [c for c in ctrl if dm[c].std() > 1e-12]
    X = dm[x + ctrl].values; Y = dm[y].values
    XtX = np.linalg.inv(X.T @ X); b = XtX @ X.T @ Y; e = Y - X @ b
    meat = np.zeros((X.shape[1], X.shape[1]))
    for _, idx in d.groupby(cl).indices.items():
        s = X[idx].T @ e[idx]; meat += np.outer(s, s)
    G = d[cl].nunique(); N = len(d); K = X.shape[1] + d[g].nunique()
    V = XtX @ meat @ XtX * G / (G - 1) * (N - 1) / max(N - K, 1)
    se = np.sqrt(np.diag(V)); from scipy.stats import norm
    out = {}
    for i, k in enumerate(x):
        out[k] = dict(b=float(b[i]), se=float(se[i]), p=float(2 * norm.sf(abs(b[i] / se[i]))), n=N)
    return out

res = {"n_windows": int(len(W)), "models": {}}
def show(name, r, k, scale=1.0, unit=""):
    v = r[k]; say(f"  {name:<46} {v['b']*scale:+.4f}{unit}  (se {v['se']*scale:.4f}, p={v['p']:.3f}, n={v['n']})")
    res["models"][name] = v

C = ["minute_n", "score_diff_n", "poss_n", "dur_n"]
say("\nA. Coverage in window w -> next window (per 1 SD of coverage, within team-match):")
for y, lag, lab in [("hub_share_n", "hub_share", "hub share of receipts (w+1)"),
                    ("next2_share_n", "next2_share", "2nd+3rd connectors' share (w+1)"),
                    ("hhi_n", "hhi", "receipt concentration HHI (w+1)"),
                    ("passes_n", "passes", "team completed passes (w+1)"),
                    ("shots_n", "shots", "team shots (w+1)"),
                    ("npxg_n", "npxg", "team npxG (w+1)")]:
    show(lab, within(W, y, ["coverage"], [lag] + C), "coverage")

say("\nB. Same, coverage = share of opponent pressures aimed at the hub:")
for y, lag, lab in [("hub_share_n", "hub_share", "hub share (w+1) [target measure]"),
                    ("npxg_n", "npxg", "team npxG (w+1) [target measure]")]:
    show(lab, within(W, y, ["coverage_t"], [lag] + C), "coverage_t")

say("\nC. Placebo: the same treatment aimed at the 5th-ranked connector:")
show("5th connector share (w+1) on his own coverage", within(W, "plc_share_n", ["plc_coverage"], ["plc_share"] + C), "plc_coverage")
show("team npxG (w+1) on 5th connector coverage", within(W, "npxg_n", ["plc_coverage"], ["npxg"] + C), "plc_coverage")

say("\nD. Robustness (hub share and npxG, w+1):")
mid = W[(W.minute >= 10) & (W.minute_n <= 80)]
show("hub share, minutes 10-80 only", within(mid, "hub_share_n", ["coverage"], ["hub_share"] + C), "coverage")
show("npxG, minutes 10-80 only", within(mid, "npxg_n", ["coverage"], ["npxg"] + C), "coverage")
lv = W[W.score_diff_n == 0]
show("hub share, level score only", within(lv, "hub_share_n", ["coverage"], ["hub_share"] + C), "coverage")
show("npxG, level score only", within(lv, "npxg_n", ["coverage"], ["npxg"] + C), "coverage")
ac = W[W.hub_onball >= 8]
show("hub share, hub has >= 8 touches in w", within(ac, "hub_share_n", ["coverage"], ["hub_share"] + C), "coverage")
# same-window (contemporaneous) for reference
show("same window: npxG on coverage (contemporaneous)", within(W, "npxg", ["coverage"], ["minute", "score_diff", "poss", "dur"]), "coverage")


say("\nF. Components, same window vs next window (per 1 SD; same-window share effects are partly mechanical):")
W["pz"] = z(W.press_share); W["fz"] = z(W.fail_share)
C0 = ["minute", "score_diff", "poss", "dur"]
res["F"] = {}
for x, lab in [("pz", "pressure on hub's touches"), ("fz", "failed passes into hub")]:
    for y, lag in [("hub_share", None), ("next2_share", None), ("npxg", None), ("shots", None),
                   ("hub_share_n", "hub_share"), ("npxg_n", "npxg")]:
        ctl = C0 if lag is None else [lag] + C
        r = within(W, y, [x], ctl)[x]
        nm = f"{lab}: {y.replace('_n', '')} ({'same window' if lag is None else 'next window'})"
        say(f"  {nm:<58} {r['b']:+.4f}  (se {r['se']:.4f}, p={r['p']:.3f})"); res["F"][nm] = r

# magnitude: what a 1 SD coverage shift means
hs = res["models"]["hub share of receipts (w+1)"]["b"]; nx = res["models"]["team npxG (w+1)"]["b"]
say(f"\nScale: 1 SD more coverage moves the hub's next-window share by {hs*100:+.2f} points "
    f"({hs / W.hub_share.mean():+.1%} of his mean {W.hub_share.mean():.3f}); team npxG by "
    f"{nx:+.4f} per window ({nx / W.npxg.mean():+.1%} of the mean {W.npxg.mean():.3f}).")


# ---------- E. between-match design: opponent hub-targeting style ----------
TM = W.groupby(["matchId", "comp", "teamId", "hub", "opp"]).agg(
    mins=("dur", "sum"), n_rec=("n_rec", "sum"), hub_rec=("hub_rec", "sum"), next2_rec=("next2_rec", "sum"),
    opp_pr=("opp_pr", "sum"), opp_pr_hub=("opp_pr_hub", "sum"), hub_ob=("hub_onball", "sum"), hub_up=("hub_up", "sum"),
    aimed_n=("aimed_n", "sum"), aimed_fail=("aimed_fail", "sum"),
    npxg=("npxg", "sum"), opp_npxg=("opp_npxg", "sum")).reset_index()
TM = TM[TM.mins >= 30].copy()
TM["hub_sh"] = TM.hub_rec / TM.n_rec; TM["nx_sh"] = TM.next2_rec / TM.n_rec
TM["tgt"] = TM.opp_pr_hub / TM.opp_pr.replace(0, np.nan)
TM["press_rate"] = TM.opp_pr / TM.mins
TM["hub_up_sh"] = TM.hub_up / TM.hub_ob.replace(0, np.nan)
TM["fail_sh"] = TM.aimed_fail / TM.aimed_n.replace(0, np.nan)
TM["npxg90"] = TM.npxg / TM.mins * 90; TM["opp_npxg90"] = TM.opp_npxg / TM.mins * 90
def loo_mean(df, key, val, wcol):
    df = df.copy(); df["_wv"] = df[val] * df[wcol]
    gs = df.groupby(key)[["_wv", wcol]].transform("sum")
    return (gs["_wv"] - df["_wv"]) / (gs[wcol] - df[wcol]).replace(0, np.nan)
TM["hub_sh_exp"] = loo_mean(TM, ["comp", "teamId", "hub"], "hub_sh", "n_rec")
TM["nx_sh_exp"] = loo_mean(TM, ["comp", "teamId", "hub"], "nx_sh", "n_rec")
TM["tgt_exp_hub"] = loo_mean(TM, ["comp", "teamId", "hub"], "tgt", "mins")   # what this hub usually attracts
TM["tgt_res"] = TM.tgt - TM.tgt_exp_hub
# team attack norm and opponent defence norm (other matches)
TM["team_npxg_exp"] = loo_mean(TM, ["comp", "teamId"], "npxg90", "mins")
# opponent's conceding norm: its matches as 'opp' column
TM["opp_conc_exp"] = loo_mean(TM, ["comp", "opp"], "npxg90", "mins")
# opponent style, measured from the opponent's OTHER matches (where it was the pressing side)
TM["opp_tgt_style"] = loo_mean(TM, ["comp", "opp"], "tgt_res", "mins")
TM["opp_press_style"] = loo_mean(TM, ["comp", "opp"], "press_rate", "mins")
TM["d_hub_sh"] = TM.hub_sh - TM.hub_sh_exp
TM["d_nx_sh"] = TM.nx_sh - TM.nx_sh_exp
TM["d_npxg"] = TM.npxg90 - (TM.team_npxg_exp + TM.opp_conc_exp) / 2
E_ = TM.dropna(subset=["d_hub_sh", "d_npxg", "opp_tgt_style", "opp_press_style", "tgt_res"]).copy()
E_["style_z"] = z(E_.opp_tgt_style); E_["press_z"] = z(E_.opp_press_style)
import statsmodels.formula.api as smf
say(f"\nE. Between matches: opponents that habitually aim their pressure at the hub (style from their other"
    f" matches, net of what each hub usually attracts). Team-matches: {len(E_)}. Per 1 SD of opponent style:")
res["E"] = {}
for y, lab in [("tgt_res", "first stage: pressure share on hub, vs his norm"),
               ("hub_up_sh", "hub's touches under pressure (share)"),
               ("fail_sh", "passes into hub that fail (share)"),
               ("d_hub_sh", "hub receipt share, vs his norm"),
               ("d_nx_sh", "2nd+3rd connectors' share, vs norm"),
               ("d_npxg", "team npxG/90, vs expectation")]:
    mf = smf.wls(f"{y} ~ style_z + press_z + comp", data=E_, weights=E_.mins).fit(
        cov_type="cluster", cov_kwds={"groups": E_.opp})
    say(f"  {lab:<46} {mf.params['style_z']:+.4f}  (se {mf.bse['style_z']:.4f}, p={mf.pvalues['style_z']:.3f})")
    res["E"][lab] = dict(b=float(mf.params["style_z"]), se=float(mf.bse["style_z"]), p=float(mf.pvalues["style_z"]), n=len(E_))
# reduced-form ratio: npxG change per point of hub share lost
say(f"  means: hub share {E_.hub_sh.mean():.3f}, npxG/90 {E_.npxg90.mean():.2f}, pressure share on hub {E_.tgt.mean():.3f}")
TM.to_csv(os.path.join(OUT, "coverage_team_match.csv"), index=False)

# ---------- step 3: rerouting propensity vs red-card loss ----------
a = pd.read_csv(os.path.join(OUT, "analysis_sample.csv"))
def slope(d, y, lag):
    try: return within(d, y, ["coverage"], [lag] + C, cl="gid")["coverage"]
    except Exception: return None
prop = []
for r in a.itertuples():
    d = W[(W.teamId == r.teamId) & (W.comp == r.comp) & (W.matchId != r.matchId)]
    s1, s2 = slope(d, "hub_share_n", "hub_share"), slope(d, "npxg_n", "npxg")
    prop.append(dict(matchId=r.matchId, teamId=r.teamId,
                     reroute_b=-s1["b"] if s1 else np.nan, reroute_se=s1["se"] if s1 else np.nan,
                     fragile_b=-s2["b"] if s2 else np.nan, fragile_se=s2["se"] if s2 else np.nan,
                     n_win=s1["n"] if s1 else 0))
P = pd.DataFrame(prop)
def shrink(b, se):
    mu = np.nanmean(b); tau2 = max(np.nanvar(b) - np.nanmean(se ** 2), 1e-12)
    return mu + tau2 / (tau2 + se ** 2) * (b - mu), tau2
P["reroute"], t1 = shrink(P.reroute_b, P.reroute_se)
P["fragile"], t2 = shrink(P.fragile_b, P.fragile_se)
say(f"\nStep 3: team rerouting propensity (sign flipped: higher = moves the ball away from a covered hub more)."
    f"\n  teams' raw slopes: sd {P.reroute_b.std():.4f}, mean se {P.reroute_se.mean():.4f}; "
    f"between-team signal variance tau2 = {t1:.2e} (reroute), {t2:.2e} (npxG fragility)")
s = a.merge(P, on=["matchId", "teamId"], how="left")
s = s[s.reroute.notna()].copy()
s["reroute_z"] = z(s.reroute); s["fragile_z"] = z(s.fragile)
s["hub_z"] = z(s.hub) if "hub" in s else np.nan
s["second_yellow"] = (s.kind == "second_yellow").astype(int)
import statsmodels.formula.api as smf
CT = " + role + card_min + score_diff + home + second_yellow"
res["step3"] = {}
for f, lab in [("net_change ~ reroute_z" + CT, "net loss ~ rerouting"),
               ("net_change ~ hub_z * reroute_z" + CT, "net loss ~ hub x rerouting"),
               ("attack_change ~ hub_z * reroute_z" + CT, "attack ~ hub x rerouting"),
               ("net_change ~ fragile_z" + CT, "net loss ~ npxG fragility"),
               ("net_change ~ hub_z * fragile_z" + CT, "net loss ~ hub x fragility")]:
    mfit = smf.wls(f, data=s, weights=s.post_min).fit(cov_type="cluster", cov_kwds={"groups": s.teamId})
    say(f"  {lab}  (n={int(mfit.nobs)})")
    for k in [k for k in mfit.params.index if ("reroute" in k or "fragile" in k or k == "hub_z")]:
        say(f"      {k:<22} {mfit.params[k]:+.3f}  (se {mfit.bse[k]:.3f}, p={mfit.pvalues[k]:.3f})")
        res["step3"][f"{lab} | {k}"] = dict(b=float(mfit.params[k]), se=float(mfit.bse[k]), p=float(mfit.pvalues[k]), n=int(mfit.nobs))

open(os.path.join(OUT, "coverage.txt"), "w").write("\n".join(log) + "\n")
json.dump(res, open(os.path.join(OUT, "coverage.json"), "w"), indent=1)
