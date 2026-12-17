"""Step 7: the two tests a network journal will ask for.

A. Simulated removal vs real removal. For every sending-off in both datasets:
     pre     the team's passing network from kick-off to the card (11 players)
     static  the same network with the sent-off player deleted (what robustness studies simulate)
     post    the team's real network from the card to the end of the analysed period (10 players)
   Edge weight = completed passes per 90 minutes between two players. Metrics:
     pass rate        passes per 90 (static prediction: lose exactly the passes he was part of)
     efficiency       weighted directed global efficiency, distance = 1 / weight
     connectivity     algebraic connectivity (Fiedler value) of the symmetrised weight graph
   Change = metric / pre metric - 1. Questions: how far does reality fall short of (or beat) the
   static prediction, and does the static prediction rank the dismissals by real damage
   (slope of actual on predicted: 1 = static model right, 0 = no information)?
B. Equivalence tests (TOST) for the headline hub effect, pooled, 90% CIs. Bounds as shares of
   the average net loss, and one bound taken from the static model itself: the pass-rate loss a
   1 SD more central player should cause if the network did not adapt.
Writes output/paper_tests.txt and output/paper_tests.json.
With EXT=1 in the environment, also pools the extended StatsBomb sample (output/statsbomb_x:
tournaments, women's leagues, ISL, NWSL) and writes output/paper_tests_all.*
"""
import os, json, pickle, heapq
import numpy as np, pandas as pd, statsmodels.formula.api as smf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output")
log, res = [], {}
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.append(s)

MW = pickle.load(open(os.path.join(ROOT, "data", "derived", "matches.pkl"), "rb"))
MS = pickle.load(open(os.path.join(ROOT, "data", "derived", "sb_matches.pkl"), "rb"))
cols = ["matchId", "teamId", "playerId", "role", "card_min", "score_diff", "home", "kind", "post_min", "hub", "star",
        "attack_change", "defence_change", "net_change", "passes_change_pct"]
w = pd.read_csv(os.path.join(OUT, "analysis_sample.csv"))[cols].assign(dataset="wyscout")
s = pd.read_csv(os.path.join(OUT, "statsbomb", "analysis_sample.csv"))[cols].assign(dataset="statsbomb")
EXT = os.environ.get("EXT") == "1"
parts = [w, s]
if EXT:
    MX = pickle.load(open(os.path.join(ROOT, "data", "derived", "sb_matches_x.pkl"), "rb"))
    x = pd.read_csv(os.path.join(OUT, "statsbomb_x", "analysis_sample.csv"))[cols].assign(dataset="statsbomb_x")
    x["comp"] = pd.read_csv(os.path.join(OUT, "statsbomb_x", "analysis_sample.csv"))["comp"]
    parts.append(x)
d = pd.concat(parts, ignore_index=True)
TAG = "_all" if EXT else ""
d["second_yellow"] = (d.kind == "second_yellow").astype(int)
d["cl"] = d.dataset + "_" + d.teamId.astype(str)

def graph(P, minutes):
    W = {}
    for _, _, a, b in P:
        if a is None or b is None or a == b: continue
        W[(a, b)] = W.get((a, b), 0) + 1
    f = 90.0 / max(minutes, 1e-9)
    return {k: v * f for k, v in W.items()}

def nodes(G): return sorted({a for a, _ in G} | {b for _, b in G})

def efficiency(G):
    N = nodes(G); n = len(N)
    if n < 2: return np.nan
    adj = {u: [] for u in N}
    for (a, b), wt in G.items(): adj[a].append((b, 1.0 / wt))
    tot = 0.0
    for s_ in N:
        dist = {s_: 0.0}; pq = [(0.0, s_)]
        while pq:
            dd, u = heapq.heappop(pq)
            if dd > dist.get(u, np.inf): continue
            for v, c in adj[u]:
                if dd + c < dist.get(v, np.inf): dist[v] = dd + c; heapq.heappush(pq, (dd + c, v))
        tot += sum(1.0 / x for v, x in dist.items() if v != s_)
    v = tot / (n * (n - 1))
    return v if v > 0 else np.nan

def fiedler(G):
    N = nodes(G); n = len(N)
    if n < 3: return np.nan
    ix = {u: i for i, u in enumerate(N)}; A = np.zeros((n, n))
    for (a, b), wt in G.items(): A[ix[a], ix[b]] += wt; A[ix[b], ix[a]] += wt
    L = np.diag(A.sum(1)) - A
    v = float(np.sort(np.linalg.eigvalsh(L))[1])
    return v if v > 1e-9 else np.nan

def drop(G, p): return {k: v for k, v in G.items() if p not in k}

rows, lagcheck = [], []
for r in d.itertuples():
    M = MW if r.dataset == "wyscout" else MS if r.dataset == "statsbomb" else MX
    m = M[r.matchId]; tc = r.card_min * 60; te = tc + r.post_min * 60
    own = [c for c in m["cards"] if c[2] == r.playerId]
    if own: lagcheck.append(abs(own[0][0] - tc)); te = own[0][0] + (te - tc); tc = own[0][0]
    P = [p for p in m["passes"] if p[1] == r.teamId]
    pre = [p for p in P if p[0] < tc]; post = [p for p in P if tc <= p[0] < te]
    Gpre, Gpost = graph(pre, tc / 60), graph(post, r.post_min)
    Gst = drop(Gpre, r.playerId)
    rate = lambda G: sum(G.values())
    e0, es, ep = efficiency(Gpre), efficiency(Gst), efficiency(Gpost)
    f0, fs, fp = fiedler(Gpre), fiedler(Gst), fiedler(Gpost)
    nrm = lambda G: {k: v / sum(G.values()) for k, v in G.items()} if G else G
    n0, ns, npst = efficiency(nrm(Gpre)), efficiency(nrm(Gst)), efficiency(nrm(Gpost))
    rows.append(dict(idx=r.Index, l_pre_rate=np.log(rate(Gpre)), l_st_rate=np.log(max(rate(Gst), 1e-9)), l_post_rate=np.log(max(rate(Gpost), 1e-9)),
                     l_pre_eff=np.log(e0), l_st_eff=np.log(es), l_post_eff=np.log(ep),
                     l_pre_shape=np.log(n0), l_st_shape=np.log(ns), l_post_shape=np.log(npst),
                     l_pre_conn=np.log(f0), l_st_conn=np.log(fs), l_post_conn=np.log(fp), pred_rate=rate(Gst) / rate(Gpre) - 1, act_rate=rate(Gpost) / rate(Gpre) - 1,
                     pred_eff=es / e0 - 1, act_eff=ep / e0 - 1, pred_conn=fs / f0 - 1, act_conn=fp / f0 - 1,
                     pred_shape=ns / n0 - 1, act_shape=npst / n0 - 1,
                     n_pre=len(pre), n_post=len(post)))
X = pd.DataFrame(rows).set_index("idx"); d = d.join(X)
say(f"sendings-off: {len(d)} (" + ", ".join(f"{k} {v}" for k, v in d.dataset.value_counts().items()) + "); card clock check: median |card time - "
    f"recorded card| = {np.median(lagcheck):.1f} s over {len(lagcheck)} matched cards")
d = d[(d.n_pre >= 30) & (d.n_post >= 15)].copy()
say(f"with >= 30 pre-card and >= 15 post-card passes: {len(d)}")

say("\nA. Simulated deletion vs what happened (minutes-weighted means of change vs the pre-card network):")
res["A_means"] = {}
for k, lab in [("rate", "pass rate"), ("eff", "global efficiency"), ("shape", "efficiency, volume removed"), ("conn", "algebraic connectivity")]:
    dd_ = d.dropna(subset=["pred_" + k, "act_" + k])
    pm, am = np.average(dd_["pred_" + k], weights=dd_.post_min), np.average(dd_["act_" + k], weights=dd_.post_min)
    say(f"  {lab:<24} static predicts {pm:+.1%}   real {am:+.1%}")
    res["A_means"][k] = dict(pred=float(pm), act=float(am))

z = lambda v: (v - v.mean()) / v.std()
CT = " + C(role) + card_min + score_diff + home + second_yellow + C(dataset)"
def fit(f, data=None):
    data = d if data is None else data
    import re
    need = [c for c in set(re.findall(r"[A-Za-z_]+", f)) if c in data.columns]
    data = data.dropna(subset=need)
    return smf.wls(f, data=data, weights=data.post_min).fit(cov_type="cluster", cov_kwds={"groups": data.cl})
say("\nDoes the static prediction rank the dismissals by real damage? (slope of real change on predicted change;"
    " 1 = static model right, 0 = no information)")
res["A_slopes"] = {}
for k, lab in [("rate", "pass rate"), ("eff", "efficiency"), ("shape", "efficiency, volume removed"), ("conn", "connectivity")]:
    m = fit(f"act_{k} ~ pred_{k}" + CT); ci = m.conf_int().loc[f"pred_{k}"]
    say(f"  {lab:<14} slope {m.params[f'pred_{k}']:+.2f}  95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]  p={m.pvalues[f'pred_{k}']:.3f}")
    res["A_slopes"][k] = dict(b=float(m.params[f"pred_{k}"]), lo=float(ci[0]), hi=float(ci[1]), p=float(m.pvalues[f"pred_{k}"]))

say("\nSame question without the shared denominator: log(real post) on log(static prediction), controlling log(pre)."
    " 1 = static model right, 0 = no information beyond the pre-card network:")
res["A_logslopes"] = {}
for k, lab in [("rate", "pass rate"), ("eff", "efficiency"), ("shape", "efficiency, volume removed"), ("conn", "connectivity")]:
    m = fit(f"l_post_{k} ~ l_st_{k} + l_pre_{k}" + CT); ci = m.conf_int().loc[f"l_st_{k}"]
    say(f"  {lab:<28} {m.params[f'l_st_{k}']:+.2f}  95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]  p={m.pvalues[f'l_st_{k}']:.3f}  (n={int(m.nobs)})")
    res["A_logslopes"][k] = dict(b=float(m.params[f"l_st_{k}"]), lo=float(ci[0]), hi=float(ci[1]), p=float(m.pvalues[f"l_st_{k}"]))

say("\nDoes the static prediction forecast the real cost in chances? (per 1 SD of predicted damage; damage = minus change)")
res["A_outcomes"] = {}
for k, lab in [("rate", "pass-rate loss"), ("eff", "efficiency loss"), ("shape", "shape-efficiency loss"), ("conn", "connectivity loss")]:
    d["dmg_" + k] = z(-d["pred_" + k])
    for y in ("net_change", "attack_change"):
        m = fit(f"{y} ~ dmg_{k}" + CT); ci = m.conf_int().loc[f"dmg_{k}"]
        say(f"  predicted {lab:<18} -> {y:<14} {m.params[f'dmg_{k}']:+.3f}  [{ci[0]:+.3f}, {ci[1]:+.3f}]  p={m.pvalues[f'dmg_{k}']:.3f}")
        res["A_outcomes"][f"{k}|{y}"] = dict(b=float(m.params[f"dmg_{k}"]), lo=float(ci[0]), hi=float(ci[1]), p=float(m.pvalues[f"dmg_{k}"]))

# hub score: what the static model says a central player's removal should cost, vs what it cost
say("\nPer 1 SD of the hub score (pooled):")
for y, lab in [("pred_rate", "static-predicted pass-rate change"), ("act_rate", "real pass-rate change"),
               ("pred_eff", "static-predicted efficiency change"), ("act_eff", "real efficiency change"),
               ("pred_shape", "static-predicted shape-efficiency change"), ("act_shape", "real shape-efficiency change")]:
    m = fit(f"{y} ~ hub" + CT); ci = m.conf_int().loc["hub"]
    say(f"  {lab:<36} {m.params['hub']:+.3f}  [{ci[0]:+.3f}, {ci[1]:+.3f}]  p={m.pvalues['hub']:.3g}")
    res.setdefault("A_hub", {})[y] = dict(b=float(m.params["hub"]), lo=float(ci[0]), hi=float(ci[1]), p=float(m.pvalues["hub"]))


say("\nPooled headline models (per 1 SD, 95% CI, clustered by team-season):")
res["pooled"] = {}
for y in ("attack_change", "defence_change", "net_change", "passes_change_pct"):
    m = fit(f"{y} ~ hub + star" + CT); ci = m.conf_int()
    say(f"  {y:<18} hub {m.params['hub']:+.3f} [{ci.loc['hub',0]:+.3f},{ci.loc['hub',1]:+.3f}] p={m.pvalues['hub']:.3f} | "
        f"star {m.params['star']:+.3f} [{ci.loc['star',0]:+.3f},{ci.loc['star',1]:+.3f}] p={m.pvalues['star']:.3f}  (n={int(m.nobs)})")
    res["pooled"][y] = {k: dict(b=float(m.params[k]), lo=float(ci.loc[k, 0]), hi=float(ci.loc[k, 1]), p=float(m.pvalues[k])) for k in ("hub", "star")}
if EXT:
    d["women"] = d.get("comp", pd.Series(index=d.index, dtype=object)).fillna("").str.contains("Women|NWSL|Liga F|Frauen", regex=True).astype(int)
    d["women"] = d.women.where(d.dataset == "statsbomb_x", 0)
    for y in ("net_change", "attack_change"):
        m = fit(f"{y} ~ hub * women + star" + CT)
        say(f"  hub x women's football ({y}): {m.params['hub:women']:+.3f} p={m.pvalues['hub:women']:.3f}  (women's cards: {int(d.women.sum())})")
        m = fit(f"{y} ~ hub * C(dataset) + star" + CT)
        ks = [k for k in m.params.index if k.startswith("hub:")]
        say(f"  hub x dataset ({y}): " + ", ".join(f"{k.split('T.')[-1].rstrip(']')} {m.params[k]:+.3f} (p={m.pvalues[k]:.3f})" for k in ks))

# ---------- B. equivalence tests ----------
say("\nB. Equivalence tests (TOST, alpha 0.05, so 90% CIs), pooled, per 1 SD of the hub score.")
say("   Harm = a more central player's removal costing MORE (negative net/attack change, larger pass-rate drop).")
avg = float(np.average(d.net_change, weights=d.post_min))
res["B"] = {"avg_net": avg}
for y in ("net_change", "attack_change"):
    m = fit(f"{y} ~ hub + star" + CT); b, se = m.params["hub"], m.bse["hub"]
    lo90, hi90 = b - 1.645 * se, b + 1.645 * se
    sym = max(abs(lo90), abs(hi90)); harm = -lo90
    say(f"  {y}: hub {b:+.3f} (se {se:.3f}), 90% CI [{lo90:+.3f}, {hi90:+.3f}]")
    say(f"     equivalent to zero within +/-{sym:.3f} = +/-{sym / abs(avg):.0%} of the average net loss ({avg:+.2f} npxG/90)")
    say(f"     one-sided: rules out harm larger than {harm:.3f} per SD = {harm / abs(avg):.0%} of the average loss")
    for frac in (0.10, 0.15, 0.20, 0.25):
        bnd = frac * abs(avg); ok = (lo90 > -bnd) and (hi90 < bnd)
        say(f"     bound +/-{frac:.0%} of the average loss ({bnd:.3f}): {'equivalent' if ok else 'not shown'}")
    res["B"][y] = dict(b=float(b), se=float(se), lo90=float(lo90), hi90=float(hi90), sym_bound=float(sym), harm_bound=float(harm))
# static-model bound in pass-rate units
ms = fit("pred_rate ~ hub" + CT); ma = fit("act_rate ~ hub" + CT)
S = ms.params["hub"]; b, se = ma.params["hub"], ma.bse["hub"]; lo90, hi90 = b - 1.645 * se, b + 1.645 * se
say(f"\n  Static-model bound: deleting a player 1 SD more central should cut the pass rate by {S:+.3f} more"
    f" ({S:+.1%} points). Real effect {b:+.3f}, 90% CI [{lo90:+.3f}, {hi90:+.3f}].")
for frac in (1.0, 0.5, 0.25):
    say(f"     reject an effect at least {frac:.0%} of the static prediction ({frac * S:+.3f})? "
        f"{'yes' if lo90 > frac * S else 'no'} (one-sided, alpha 0.05)")
res["B"]["static_bound"] = dict(static=float(S), real=float(b), lo90=float(lo90), hi90=float(hi90))
open(os.path.join(OUT, f"paper_tests{TAG}.txt"), "w", encoding="utf-8").write("\n".join(log) + "\n")
json.dump(res, open(os.path.join(OUT, f"paper_tests{TAG}.json"), "w"), indent=1)
d.to_csv(os.path.join(OUT, f"paper_tests{TAG}_sample.csv"), index=False)
