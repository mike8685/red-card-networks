"""EXTENDED sample (output/statsbomb_x): same code as sb_04_analyze.py on sb_matches_x.pkl."""
"""StatsBomb replication of step 4 (identical models; star = z(npxG/90) + z(xA/90)).

Step 4: does the sent-off player's network centrality predict what his team loses?

Sample   first sending-off in a match, outfield player, >= 10 minutes of play left,
         player has >= 270 other minutes that season (so a leave-one-out centrality exists).
Outcome  change against the 11v11 expectation built from both teams' other matches:
           attack_change   = post-card npxG for /90 minus expected      (negative = worse)
           defence_change  = post-card npxG against /90 minus expected  (positive = worse)
           net_change      = attack_change - defence_change
           shots_change, passes_change_pct (pass volume against the team's own 11v11 norm)
Predictors (leave-one-out season values, standardised inside the sample)
           hub  = mean of z(pass share), z(betweenness), z(pagerank)   "gets the ball most"
           flow = share of shot-ending moves he passed in (Duch-style flow centrality)
           star = mean of z(npxG/90), z(PlayeRank)                      "the dangerous one"
Model    weighted least squares, weight = minutes left, standard errors clustered by team,
         controls: position, minute of card, score at the card, home, second yellow.
Writes output/results.json and output/results.txt
"""
import os, json, sys
import numpy as np, pandas as pd, statsmodels.formula.api as smf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output", "statsbomb_x")
p = pd.read_csv(os.path.join(OUT, "dismissal_panel.csv"))
log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.append(s)

n0 = len(p)
s = p[(p.role != "Goalkeeper") & (p.post_min >= 10) & p.s_pass_share_z.notna() & p.exp_npxg_for90.notna()].copy()
say(f"first sendings-off: {n0}; outfield: {(p.role != 'Goalkeeper').sum()}; >=10 min left: "
    f"{((p.role != 'Goalkeeper') & (p.post_min >= 10)).sum()}; analysis sample: {len(s)}")

z = lambda v: (v - v.mean()) / v.std()
def build(d, pref="s_"):
    d = d.copy()
    d["hub"] = z((z(d[pref + "pass_share_z"]) + z(d[pref + "betweenness_z"]) + z(d[pref + "pagerank_z"])) / 3)
    d["flow"] = z(d[pref + "flow_z"])
    d["star"] = z((z(d[pref + "npxg90"]) + z(d[pref + "xa90"])) / 2)
    for k in ("pass_share_z", "betweenness_z", "pagerank_z", "npxg90", "xa90"):
        d["x_" + k] = z(d[pref + k])
    return d
s = build(s)
s["second_yellow"] = (s.kind == "second_yellow").astype(int)
CTRL = " + C(role) + card_min + score_diff + home + second_yellow"

def fit(dv, rhs, d=s, ctrl=CTRL):
    m = smf.wls(f"{dv} ~ {rhs}{ctrl}", data=d, weights=d.post_min).fit(
        cov_type="cluster", cov_kwds={"groups": d.teamId})
    return m
def row(m, k):
    ci = m.conf_int().loc[k]
    return dict(b=float(m.params[k]), se=float(m.bse[k]), p=float(m.pvalues[k]), lo=float(ci[0]), hi=float(ci[1]))

res = dict(n=len(s), weighted_means={}, models={}, single={}, terciles={}, checks={})
w = s.post_min
for k in ("attack_change", "defence_change", "net_change", "shots_change", "passes_change_pct"):
    res["weighted_means"][k] = float(np.average(s[k], weights=w))
say("\nAverage effect of a sending-off (minutes-weighted):",
    {k: round(v, 3) for k, v in res["weighted_means"].items()})
say("expected npxG for/90 at 11v11:", round(np.average(s.exp_npxg_for90, weights=w), 3),
    " after the card:", round(np.average(s.post_npxg_for90, weights=w), 3))
say("hub vs star correlation in sample:", round(s.hub.corr(s.star), 3), " hub vs flow:", round(s.hub.corr(s.flow), 3))

say("\n=== Head-to-head: hub and star in the same model (coef per 1 SD) ===")
for dv in ("attack_change", "defence_change", "net_change", "shots_change", "passes_change_pct"):
    m = fit(dv, "hub + star")
    res["models"][dv] = dict(hub=row(m, "hub"), star=row(m, "star"), r2=float(m.rsquared))
    h, st = res["models"][dv]["hub"], res["models"][dv]["star"]
    say(f"{dv:18s} hub {h['b']:+.3f} [{h['lo']:+.3f},{h['hi']:+.3f}] p={h['p']:.3f} | "
        f"star {st['b']:+.3f} [{st['lo']:+.3f},{st['hi']:+.3f}] p={st['p']:.3f} | R2={m.rsquared:.3f}")

say("\n=== One measure at a time (attack_change / net_change / passes_change_pct) ===")
for k in ("hub", "flow", "star", "x_pass_share_z", "x_betweenness_z", "x_pagerank_z", "x_npxg90", "x_xa90"):
    res["single"][k] = {}
    line = f"{k:16s}"
    for dv in ("attack_change", "net_change", "passes_change_pct"):
        d = s[s[k].notna()]
        m = fit(dv, k, d); r = row(m, k); res["single"][k][dv] = r
        line += f" | {dv[:6]} {r['b']:+.3f} (p={r['p']:.3f})"
    say(line)

say("\n=== Thirds of the sample (minutes-weighted mean change) ===")
for k in ("hub", "star"):
    s[k + "_t"] = pd.qcut(s[k], 3, labels=["low", "mid", "high"])
    res["terciles"][k] = {}
    for t, d in s.groupby(k + "_t", observed=True):
        r = dict(n=len(d), attack=float(np.average(d.attack_change, weights=d.post_min)),
                 net=float(np.average(d.net_change, weights=d.post_min)),
                 passes=float(np.average(d.passes_change_pct, weights=d.post_min)),
                 defence=float(np.average(d.defence_change, weights=d.post_min)))
        res["terciles"][k][t] = r
        say(f"{k:5s} {t:5s} n={r['n']:3d} attack {r['attack']:+.3f} defence {r['defence']:+.3f} net {r['net']:+.3f} passes {r['passes']:+.1%}")

# ---------------------------------------------------------------- checks
say("\n=== Checks ===")
# 1 permutation test: shuffle hub within position
rng = np.random.default_rng(7)
def perm_p(dv, k="hub", n=2000):
    obs = fit(dv, "hub + star").params[k]; cnt = 0
    d = s.copy()
    for _ in range(n):
        d[k] = s.groupby("role")[k].transform(lambda v: rng.permutation(v.values))
        if abs(fit(dv, "hub + star", d).params[k]) >= abs(obs): cnt += 1
    return (cnt + 1) / (n + 1)
for dv in ("attack_change", "passes_change_pct"):
    res["checks"]["perm_p_hub_" + dv] = perm_p(dv)
    say(f"permutation p (hub, {dv}): {res['checks']['perm_p_hub_' + dv]:.4f}")
# 2 placebo: a random team-mate who stayed on
pl = s[s.placebo_s_pass_share_z.notna() & s.placebo_s_xa90.notna()].copy()
pl = build(pl, "placebo_s_")
for dv in ("attack_change", "passes_change_pct"):
    m = fit(dv, "hub + star", pl); r = row(m, "hub"); res["checks"]["placebo_hub_" + dv] = r
    say(f"placebo team-mate hub -> {dv}: {r['b']:+.3f} p={r['p']:.3f} (n={len(pl)})")
# 3 robustness variants on the headline attack model
variants = {
    "card between min 15 and 80": s[(s.card_min >= 15) & (s.card_min <= 80)],
    "only one sending-off in match": s[s.n_cards_in_match == 1],
    "no penalty at the card": s[~s.penalty_within_3min],
    "straight reds only": s[s.kind == "red"],
    "second yellows only": s[s.kind == "second_yellow"],
    ">=20 min left": s[s.post_min >= 20],
    "starters only": s[s.started],
}
for name, d in variants.items():
    d = build(d); d["second_yellow"] = (d.kind == "second_yellow").astype(int)
    ctrl = CTRL.replace(" + second_yellow", "") if d.second_yellow.nunique() == 1 else CTRL
    out = {}
    for dv in ("attack_change", "passes_change_pct"):
        m = fit(dv, "hub + star", d, ctrl); out[dv] = dict(hub=row(m, "hub"), star=row(m, "star"))
    res["checks"][name] = dict(n=len(d), **out)
    say(f"{name:30s} n={len(d):3d} attack: hub {out['attack_change']['hub']['b']:+.3f} (p={out['attack_change']['hub']['p']:.3f}) "
        f"star {out['attack_change']['star']['b']:+.3f} (p={out['attack_change']['star']['p']:.3f}) | "
        f"passes: hub {out['passes_change_pct']['hub']['b']:+.3f} (p={out['passes_change_pct']['hub']['p']:.3f})")
# 4 with goalkeepers, unweighted, in-match centrality instead of season
g = p[(p.post_min >= 10) & p.s_pass_share_z.notna() & p.s_xa90.notna()].copy(); g = build(g)
g["second_yellow"] = (g.kind == "second_yellow").astype(int)
m = fit("attack_change", "hub + star", g); say(f"incl. goalkeepers n={len(g)}: hub {m.params['hub']:+.3f} (p={m.pvalues['hub']:.3f})")
m = smf.ols("attack_change ~ hub + star" + CTRL, data=s).fit(cov_type="cluster", cov_kwds={"groups": s.teamId})
say(f"unweighted OLS: hub {m.params['hub']:+.3f} (p={m.pvalues['hub']:.3f}) star {m.params['star']:+.3f} (p={m.pvalues['star']:.3f})")
im = s[s.m_pass_share_z.notna() & (s.pre_min >= 20)].copy()
im["hub_m"] = z((z(im.m_pass_share_z) + z(im.m_betweenness_z) + z(im.m_pagerank_z)) / 3)
for dv in ("attack_change", "passes_change_pct"):
    m = fit(dv, "hub_m + star", im)
    res["checks"]["in_match_hub_" + dv] = row(m, "hub_m")
    say(f"same-match centrality (card after min 20, n={len(im)}) -> {dv}: {m.params['hub_m']:+.3f} (p={m.pvalues['hub_m']:.3f})")
say("season vs same-match hub correlation:", round(im.hub.corr(im.hub_m), 3))
# 5 interaction with position
m = fit("attack_change", "hub * C(role) + star", s, CTRL.replace(" + C(role)", ""))
say("hub slope by position (attack):", {k: round(v, 3) for k, v in m.params.items() if "hub" in k})

# ---------------------------------------------------------------- 'Braess' cases
b = s[(s.hub_t == "high") & (s.post_min >= 25) & (s.net_change > 0)].sort_values("net_change", ascending=False)
say(f"\nHigh-hub sendings-off with >=25 min left: {((s.hub_t == 'high') & (s.post_min >= 25)).sum()}; team did better than expected after: {len(b)}")
say(f"Low-hub equivalents: {((s.hub_t == 'low') & (s.post_min >= 25)).sum()}; did better: {((s.hub_t == 'low') & (s.post_min >= 25) & (s.net_change > 0)).sum()}")
for _, r in b.head(8).iterrows():
    say(f"  {r.player} ({r.team}) | {r.label} | min {r.card_min:.0f} | net {r.net_change:+.2f} npxG/90")
res["braess"] = b[["player", "team", "label", "card_min", "post_min", "net_change", "attack_change"]].head(15).to_dict("records")

s.to_csv(os.path.join(OUT, "analysis_sample.csv"), index=False)
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)
open(os.path.join(OUT, "results.txt"), "w", encoding="utf-8").write("\n".join(log))
