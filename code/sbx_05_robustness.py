"""EXTENDED sample (output/statsbomb_x): same code as sb_05_robustness.py on sb_matches_x.pkl."""
"""StatsBomb replication of step 5 (fine positions = StatsBomb position names).

Step 5: stress tests of the headline model (attack_change ~ hub + star + controls).

Run after 04_analyze.py. Appends to output/results.txt as a separate block in output/robustness.txt
"""
import os, json
import numpy as np, pandas as pd, statsmodels.formula.api as smf, scipy.stats as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output", "statsbomb_x")
s = pd.read_csv(os.path.join(OUT, "analysis_sample.csv"))
import pickle
from collections import Counter, defaultdict
_pc = defaultdict(Counter)
for m in pickle.load(open(os.path.join(ROOT, "data", "derived", "sb_matches_x.pkl"), "rb")).values():
    for p, pos in m["positions"].items(): _pc[p][pos] += 1
s["rolec"] = s.playerId.map(lambda p: _pc[p].most_common(1)[0][0] if _pc[p] else "unk")
s["state"] = np.sign(s.score_diff).map({-1: "trail", 0: "draw", 1: "lead"})
s["ratio"] = s.post_npxg_for90 / s.exp_npxg_for90
s["did"] = s.post_npxg_for90 - s.pre_npxg_for90
s["did_net"] = (s.post_npxg_for90 - s.post_npxg_against90) - (s.pre_npxg_for90 - s.pre_npxg_against90)
s["post_goals90"] = s.post_npg_for / s.post_min * 90
CT = " + C(role) + card_min + score_diff + home + second_yellow"
log = []

def f(name, dv, rhs, d=s):
    m = smf.wls(f"{dv} ~ {rhs}", data=d, weights=d.post_min).fit(cov_type="cluster", cov_kwds={"groups": d.teamId})
    ci = m.conf_int()
    line = f"{name:34s} n={len(d):3d} " + " | ".join(
        f"{k} {m.params[k]:+.3f} [{ci.loc[k, 0]:+.3f},{ci.loc[k, 1]:+.3f}] p={m.pvalues[k]:.3f}" for k in ("hub", "star"))
    print(line); log.append(line)

f("headline (attack)", "attack_change", "hub + star" + CT)
f("+ expected levels", "attack_change", "hub + star + exp_npxg_for90 + exp_npxg_against90" + CT)
f("ratio outcome (post/expected)", "ratio", "hub + star" + CT)
f("fine positions", "attack_change", "hub + star + C(rolec) + card_min + score_diff + home + second_yellow")
f("score state as categories", "attack_change", "hub + star + C(role) + card_min + C(state) + home + second_yellow")
f("competition fixed effects", "attack_change", "hub + star + C(comp)" + CT)
f("before/after same match (attack)", "did", "hub + star" + CT)
f("trim top 2.5% outcomes", "attack_change", "hub + star" + CT, s[s.attack_change < s.attack_change.quantile(.975)])
f("actual goals /90", "post_goals90", "hub + star + exp_npxg_for90" + CT)
f("shots /90", "post_shots_for90", "hub + star + exp_shots_for90" + CT)
for stt, d in s.groupby("state"):
    f(f"  team was: {stt}", "attack_change", "hub + star + C(role) + card_min + home + second_yellow", d)
f("NET (attack - defence)", "net_change", "hub + star" + CT)
f("NET, fine positions", "net_change", "hub + star + C(rolec) + card_min + score_diff + home + second_yellow")
f("NET, before/after same match", "did_net", "hub + star" + CT)
f("DEFENCE (npxG against)", "defence_change", "hub + star" + CT)
r = st.spearmanr(s.hub, s.attack_change)
line = f"rank correlation hub vs attack_change: rho={r.statistic:+.3f} p={r.pvalue:.3f}"; print(line); log.append(line)
line = "mean hub by position: " + str(s.groupby("role").hub.mean().round(2).to_dict()) + \
       "  mean star: " + str(s.groupby("role").star.mean().round(2).to_dict()); print(line); log.append(line)
open(os.path.join(OUT, "robustness.txt"), "w", encoding="utf-8").write("\n".join(log))
