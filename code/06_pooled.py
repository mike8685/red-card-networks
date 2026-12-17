"""Step 6: pool the Wyscout (2017/18) and StatsBomb (2015/16) samples.

Different seasons, so the two samples share no sendings-off. hub and star are standardised
inside each dataset (as in steps 4 and sb_04) and the model adds a dataset term.
Writes output/pooled.txt and output/pooled.json
"""
import os, json
import numpy as np, pandas as pd, statsmodels.formula.api as smf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output")
cols = ["teamId", "role", "card_min", "score_diff", "home", "second_yellow", "post_min", "hub", "star", "flow",
        "attack_change", "defence_change", "net_change", "shots_change", "passes_change_pct", "kind"]
w = pd.read_csv(os.path.join(OUT, "analysis_sample.csv"))[cols].assign(dataset="wyscout_2017_18")
s = pd.read_csv(os.path.join(OUT, "statsbomb", "analysis_sample.csv"))[cols].assign(dataset="statsbomb_2015_16")
s["teamId"] = "sb" + s.teamId.astype(str); w["teamId"] = "wy" + w.teamId.astype(str)   # id spaces differ
d = pd.concat([w, s], ignore_index=True)
CT = " + C(role) + card_min + score_diff + home + second_yellow + C(dataset)"
log, res = [], {"n": len(d), "n_wyscout": len(w), "n_statsbomb": len(s), "models": {}}
def say(x): print(x); log.append(x)
say(f"pooled sample: {len(d)} sendings-off ({len(w)} Wyscout 2017/18, {len(s)} StatsBomb 2015/16), "
    f"{d.teamId.nunique()} team-seasons")
for k in ("attack_change", "defence_change", "net_change", "passes_change_pct"):
    say(f"  mean {k}: {np.average(d[k], weights=d.post_min):+.3f}")
say("\ncoefficients per 1 SD, 95% CI, errors clustered by team-season")
for dv in ("attack_change", "defence_change", "net_change", "shots_change", "passes_change_pct"):
    m = smf.wls(f"{dv} ~ hub + star{CT}", data=d, weights=d.post_min).fit(cov_type="cluster", cov_kwds={"groups": d.teamId})
    ci = m.conf_int(); res["models"][dv] = {}
    parts = []
    for k in ("hub", "star"):
        res["models"][dv][k] = dict(b=float(m.params[k]), lo=float(ci.loc[k, 0]), hi=float(ci.loc[k, 1]), p=float(m.pvalues[k]))
        parts.append(f"{k} {m.params[k]:+.3f} [{ci.loc[k, 0]:+.3f},{ci.loc[k, 1]:+.3f}] p={m.pvalues[k]:.3f}")
    say(f"{dv:18s} " + " | ".join(parts))
# does the hub effect differ between datasets?
m = smf.wls(f"attack_change ~ hub * C(dataset) + star{CT}", data=d, weights=d.post_min).fit(cov_type="cluster", cov_kwds={"groups": d.teamId})
k = [x for x in m.params.index if x.startswith("hub:")][0]
say(f"\nhub x dataset (attack): {m.params[k]:+.3f} p={m.pvalues[k]:.3f}  (difference between the two seasons)")
res["hub_dataset_interaction_attack"] = dict(b=float(m.params[k]), p=float(m.pvalues[k]))
# how big an effect could hide inside the net interval
net = res["models"]["net_change"]["hub"]; avg = float(np.average(d.net_change, weights=d.post_min))
say(f"\naverage net loss {avg:+.3f} npxG/90; hub 95% CI per SD [{net['lo']:+.3f},{net['hi']:+.3f}] = "
    f"{net['lo'] / -avg:+.0%} to {net['hi'] / -avg:+.0%} of the average loss")
res["avg_net"] = avg
json.dump(res, open(os.path.join(OUT, "pooled.json"), "w"), indent=1)
open(os.path.join(OUT, "pooled.txt"), "w", encoding="utf-8").write("\n".join(log))
