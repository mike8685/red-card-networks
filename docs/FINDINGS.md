# Findings

Every number below comes from a file in `output/`; the file is named next to it. Coefficients are per 1 SD of the predictor, with 95% CIs unless marked 90%.

## 1. What a red card costs

| Sample | Cards | Net change, npxG/90 | Passes | Source |
|---|---|---|---|---|
| Wyscout 2017/18 | 199 | -1.08 | -37% | `results.txt` |
| StatsBomb 2015/16 | 228 | -0.94 | -34% | `statsbomb/results.txt` |
| StatsBomb extended | 69 | -0.95 | -39% | `statsbomb_x/results.txt` |
| Pooled | 466 | -0.97 | -35% | `paper_tests_all.txt` |

About one expected goal per 90 minutes, split roughly 45/55 between less attack and more conceded, and a third of the passing.

## 2. Centrality does not predict the size of the loss

Pooled, all three samples (`paper_tests_all.txt`, n = 466):

| Outcome | Hub | Star |
|---|---|---|
| Net change | +0.081 [-0.044, +0.206], p = 0.20 | +0.193 [-0.009, +0.395], p = 0.06 |
| Attack change | +0.020 [-0.046, +0.087], p = 0.55 | +0.037 [-0.084, +0.158], p = 0.55 |
| Pass change | -0.010 [-0.033, +0.013], p = 0.40 | -0.002 [-0.030, +0.026], p = 0.89 |

The sign is even the wrong way for the hypothesis on net change (a more central player's removal, if anything, costs slightly *less*). No difference by dataset or for women's football (interaction p = 0.52).

**Equivalence (TOST, 90% CIs):** a 1 SD more central player costing more than **2%** of the average net loss is ruled out one-sided (4% for attack). Two-sided, the hub effect is equivalent to zero within **±19%** of the average loss (net) and **±8%** (attack).

**A result that didn't hold:** in Wyscout alone the hub predicted a *smaller* attacking loss (+0.11, p = 0.02, `results.txt`). StatsBomb gave 0.00 (p = 0.97). It's in the files; it shouldn't be in a paper as a finding.

## 3. Static node removal mispredicts real removals

`paper_tests_all.txt`, 466 cards:

| Metric | Static prediction | Real |
|---|---|---|
| Pass rate | -19.0% | -34.5% |
| Weighted global efficiency | -3.3% | -29.5% |
| Efficiency, volume removed | +19.5% | +11.9% |
| Algebraic connectivity | -3.8% | -6.7% |

Ranking test, log(real post) on log(static prediction) controlling for log(pre); 1 = simulation right:

| Metric | Slope | p |
|---|---|---|
| Pass rate | -0.19 [-0.57, +0.18] | 0.32 |
| Global efficiency | -0.37 [-0.70, -0.03] | 0.03 |
| Efficiency, volume removed | -0.50 [-0.89, -0.11] | 0.01 |
| Connectivity | +0.15 [-0.15, +0.44] | 0.33 |

A slope of 1 is rejected for all four. For efficiency the ranking is significantly *inverted*: removals the simulation calls most damaging tend to do less real damage. Higher predicted pass-rate damage also goes with a *smaller* real loss in chances (+0.15 per SD, p = 0.04).

Plain reading: deleting a node from a fixed network and letting ten players re-organize are different experiments, and the static one gets the ranking wrong.

## 4. Covering the hub

**Pressure events** (`statsbomb/coverage.txt`; 2,962 team-matches, 25,184 windows):
- Failed passes into the hub cut his share of receipts by 2 points *in the same window*, the next two connectors pick up some of it, and team npxG and shots dip.
- In the next window, nothing persists: hub share -0.0002 (p = 0.77), team npxG +0.0016 (p = 0.34).
- Placebo (same treatment on the 5th connector): also nothing.

**360 freeze frames** (`statsbomb360/coverage360.txt`; 581 team-matches, 5,517 windows):
- Hubs look less tightly marked than the 5th connector (+0.9 yd off the ball), but that is a position effect: against same-position teammates the gap is +0.02 yd (p = 0.78).
- Tighter combined marking trims the hub's next-window share by 0.3 points of a 12% share (p = 0.03), with no clear shift to the next connectors and no clear output cost.

Reading: teams keep going back to the hub under pressure; they reroute when forced (a red card), and when forced they adapt well enough that who was lost barely matters.

## Bottom line

A red card hurts a lot and roughly the same amount whoever is sent off. Centrality, the measure network papers use to say who matters, doesn't predict real removal cost, and static robustness analysis ranks real removals wrongly. The interesting science is in *how* teams adapt, which the static model can't see.
