# Methods and limitations

A short, honest account of what was done, the choices behind it, and where it could be wrong. Written for a student deciding whether to pick this up, and for anyone checking the work.

## The question

Network papers on soccer rank players by centrality in the passing network (pass share, betweenness, PageRank, flow centrality) and argue, often by deleting nodes in simulation, that the most central players are the ones a team can least afford to lose. Peña and Touchette (2012) put it directly: betweenness measures the cost of removing a player, whether by a red card or by the opponent's marking.

A red card is a real removal. So the test is:

1. Does the sent-off player's **pre-card centrality** predict how much his team's output falls after the card?
2. Does it predict better than **"star" measures** of individual quality?
3. Does a **static node-removal simulation** predict the real network damage?

## Data

| Source | Coverage | Cards used |
|---|---|---|
| Wyscout open data (Pappalardo et al., 2019) | 2017/18 EPL, La Liga, Serie A, Bundesliga, Ligue 1; Euro 2016; World Cup 2018. 1,941 matches | 199 |
| StatsBomb open data | 2015/16 EPL, La Liga, Serie A, Ligue 1. 1,517 matches | 228 |
| StatsBomb open data, extended | 20 more competitions (tournaments, FA WSL, NWSL, Liga F, Frauen Bundesliga, Serie A Women, ISL). 1,739 matches | 69 (54 in women's football) |
| StatsBomb 360 | Every open competition with freeze frames. 425 matches, 1.36M frames | coverage study only |

Pooled: **496 first sendings-off, 466** with enough passes before and after the card for the network tests.

Data checks: scores rebuilt from events match the official score in 1,933 of 1,941 Wyscout matches and all 1,517 StatsBomb 2015/16 matches. Card times in events match the recorded card times (median gap 51 s).

## Design (fixed before looking at results)

**Unit.** The first sending-off in a match (straight red or second yellow). Outfield players only. At least 10 minutes left after the card.

**Passing network.** Directed, weighted: nodes are a team's players, edge weight is completed passes from i to j. StatsBomb gives the receiver; for Wyscout the receiver is **inferred** from the next on-ball event by a teammate.

**Centrality is measured out of sample.** A player's centrality is his minutes-weighted average over his *other* matches that season (at least 270 minutes), in 11v11 play only. This keeps the card match itself, and anything that happened before the card in that match, out of the predictor.

- `hub` = mean of within-team z-scores of pass share, weighted betweenness and PageRank.
- `star` = mean of z(non-penalty xG per 90) and z(PlayeRank score). StatsBomb has no PlayeRank, so there star = npxG/90 + xA/90.

**Outcome.** The team's post-card rate (npxG for, npxG against, net, shots, passes per 90) minus what it would be expected to produce at 11v11, where the expectation comes from both teams' other matches. `net_change` = attack change minus defence change.

**Model.** Weighted least squares (weight = minutes left after the card), standard errors clustered by team (team-season when pooled). Controls: position group, card minute, score at the card, home, second yellow vs straight red. Coefficients are per 1 SD of the predictor.

**xG.** Wyscout has none, so a logistic model was fitted on its 45,287 non-penalty shots (distance, angle, header, free kick, distance x header). It is calibrated across probability bands (`output/xg_model.json`) but it is cruder than StatsBomb's own xG, which is used for the StatsBomb samples.

## Network-theory tests

For each card (466 pooled): the **pre-card** network, the same network with the player deleted (the **static prediction**), and the real **post-card** network. Metrics: pass rate, weighted global efficiency, volume-free efficiency (shape only), algebraic connectivity.

- *Level test:* does the average static prediction match the average real change?
- *Ranking test:* regress log(real post) on log(static prediction), controlling for log(pre). A slope of 1 means the simulation ranks removals correctly; 0 means it adds nothing.
- *Equivalence (TOST):* turns "not significant" into "ruled out beyond X", so the null can't be waved away as underpowered.

## Coverage studies

If hubs matter because opponents can't neutralize them, then covering the hub should push play elsewhere.

- **Pressure events** (StatsBomb 2015/16): 25,184 ten-minute windows. Coverage = pressure on the hub's touches and failed passes aimed at him. Test whether coverage in window *w* moves his share or team output in *w+1*, with a 5th-connector placebo.
- **360 freeze frames:** distance to the nearest opponent on and off the ball. Off-ball, frames only label the actor, so the hub's dot is inferred from his nearest own event within 3 s (right player 79% of the time, median error 3.1 yd).

## Checks done

Permutation test, placebo teammate, eight sample variants, alternative outcomes (goals, shots, ratio), competition fixed effects, trimming outliers, within-match before/after, score-state splits (`output/robustness.txt` and its StatsBomb counterparts).

## Limitations, in order of how much they worry me

1. **Small, noisy samples.** One season per league in the free data. Post-card windows average about 40 minutes, and xG over 40 minutes is noisy. Bounds are honest but wide-ish; more seasons would tighten them.
2. **Forking paths.** Many tests were run. One early result (hub effect on attack in Wyscout, +0.11, p = 0.02) looked real and then failed to replicate in StatsBomb (0.00, p = 0.97). Treat any single p < 0.05 here as a lead, not a finding. The pooled models and equivalence tests are the results to lean on.
3. **Selection into red cards.** Cards are not random: defenders, weaker players and trailing teams get more of them. The design compares within red-card cases with controls, but unobserved match situations could still bias things.
4. **Wyscout specifics.** Self-fitted xG with only location and a few flags; inferred pass receivers. The StatsBomb replication exists partly to check these, and it agrees.
5. **A red card is not marking.** Losing a player and being marked out of the game are different interventions. The red-card null does not by itself prove "don't bother covering the hub"; the coverage studies are a first, weak attempt at that question.
6. **Manager response is folded in.** Tactical substitutions after the card are a second change to the network. The outcome measures the total effect, not the pure removal.
7. **The static pass-rate bound can't be rejected.** The simulation's own predicted extra pass-rate loss for a more central player (-2.6 points per SD) sits just inside the real 90% CI (-3.1 to +0.8). Close, not decisive.
8. **Off-ball 360 placement is inferred** (79% accuracy), and 360 data is mostly tournaments.
9. **Literature check is incomplete.** Web search, paper indexes and Google Scholar found no study of this design. Web of Science and Scopus were not searched.

## What I'd want a reviewer to check first

- The leave-one-out centrality construction in `code/03_build_panel.py` (and its sb/sbx copies).
- The 11v11 expectation and outcome definitions in the same file.
- The clustering and weighting in `code/04_analyze.py` and `code/07_paper_tests.py`.
- Whether the static-vs-real ranking test is the right way to frame "the network adapts", and whether the shared-denominator problem is fully handled by the log specification.
