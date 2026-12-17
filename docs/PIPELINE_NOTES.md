> Original working notes from the analysis, kept for the per-script detail. The top-level README has the current run order. Before any StatsBomb step, run `python scripts/get_statsbomb_metadata.py`.

# Red cards as natural node removals

Question: when a player is sent off, does his centrality in the team's passing network
predict how much the team loses, and does it predict better than "star" measures?

Data: Wyscout open event data, 2017/18 top five leagues plus Euro 2016 and World Cup 2018
(Pappalardo et al., 2019, Scientific Data; figshare collection 4415000). 1,941 matches.

## Run order

Run `python scripts/get_wyscout_data.py` (downloads and unzips into `data/wyscout/`), then run from the project folder (Python 3, needs numpy, pandas,
networkx, scikit-learn, statsmodels, scipy):

1. `code/01_count_red_cards.py`  counts sendings-off, writes `output/red_cards.csv`
2. `code/02_extract.py`          raw events to compact match records (`data/derived/matches.pkl`)
3. `code/03_build_panel.py`      xG model, networks, centrality, `output/dismissal_panel.csv`
4. `code/04_analyze.py`          the test, `output/results.txt`, `results.json`, `analysis_sample.csv`
5. `code/05_robustness.py`       stress tests, `output/robustness.txt`

Whole pipeline runs in about two minutes.

## Design choices (fixed before looking at results)

- Unit: the first sending-off in a match. Outfield players only. At least 10 minutes left.
- Predictors are leave-one-out season values: the player's minutes-weighted average over his
  OTHER matches that season (at least 270 minutes), computed in 11v11 play only.
- hub  = mean of within-team z-scores of pass share, weighted betweenness, PageRank
- star = mean of z(non-penalty xG per 90) and z(PlayeRank score)
- Outcome = post-card rate minus the 11v11 expectation from both teams' other matches.
- Weighted least squares (weight = minutes left), errors clustered by team, controls for
  position, minute, score at the card, home, second yellow.

## Checks done

- Scores rebuilt from events match the official score in 1,933 of 1,941 matches.
- xG model: 45,287 non-penalty shots, 4,629 goals, calibrated in every probability band.
- Centrality rankings pass the smell test (Demme, Banega, Parejo top hub; Ronaldo,
  Lewandowski, Suarez top npxG).
- Permutation test, placebo team-mate, eight sample variants, alternative outcomes.

## Known limits

- One season. 199 usable sendings-off. Post-card windows average 40 minutes, so outcomes are noisy.
- No xG in the source data; the model here uses location, header and free-kick flags only.
- Pass receivers are inferred from the next on-ball event.
- A sending-off is not the same intervention as marking a player out of the game.

## StatsBomb replication (2015/16)

Premier League, La Liga, Serie A, Ligue 1 2015/16 from the StatsBomb open data
(github.com/statsbomb/open-data), 1,517 matches. The Bundesliga is left out: only 34 of its
matches are public.

6. `code/sb_02_extract.py`   downloads the event files (about 90 seconds) and reduces them
                              to `data/derived/sb_matches.pkl`; raw files are not kept
7. `code/sb_03_build_panel.py` same definitions as step 3, outputs to `output/statsbomb/`
8. `code/sb_04_analyze.py`   same models as step 4
9. `code/sb_05_robustness.py` same stress tests as step 5
10. `code/06_pooled.py`      both seasons together, `output/pooled.txt`

What differs from the Wyscout run: pass receivers are explicit, xG is StatsBomb's own,
substitution times come from the event clock, and positions come from StatsBomb's position
names. PlayeRank does not exist for StatsBomb, so the star score there is npxG/90 plus xA/90
(the xG of shots a player set up).

Checks: scores rebuilt from events match all 1,517 official scores.

## Coverage study (does a covered hub get bypassed?)
Run order: `code/sb_07_coverage_extract.py` (re-downloads StatsBomb 2015/16 events, ~90 s, keeps
receipts, pressures linked to the pressed player, failed passes; 87% of pressures link to a target),
then `code/sb_08_coverage.py`. Outputs in `output/statsbomb/`: `coverage.txt`, `coverage.json`,
`coverage_windows.csv` (25,184 ten-minute windows, 2,962 team-matches), `coverage_team_match.csv`.
Hub = starter with the top leave-one-out season hub score. Coverage = pressure on the hub's touches
and failed passes aimed at him. Tests: within team-match, coverage in window w vs outcomes in w+1;
opponent pressing style from its other matches (between-match); team rerouting slopes vs red-card loss.
Result: coverage dents the hub and the team in the same window, then both recover. No durable
shift away from the hub, no detectable team-level differences in rerouting. Limits: pressure
events capture on-ball pressure, not off-ball denial marking (needs 360 or tracking data).

## 360 coverage (defender positions around the hub)
Run order: `code/sb_09_360_extract.py` (events + 360 freeze frames for every open competition with
360 data: 425 matches, 1.36M frames, ~2 min), then `code/sb_10_360_coverage.py`. Outputs in
`output/statsbomb360/`: `coverage360.txt`, `coverage360.json`, `windows360.csv`.
On-ball marking: nearest opponent and opponents within 5 yd when the hub is the actor.
Off-ball marking: frames only label the actor, so the hub is placed at the teammate dot nearest his
own location from his closest event within 3 s (validated: right player 79% of the time, median
guess error 3.1 yd). Sample: 581 team-matches, 5,517 windows (mostly tournaments; club seasons give
only the focal team). Results: hubs are not marked tighter than same-position teammates; tighter
marking trims the hub's next-window share slightly (~0.3 points of 12%) with no clear output cost.

## Paper tests (simulated vs real removal; equivalence)
`code/07_paper_tests.py` -> `output/paper_tests.txt`, `paper_tests.json`, `paper_tests_sample.csv`.
For 401 pooled sendings-off: pre-card network, the same network with the player deleted (static
robustness prediction), and the real post-card network; metrics pass rate, weighted global
efficiency, volume-free efficiency, algebraic connectivity. Ranking test: log(post) on log(static),
controlling log(pre); a slope of 1 is rejected for all four metrics, and none is positive and
significant. TOST on the headline hub effect: one-sided, harm above 5% of the average net loss
per SD is ruled out (attack: above 1%); two-sided equivalence holds at +/-18% (net), +/-10% (attack).
The pass-rate bound taken from the static model itself cannot be rejected (underpowered).

## Extended StatsBomb sample (sbx_*)
`code/sbx_02_extract.py` -> `sbx_03` -> `sbx_04` -> `sbx_05` (copies of the sb_* scripts) on every
other open StatsBomb competition where teams play 3+ matches: 20 competitions, 1,739 matches
(tournaments, FA WSL x4, NWSL x2, Liga F, Frauen Bundesliga, Serie A Women, ISL). Outputs in
`output/statsbomb_x/`. Only 153 sendings-off (69 usable; 54 in women's football).
`EXT=1 python code/07_paper_tests.py` pools all three samples (496 cards, 466 with enough passes)
and writes `output/paper_tests_all.*`.
