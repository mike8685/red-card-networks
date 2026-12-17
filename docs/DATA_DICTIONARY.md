# Data dictionary

The same file names recur in `output/` (Wyscout), `output/statsbomb/`, and `output/statsbomb_x/`, with the same columns unless noted.

## red_cards.csv (Wyscout only)

Every sending-off found. `in_events` / `in_sheet`: whether the card appears in the event stream and in the match sheet (they agree for 337 of 340). `kind`: red or second_yellow.

## team_match.csv

One row per team per match, 11v11 play only (up to the first card). Used to build each team's expected rates.
`window_sec` (seconds of 11v11 play), `passes`, `minutes`, `npxg_for`, `npxg_against`, `shots_for`, `shots_against`, `npg_for`, `npg_against` (non-penalty goals).

## player_match.csv

One row per player per match, 11v11 play only. The raw material for leave-one-out season centrality.
`made`, `recv` (passes made and received), `pass_share`, `betweenness`, `pagerank`, `flow` (flow centrality; `flow_num` / `flow_den`), each also as a within-team z-score (`*_z`); `npxg`, `shots`, `goals`; `playerankScore` (Wyscout only); `minutesPlayed`, `player`, `role`.

## dismissal_panel.csv

One row per first sending-off, before sample filters.
- Card: `card_min`, `kind`, `started`, `home`, `score_diff` (at the card), `n_cards_in_match`, `second_card_within_60s`, `penalty_within_3min`.
- Windows: `pre_min`, `post_min`, `on_pitch_before_min`.
- Team output before and after the card: `pre_*` / `post_*` for npxG for/against, shots for/against, passes, non-penalty goals.
- Centrality in the card match itself (not used as a predictor): `m_*`.
- Leave-one-out season values (the predictors): `s_pass_share`, `s_betweenness`, `s_pagerank`, `s_flow` and their `_z`; `s_npxg90`, `s_shots90`, `s_goals90`, `s_playerank`; `season_min`, `season_matches`.
- Team expectations: `team_npxg_for90`, `team_npxg_against90`.

## analysis_sample.csv

`dismissal_panel.csv` after the filters (outfield, 10+ minutes left, 270+ season minutes), with `hub`, `star` and the outcome columns (`attack_change`, `defence_change`, `net_change`, `shots_change`, `passes_change_pct`) added. This is the file the headline models run on.

## paper_tests_all_sample.csv (and paper_tests_sample.csv, two-dataset version)

One row per card with enough passes for the network tests (466). `dataset`, `women`, `hub`, `star`, outcomes as above, plus for each metric (rate, eff, shape, conn): `l_pre_*`, `l_st_*` (static prediction), `l_post_*` (logs), `pred_*` / `act_*` (predicted and actual change), `dmg_*` (predicted damage, sign flipped). `n_pre`, `n_post`: passes in each network.

## statsbomb/coverage_windows.csv

One row per 10-minute window per team-match (25,184). `hub` (player id), `hub_share`, `next2_share`, `plc_share` (5th-connector placebo), `hhi`, pressure and failed-pass measures (`press_share`, `fail_share`, `target_share`), `coverage` (combined, z-scored), team `npxg`, `shots`, `passes`, `poss`, `score_diff`; `*_n` columns are the next window's values.

## statsbomb360/windows360.csv

Same idea from 360 frames (5,517 windows): `off_dist` (hub's off-ball distance to nearest opponent, yd), `on_n5` (opponents within 5 yd on the ball), `off_mark`, `on_mark`, `coverage360`, placebo (`plc_*`) and next-window (`*_n`) versions.

## Summaries

`*.txt` are human-readable results; matching `*.json` hold the same numbers for code. `xg_model.json`: the Wyscout xG model coefficients and calibration table.
