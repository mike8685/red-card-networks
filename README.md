# Red cards as natural node removals

**Does a player's centrality in his team's passing network predict how much the team loses when he is sent off?**

Passing-network papers often say the players to worry about are the connectors (the hubs the ball flows through), not the stars, and they support it by deleting nodes from a network in simulation. A red card is a real-world version of that experiment: one player is removed mid-match and the other ten have to adapt. This repository tests the claim on about 500 sendings-off in free, open event data.

Status: preliminary results, handed over for a student network-science project (NPS, Winter 2027). Nothing here is peer reviewed. Please check the methods before you trust the numbers.

## Short answer so far

- A red card costs a team about **1 expected goal (npxG) per 90 minutes** and about **a third of its passing volume**, whoever is sent off.
- **Centrality does not predict a bigger loss.** The hub effect is small, not distinguishable from zero, and equivalence tests rule out anything beyond a modest effect. "Star" measures (xG, PlayeRank) do no better.
- **Static node removal gets reality wrong.** Deleting the player from the pre-card network predicts a pass-rate drop of about 19%; real teams lose about 35%. Worse, the simulation's ranking of which removals hurt most does not match the real ranking (if anything it runs backwards for global efficiency). Teams adapt in ways a static model can't see.
- **Covering the hub** (pressure events, StatsBomb 360 defender positions) dents him and the team within the same 10-minute window, then everything recovers. Hubs are not marked tighter than same-position teammates.

Details and every number with its source file: [docs/FINDINGS.md](docs/FINDINGS.md).

## Start here

| If you want to... | Read |
|---|---|
| Understand what was done and how far to trust it | [docs/METHODS_AND_LIMITATIONS.md](docs/METHODS_AND_LIMITATIONS.md) |
| See the results | [docs/FINDINGS.md](docs/FINDINGS.md), then the `.txt` files in `output/` |
| Pick a project | [docs/STUDENT_PROJECTS.md](docs/STUDENT_PROJECTS.md) |
| Know the prior work | [docs/LITERATURE_REVIEW.md](docs/LITERATURE_REVIEW.md) |
| Know what each script and output file is | [docs/PIPELINE_NOTES.md](docs/PIPELINE_NOTES.md), [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) |

## Reproduce it

Python 3.9+.

```bash
pip install -r requirements.txt

# 1. Wyscout open data (~85 MB download, ~1 GB unzipped) into data/wyscout/
python scripts/get_wyscout_data.py

# 2. Wyscout pipeline, 2017/18 top five leagues + Euro 2016 + World Cup 2018 (~3 min)
python code/01_count_red_cards.py
python code/02_extract.py
python code/03_build_panel.py
python code/04_analyze.py
python code/05_robustness.py

# 3. StatsBomb replication, 2015/16
python scripts/get_statsbomb_metadata.py     # competition and match lists, needed by every sb_/sbx_ step
python code/sb_02_extract.py                 # downloads the event files itself (~2-5 min)
python code/sb_03_build_panel.py
python code/sb_04_analyze.py
python code/sb_05_robustness.py
python code/06_pooled.py

# 4. Network-theory tests: static vs real removal, equivalence (TOST)
python code/07_paper_tests.py

# 5. Extended StatsBomb sample (women's leagues, tournaments, ISL), then pool all three
python code/sbx_02_extract.py
python code/sbx_03_build_panel.py
python code/sbx_04_analyze.py
python code/sbx_05_robustness.py
EXT=1 python code/07_paper_tests.py          # Windows PowerShell: $env:EXT=1; python code/07_paper_tests.py

# 6. Coverage studies (does a covered hub get bypassed?)
python code/sb_07_coverage_extract.py && python code/sb_08_coverage.py   # pressure events
python code/sb_09_360_extract.py && python code/sb_10_360_coverage.py    # 360 freeze frames
```

Run every script from the repository root. The StatsBomb extract scripts call `curl`, which ships with Linux, macOS and Windows 10+.

Checked on 17 Dec 2026 from a fresh download: steps 1-4 reproduce `output/results.txt`, `robustness.txt`, `red_cards.csv`, `statsbomb/results.txt`, `pooled.txt` and `paper_tests.txt` exactly. Steps 5-6 were not re-run; StatsBomb keeps adding competitions, so the extended and 360 samples may grow slightly if you rebuild them.

All outputs from the original run are already committed in `output/`, so you can read or re-analyze the results without running anything.

## Repository layout

```
code/        analysis pipeline (numbered in run order; sb_ = StatsBomb, sbx_ = extended StatsBomb)
scripts/     data download helper
output/      results from the original run (.txt summaries, .json, analysis-ready .csv)
  statsbomb/     StatsBomb 2015/16 replication + pressure-coverage study
  statsbomb_x/   extended StatsBomb sample
  statsbomb360/  360 freeze-frame coverage study
docs/        methods, findings, literature review, project ideas, data dictionary
data/        created by the download/extract scripts; not committed (see .gitignore)
```

## Data and credit

- **Wyscout:** Pappalardo, L., Cintia, P., Rossi, A. et al. (2019). A public data set of spatio-temporal match events in soccer competitions. *Scientific Data* 6, 236. Data on figshare (collection 4415000), CC BY 4.0.
- **StatsBomb open data:** github.com/statsbomb/open-data. Use is subject to StatsBomb's open-data terms; credit StatsBomb in anything you publish.

Raw data is not redistributed here; the scripts fetch it from the original sources. The derived files in `output/` are built from both datasets and carry the same credit requirements.

## Citing

See [CITATION.cff](CITATION.cff). Code is MIT licensed ([LICENSE](LICENSE)).

## Contact

Michael Wish, michaelj.wish@gmail.com. Questions, corrections and "your method is wrong because..." all welcome.
