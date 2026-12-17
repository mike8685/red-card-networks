# Red cards as natural node removals: literature review

Michael Wish, 12 Dec 2026. Gap check covered web search, paper indexes and Google Scholar; Web of Science and Scopus were not searched.

## Bottom line

The gap looks open. Three literatures touch the idea and none of them has joined it up:

1. **Passing-network papers** name central players and **simulate** removing them. Peña and Touchette (2012) said outright that betweenness measures the impact of removing a player, "either by getting a red card or by being isolated by the rival's defense." Nobody I found has tested that claim against real dismissals.
2. **Red-card econometrics** estimates the average cost of going down to ten men but treats every dismissed player as interchangeable.
3. **Post-dismissal network studies** (Stropnik et al., 2021) show dismissals reshape team-level centrality. They do not use the dismissed player's own centrality, and they do not link the change to shots, xG or goals.

The closest conceptual match comes from hockey, not soccer. An *Organization Science* paper found that injuries to central players hurt team performance even after controlling for individual performance.

**The proposed contribution:** use red cards as real, exogenous-ish node removals. Test whether the dismissed player's pre-card centrality predicts the size of the attacking drop-off, and whether it beats "star" measures (xG contribution, plus-minus) at doing so.

## 1. Passing networks and player importance

| Study | Data | What it shows | Relevance |
| --- | --- | --- | --- |
| Duch, Waitzman & Amaral (2010), *PLoS ONE* | Euro 2008 | Flow centrality: share of ball flow toward shots that runs through a player | Origin of the "ball flow, not reputation" ranking |
| Peña & Touchette (2012), arXiv 1206.6904 | 2010 World Cup | Weighted, directed passing networks; betweenness framed as the cost of removing a player | **States the hypothesis this study tests** |
| Grund (2012), *Social Networks* 34(4) | 760 EPL matches | High intensity and low centralization go with better performance, controlling for team quality with panel data | Centralized teams should be more fragile to losing a hub |
| Pina, Paulo & Araújo (2017), *Frontiers in Psychology* | 12 UCL group games | Density predicted successful attacks; centralization did not | Mixed evidence on centralization |
| McHale & Relton (2018) | 2012-13 EPL | Key players from network analysis plus pass difficulty | Better weighting for edges |
| Korte et al. (2019), *Frontiers in Psychology* | Bundesliga | Play-by-play flow betweenness; high flow-centrality players aren't always the ones with the most passes | Candidate centrality measure |

Two systematic reviews frame the field: Caicedo-Parada, Lago-Peñas & Ortega-Toro (2020), 24 studies, and a 2025 *Frontiers in Psychology* review of 55 studies that flags limited work on defensive networks.

## 2. Simulated removal and robustness

- **Ichinose, Tsuchiya & Watanabe (2021), *Chaos, Solitons & Fractals*.** Position-dependent passing networks from 45 J.League matches. Networks are robust to random removal but vulnerable to targeted removal of hubs, and robustness correlates positively with team results. This is the simulated version of the proposed study.
- **"Identification and Optimization of High-Performance Passing Networks" (2025), arXiv 2502.01444.** Links network topology to high- and low-performance phases and gives tactical advice when a player is "blocked."
- **CBA playoffs (2025), *PLOS ONE*.** Random vs. deliberate attacks on basketball player networks; teams leaning on a few players were most fragile.

**Shared limitation:** removing a node in simulation doesn't let the other ten players adapt. Real dismissals do, so they measure the effect that matters to a coach.

## 3. The red-card effect

| Study | Data | Finding |
| --- | --- | --- |
| Ridder, Cramer & Hopstaken (1994), *JASA* | Dutch leagues | Sanctioned team's scoring rate falls; opponent's rises slightly |
| Caliendo & Radic (2006), IZA DP 2158 | World Cups 1930-2002 | Effect depends on the minute; little or none from late first half on |
| Mechtel et al. (2011) | Bundesliga 1999-2009 | "Ten do it better" partly holds for away teams |
| Červený, van Ours & van Tuijl (2018), *Empirical Economics* | World Cups 1998-2014 | Hazard model: sanctioned team scores less, opponent more; weaker players more likely to be sent off |
| IZA DP 11722 (2018) | 2,000+ UCL/UEL matches | Home red cards hurt; away red cards can help, hurt or do nothing depending on timing |
| *Annals of Operations Research* (2022) | 1,826 top-five-league matches | Effect fades over time when the penalized team is stronger |

**Gap:** every study models the red card as a team-level shock. None asks which player was lost.

## 4. How networks adapt after a removal

- **Stropnik, Đuranović & Oražem (2021), arXiv 2108.05343.** 789 StatsBomb matches. Dismissals and first goals widen the spread of betweenness centrality; the dismissed team loses certain passing motifs while the opponent's characteristic motifs grow. Team-level only: no dismissed-player centrality, no link to shots, xG or goals. **Closest soccer paper.**
- **NHL injuries, *Organization Science* (2017), doi 10.1287/orsc.2017.1112.** Losing a central player hurts performance beyond individual quality; teams mostly keep old interaction patterns, and teams that experiment with new ties do better. **Closest design.**
- **Node-knockout experiment, *Network Science*.** Lab teams lose their highest-degree member mid-task; remaining central members absorb the role, peripheral members drift further out.
- **2016 *IJPAS* study of 75 European matches** (summarized by Barça Innovation Hub). Teams down a man made more short passes, completed a higher share, and took more shots. Mechanism to test, not just assume.

## 5. The "star" baseline to beat

- **Plus-minus for soccer:** Kharrat et al. (2017), arXiv 1706.04943; Hvattum's adjusted plus-minus work in *Journal of Sports Analytics*; Bajons & Hornik (2024) regularized possession-level plus-minus.
- **Known weakness:** American Soccer Analysis dropped an early soccer plus-minus because it mostly identified good teams, not good players. That's an argument for a network measure.

Use xG contribution, regularized plus-minus and (if you can get it) market value as the comparison measures.

## 6. What's covered and what isn't

| Question | Status |
| --- | --- |
| Does a red card hurt on average? | Answered, with timing and home/away effects |
| Does a dismissal reshape the passing network? | Answered at team level (Stropnik et al.) |
| Does simulated hub removal damage the network? | Answered (Ichinose et al.) |
| Does a **real** removed player's pre-removal centrality predict the damage? | **Not found** |
| Does centrality beat star metrics at predicting it? | **Not found** |
| Does losing a central player matter beyond his individual quality? | Shown in hockey, not in soccer |

## 7. Threats the paper must handle

- **Selection.** Dismissals are not random: defenders, weaker players and trailing teams get more. Compare within red-card cases and control for position, minute, score and home/away. Červený et al. document the weaker-player bias.
- **Thin pre-card networks.** An early red card leaves little passing data. Set a minimum-minutes threshold, or use the player's season-average centrality.
- **Second yellow vs. straight red.** Code separately; second yellows are more predictable.
- **Manager response.** The tactical substitution after a red is a second removal. Model it explicitly.
- **Outcome noise.** Goals are rare; use xG or shots per minute, before vs. after.
- **Sample size.** Pool the Wyscout seven-competition set with StatsBomb open data and check the red-card count first.

## 8. Data

- **Wyscout open event data** (Pappalardo et al., 2019, *Scientific Data*): full seasons of the top five leagues plus World Cup 2018 and Euro 2016.
- **StatsBomb open data** on GitHub: selected competitions with xG, usable as a replication set.

## Gap check

**Result: no paper found that uses a dismissed player's own centrality to predict what his team loses.** The gap holds.

Searches run: web searches pairing "red card," "sent off," "dismissal" and "numerical inferiority" with "passing network," "betweenness" and "flow centrality"; a paper-index search (arXiv, PubMed and others) on the same question; every paper in that index citing Peña & Touchette (2012); and a sweep for injury and substitution studies.

The check turned up five papers worth adding. None closes the gap:

| Paper | What it does | Why it isn't this study |
| --- | --- | --- |
| Bar-Eli, Tenenbaum & Geister (2006), *Journal of Sports Sciences*, "Consequences of players' dismissal in professional soccer" | Dismissals as a group-size crisis that weakens the sanctioned team | Team-level; every dismissed player treated alike |
| Carling & Bloomfield, "The effect of an early dismissal on player work-rate" | After an early red, remaining players ran more and recovered less between sprints | Physical load, one match, no network |
| "Key Players and Key Groups in Teams," LSU economics working paper | The "key player problem": the key player is the one whose removal most reduces team output; Euro 2008 passing data | Removal is computed, not observed |
| Zúñiga-Leyton et al., "Evaluating player relevance in football teams through cooperative game theory" | Player relevance from the pass network plus individual stats | Computed contribution, no real removals |
| Chinese Super League substitution study (2025), *PLOS ONE* | Centrality of replaced players in a season-long substitution network tracks team results | Substitution network, not passing network; season-level |

López Peña & Sánchez Navarro's follow-up, "Who can replace Xavi?", is also relevant: it finds stylistic substitutes through passing motifs, which could define "replaceability" as a control.

**Google Scholar check (Dec 12):** two searches, "red card" + "passing network" + centrality (16 hits, all read) and "sent off"/dismissal + betweenness + football. Still no study of this design. Three new items to read:

- **Loignon, Fonti, Bagherzadeh et al. (2025), Academy of Management, "When more is less: the role of social capital in managing talent in teams."** Uses player centrality in team networks and controls for red cards. A management paper, likely the strongest reviewer cite; check whether its removal logic overlaps.
- **Kröckel (2019), "Big data event analytics in football for tactical decision support," dissertation, FAU Erlangen-Nürnberg.** Has a section on the immediate impact of removing Rooney from the team network: a single real-removal case study.
- **Rahnamai Barghi (2015), "Analyzing dynamic football passing network," thesis, University of Ottawa.** Argues a single high-betweenness player is a weakness because he may be sent off or injured, but doesn't test it.

These, plus Peña & Touchette and a 2019 Turku thesis repeating their "balanced betweenness" advice, show the idea is stated often and tested nowhere. Web of Science and Scopus were not searched.
