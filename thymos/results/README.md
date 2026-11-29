# Results published on the public site

Aggregate tables only: one row per chamber, year, theme, period or measure. No speech text, speech id or person name. `scripts/build_public_site.py` reads these files and nothing else from the research outputs.

Scores come from our final model (`swap_bag`, leaderboard CCC 0.64 valence, 0.71 arousal) on research rows only (`fit` and `holdout_time`). The Camera dei deputati has no model scores and uses the NRC word list. Measures: zV and zA pooled over the four chambers' substantive speech of 2013-2019; anger index = (zA - zV)/sqrt 2 in SD; a speech is angry when zV <= -0.5 and zA >= +0.5. Intervals are 95%, clustered by sitting day.

| File | What it holds | Copied from (team analysis package, `charts/`) |
| --- | --- | --- |
| `anger_index_annual.csv` | anger index per chamber, year and reading | `rise/c1_anger_index_annual.csv` |
| `category_shares_annual.csv` | angry, other emotional and no-emotion shares per chamber and year, substantive speech | `rise/c3_category_shares.csv` |
| `rise_since_2013.csv` | relative change of the angry share from 2013, with Holm p | `rise/c2_rise_since_2013.csv` |
| `topic_heat.csv` | angry share per chamber and theme, 2013-2019 | `rise/c4_topic_heat.csv` |
| `regimes.csv` | a regime against the rest of the period (Assemblée relative majority 2022, Commons regimes, Italian government types) | `power_room/c2_regimes.csv`, regime-against-rest rows |
| `opposition_gap.csv` | opposition minus majority (Assemblée applause, Commons question time, Camera pooled) | `power_room/c6_opposition_gap.csv`, rows naming no government |
| `contagion.csv` | lag-1 slope of a speech's score on the previous speech's, minus within-sitting shuffles | `power_room/c4_contagion.csv` |
| `model_scores.csv` | leaderboard CCC per submitted version, held-out human-rating checks of our encoders | `models/submissions/registry.jsonl` and the encoder checks |

The yearly curves keep years with at least 500 scored substantive speeches: the model scored 55.5% of them, so a series has gaps. The trend is an OLS slope of the annual angry share on the year, computed by the builder.
