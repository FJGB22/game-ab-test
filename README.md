# Game A/B test: does a later gate keep more players?

Cookie Cats is a mobile puzzle game. At certain levels a **gate** stops the player: wait, or pay, to go on.
The team tried moving the first gate from level 30 to level 40. This project answers one question with a
real A/B test of 90,189 players: **should the gate move?**

![Change in retention, gate 40 minus gate 30, with 95% confidence intervals](docs/retention_diff.png)

**Answer: no, keep it at level 30.** With the gate at 40, 7-day retention fell from 19.02% to 18.20%
(−0.82 percentage points, 95% CI −1.33 to −0.31, p = 0.0016). That is about 1 in 23 of the players who
would have come back on day 7. The sample ratio check below is a caveat, not a reason to ignore the result.

## Plan, written before the results

| Decision | Choice | Why |
|---|---|---|
| Primary metric | 7-day retention | A gate is a break in play; its effect on whether people keep playing shows a week later, not the next day. |
| Secondary metrics | 1-day retention, game rounds in the first week | Context only; corrected for multiple testing (Holm). |
| Test | Two-sided z-test for two proportions, α = 0.05 | The change could help or hurt, so both directions count. |
| Checks | Sample ratio, A/A splits, power | A difference is only worth reading if the split, the test and the sample size are sound. |

## Results

| Metric | Gate 30 | Gate 40 | Difference | 95% CI | p-value | Holm-adjusted |
|---|---:|---:|---:|---|---:|---:|
| **7-day retention** | 19.02% | 18.20% | **−0.82 pp** | [−1.33, −0.31] | 0.0016 | **0.0047** |
| 1-day retention | 44.82% | 44.23% | −0.59 pp | [−1.24, +0.06] | 0.0744 | 0.1004 |
| Game rounds, median | 17 | 16 | | | 0.0502 (Mann-Whitney) | 0.1004 |

- **Bootstrap cross-check.** 10,000 resamples give a 7-day interval of −1.32 to −0.31 pp, the same as the formula.
- **Power.** With 44,700 players per group, the test could detect a change of about 0.74 pp in 7-day retention
  80% of the time. The observed −0.82 pp is just above that, so the test was big enough, but not by much.
- **A/A check.** Splitting the gate 30 players at random into two halves 2,000 times flagged 4.6% of the
  splits as "significant" at α = 0.05, close to the 5% a sound test should give.
- **Game rounds** are heavily skewed (median 16–17, one player with 49,854), so they are compared with a rank
  test instead of a t-test on the mean.

### Caveat: the groups are not quite 50/50

44,700 players got gate 30 and 45,489 got gate 40. A chi-square test against a 50/50 split gives p = 0.0086.
That is below 0.05, but above the 0.001 that many teams use before treating a sample ratio mismatch as broken
randomisation. This dataset has no install dates, platforms or countries, so the cause cannot be checked
here. The share of players who never finished a round is similar in both groups (4.3% vs 4.5%), which argues
against one group simply having more inactive installs. In a real team the next step would be to ask the
engineers how players were assigned before shipping a decision.

## How it is organised

| File | What it does |
|---|---|
| `sql/01_players.sql` | `players`: one row per player, groups renamed to control / treatment |
| `sql/02_group_summary.sql` | `group_summary`: players, retained counts, rates and rounds per group |
| `src/db.py` | validates the CSV (columns, duplicates, labels, missing values) and runs the SQL in DuckDB |
| `src/stats.py` | sample ratio test, two-proportion z-test, bootstrap, Holm, power and MDE, A/A check |
| `run.py` | runs everything, writes `report/results.md` and `docs/retention_diff.png` |
| `tests/` | 21 tests: hand-checked numbers, statsmodels as a reference, and the SQL on six hand-made players |

## Run

    python -m venv .venv
    .venv\Scripts\activate            # Windows
    pip install -r requirements.txt
    python -m pytest -q
    python run.py data/cookie_cats.csv

## Data

[Mobile Games A/B Testing](https://www.kaggle.com/yufengsui/mobile-games-ab-testing) on Kaggle, first published
as a DataCamp project, from Tactile Entertainment's Cookie Cats. 90,189 players who installed the game while the
test ran; columns `userid`, `version`, `sum_gamerounds`, `retention_1`, `retention_7`. The file is not included
in this repo; put `cookie_cats.csv` in `data/`. The copy used here has SHA-256
`5ab54d761fbddcd50de7b88e4eaf7837cba4569474f50c043a4d17ee342c46bd`.
