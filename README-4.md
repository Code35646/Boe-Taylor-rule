# Bank of England Taylor rule tracker
## Prediction log

| MPC decision | Model call | Classic rule (r* = 2%) | Low r* rule (0.5%) | Actual decision |
|---|---|---|---|---|
| 17 Dec 2026 | Hike to 4.25%, split vote | 6.27% before, 6.22% after Nov CPI | 4.77% before, 4.72% after | Hold at 4%, 5-4 vote (4 for a hike to 4.25%) |

The model called the split but not the hold. Falling energy prices eased the inflation outlook, and the MPC chose not to raise rates at back-to-back meetings. Rerun with November CPI (3.6%, unchanged) and unemployment of 4.7%, both rules still sit above Bank Rate going into the February meeting.
Where "should" Bank Rate be? This project pulls UK inflation, unemployment and GDP from the ONS, and Bank Rate from the Bank of England, then compares the MPC's actual decisions since 2000 with what a Taylor rule would have set.

## The Taylor rule

John Taylor (1993) suggested that a central bank's policy rate could be described by a simple formula:

```
i = r* + π + 0.5(π − π*) + 0.5 × output gap
```

- `i` is the policy rate
- `r*` is the neutral real interest rate (Taylor used 2%)
- `π` is inflation and `π*` is the target (2% CPI for the MPC)
- the output gap is how far GDP sits above or below its potential, in %

With inflation on target and no output gap, the rule gives r* + 2%. Each extra point of inflation adds 1.5 points to the rate, so real rates rise when inflation does.

## What the code does

1. **Downloads the data** (`taylor/data.py`)
   - ONS: CPI annual rate (D7G7), core CPI (DKO8), unemployment rate 16+ (MGSX), real GDP (ABMI)
   - Bank of England database: Bank Rate (IUDBEDR)
   - Everything is cached in `data/raw/`, so later runs work offline.
2. **Estimates the output gap three ways** (`taylor/gap.py`)
   - Okun's law: gap = −2 × (unemployment − trend unemployment). This is the default because it copes with COVID far better than GDP does.
   - HP filter on log real GDP, with the 2020 to 2021 COVID quarters interpolated out of the trend so the collapse doesn't drag potential output down.
   - One-sided HP filter, re-estimated each quarter using only data available up to then. A rough view of what the MPC could have seen at the time (it doesn't account for later data revisions).
3. **Computes three rules** (`taylor/rules.py`)
   - Classic Taylor rule, r* = 2%
   - The same rule with a lower neutral rate (0.5% by default), since most estimates of r* have fallen since the financial crisis
   - An estimated MPC reaction function, fitted by OLS on 1997Q3 to 2008Q3 (from Bank of England independence up to the point Bank Rate hit its floor):

     ```
     i_t = c + ρ i_(t−1) + b_π π_t + b_y gap_t + e_t
     ```

     ρ captures rate smoothing. The long-run responses are b / (1 − ρ), with delta-method standard errors, and Newey-West standard errors on the short-run coefficients because the residuals are autocorrelated. The script checks whether the MPC met the Taylor principle (long-run inflation response above 1).
4. **Finds the episodes** where Bank Rate sat more than 1 percentage point away from the classic rule for two quarters or more, and labels them too loose, too tight, or "rule below lower bound" for the QE years when Bank Rate couldn't go any lower.
5. **Prints a snapshot** using the latest monthly CPI and unemployment figures, showing where each rule would put Bank Rate now.

## How good is the rule? (`evaluate.py`)

`python evaluate.py` runs three tests on the same data and writes them to `output/evaluation.txt`.

**1. Which version tracks Bank Rate best.** It scores 54 versions of the rule: three coefficient sets (Taylor 1993, Taylor 1999 with double the weight on the output gap, and an "inflation hawk" version), headline or core CPI, three output gaps and three neutral rates. Each is compared with quarterly Bank Rate in 1997-2008 and from 2022, leaving out 2009-2021 when Bank Rate sat at its floor.

- Best overall: Taylor 1999 with core CPI and the unemployment gap, r* 2%. Its RMSE is 3.3pp against 4.4pp for the classic rule.
- Core CPI wins almost every comparison. In 2022 headline inflation hit 11% on energy prices, and a rule built on it asked for a Bank Rate above 15%. The MPC looked through most of that, so a rule that strips out energy and food tracks what it actually did.
- Before 2009 the classic rule does about as well as anything (2.0pp). It is the post-2022 period that separates them.

**2. Does the rule help forecast next quarter's Bank Rate.** Each quarter from 2002, the model is re-estimated on data available at the time and used to forecast the next quarter's change in Bank Rate:

```
Δi(t+1) = α + λ × (rule − Bank Rate) + γ × Δi(t) + δ × Δrule(t)
```

| Model | Error vs no-change forecast | Direction right |
|---|---|---|
| No change (benchmark) | 100% | 36% |
| Momentum only (last quarter's move) | 74% | 55% |
| Rule gap only | 96% to 103% | 30% to 38% |
| Rule gap + momentum + rule change, best-fit rule | 72% | 57% |
| Rule gap + momentum + rule change, classic rule | 78% | 70% |

The rule on its own does not forecast Bank Rate: knowing that the rule sits 2 points above Bank Rate says little about whether the next move is up. Most of the forecasting power comes from momentum, because the MPC moves in runs of small steps. Adding the rule to momentum improves the direction call from 55% to 70% with the classic rule. 47 forecast quarters is a small sample, and none of the Diebold-Mariano statistics clears the 5% bar (the best is 1.74).

**3. Scorecard against actual MPC decisions.** For every change in Bank Rate since June 1997 (71 decisions), it checks what the rule said in the previous full quarter. The classic rule pointed the right way 39 times (55%). It called 19 of 36 hikes and 20 of 35 cuts, including the most recent decision: before the November 2026 hike to 4% it sat 1.85 points above Bank Rate and rising. It got the three cuts from May to December 2025 wrong: the rule sat above Bank Rate with CPI running at 2.8% to 3.8%, but the MPC cut because it expected inflation to fall. A backward-looking rule cannot see that.

Figures as of the December 2026 data refresh. The charts run to 2026Q3, the last complete quarter, so they show the classic rule at 5.6%; the snapshot in `summary.txt` uses November's monthly data and gives 6.22%.

## Running it

```bash
pip install -r requirements.txt
python run.py
```

Useful options:

```bash
python run.py --refresh           # re-download after a new ONS release
python run.py --gap hp            # GDP-based output gap instead of unemployment
python run.py --inflation core    # core CPI instead of headline
python run.py --r-star 1.0        # different neutral rate for the low-r* rule
python run.py --help              # everything else
```

Outputs land in `output/`:

| File | What it shows |
|---|---|
| `1_bank_rate_vs_taylor.png` | Bank Rate against all three rules since 2000 |
| `2_deviation_from_rule.png` | Bank Rate minus the classic rule, each quarter |
| `3_inflation_and_output_gap.png` | The inputs: CPI against target, and the three gap estimates |
| `taylor_rule_quarterly.csv` | Every series, quarterly |
| `summary.txt` | Regression output, episode table and latest snapshot |
| `4_spec_comparison.png` | RMSE of the best 10 rule specifications and the classic rule |
| `5_forecast_backtest.png` | One-quarter-ahead forecasts against actual Bank Rate |
| `evaluation.txt` | Specification ranking, forecasting backtest and decision scorecard |
| `spec_comparison.csv`, `forecast_backtest.csv`, `decision_scorecard.csv` | The full tables behind it |

For the evaluation: `python evaluate.py`.

Tests: `python -m pytest tests` (or `python tests/test_core.py`).

## Caveats

- **The output gap is unobservable.** Every estimate here is a modelling choice, and the rule's answer moves a lot depending on which one you pick. That's part of the point: running the script with `--gap unemp` and `--gap hp` shows how sensitive the conclusions are.
- **r\* is uncertain too.** A 1.5 point change in r* shifts the whole rule by 1.5 points.
- **Before December 2003** the MPC targeted 2.5% RPIX inflation, not 2% CPI. The code uses CPI throughout for consistency, so read the early years with that in mind.
- **2009 to 2021**: Bank Rate was at or near its floor and the Bank used QE instead. A Taylor rule that asks for negative rates isn't really saying policy was too tight, which is why those episodes get their own label.
- **Headline vs core inflation.** In 2022 much of the inflation came from energy and food prices. Taylor rules respond to headline inflation by default; run `--inflation core` to see how much of the "too loose" verdict survives once energy and food are stripped out.
- Data revisions: the ONS revises GDP and, to a lesser extent, labour market data. The figures here are today's vintage, not what the MPC saw at the time.

- **The estimated MPC rule may not be identified.** Between 1997 and 2008 inflation stayed close to target and Bank Rate moved within a narrow band, so there is very little variation for a regression to work with. If the long-run coefficients come out with the wrong sign, the script still reports them but leaves the estimated rule off the chart. This is a well-known problem: a central bank that keeps inflation stable removes the variation you would need to estimate how it responds to inflation.
- **Trend unemployment (u\*)** is set by an HP filter with smoothing of 10,000. Higher values let the high unemployment of the early 1990s pull u* up through the 2000s; try `--u-lambda` to see how the gap changes.

## Data sources

- Office for National Statistics time series API: <https://www.ons.gov.uk>
- Bank of England Interactive Statistical Database: <https://www.bankofengland.co.uk/boeapps/database>
- Taylor, J. B. (1993), "Discretion versus policy rules in practice", *Carnegie-Rochester Conference Series on Public Policy*, 39, 195–214.
