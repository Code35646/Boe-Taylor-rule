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
