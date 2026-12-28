"""Model comparison, forecasting backtest and a scorecard against actual MPC decisions.

Three questions:

1. Which version of the rule tracks Bank Rate best?  (compare_specifications)
   Every combination of neutral rate, inflation measure, output gap and
   coefficient set, scored on how far it sat from Bank Rate in the quarters when
   Bank Rate was free to move.

2. Does the rule help forecast next quarter's Bank Rate?  (forecast_backtest)
   A partial-adjustment model, Bank Rate closes part of its gap to the rule each
   quarter, re-estimated every quarter on data available at the time and
   compared with the naive forecast of no change.

3. Did the rule point the right way before the MPC actually moved?  (decision_scorecard)
   Every change in Bank Rate since BoE independence, checked against what the
   rule was saying in the quarter before.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from . import rules

# Bank Rate sat at or near its floor from March 2009 until the first hike in
# December 2021. A Taylor rule cannot be judged on those quarters: the MPC used
# QE instead, so they are left out of every score.
ELB_START, ELB_END = "2009-04-01", "2021-10-01"

COEFS = {
    # name: (a_pi, a_y)
    "Taylor 1993": (0.5, 0.5),
    "Taylor 1999": (0.5, 1.0),
    "Inflation hawk": (1.0, 0.5),
}
GAP_COLS = {"unemp": "gap_unemp", "hp": "gap_hp", "hp_onesided": "gap_hp_onesided"}
INFL_COLS = {"cpi": "cpi", "core": "core_cpi"}
R_STARS = (0.5, 1.0, 2.0)


def free_quarters(index: pd.DatetimeIndex) -> np.ndarray:
    """True for quarters outside the effective lower bound period."""
    return ~((index >= ELB_START) & (index <= ELB_END))


def _score(actual: pd.Series, fitted: pd.Series) -> dict:
    err = (fitted - actual).dropna()
    if len(err) == 0:
        return {"n": 0, "rmse": np.nan, "bias": np.nan, "corr": np.nan}
    a = actual.loc[err.index]
    return {
        "n": len(err),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(err.mean()),
        "corr": float(np.corrcoef(a, fitted.loc[err.index])[0, 1]) if len(err) > 2 else np.nan,
    }


# --------------------------------------------------------------------------
# 1. Specification comparison
# --------------------------------------------------------------------------

def compare_specifications(q: pd.DataFrame, periods: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """Score every rule specification against Bank Rate in each period.

    `periods` maps a label to (start, end) dates. ELB quarters are dropped.
    Returns one row per specification, sorted by RMSE in the first period.
    """
    rows = []
    for (coef_name, (a_pi, a_y)), infl, gap_key, r_star in product(
            COEFS.items(), INFL_COLS, GAP_COLS, R_STARS):
        fitted = rules.taylor_rule(q[INFL_COLS[infl]], q[GAP_COLS[gap_key]], r_star=r_star,
                                   a_pi=a_pi, a_y=a_y)
        row = {"coefficients": coef_name, "inflation": infl, "gap": gap_key, "r_star": r_star}
        for label, (start, end) in periods.items():
            sl = q.loc[start:end]
            mask = free_quarters(sl.index)
            s = _score(sl["bank_rate"][mask], fitted.loc[sl.index][mask])
            row[f"rmse_{label}"] = s["rmse"]
            row[f"bias_{label}"] = s["bias"]
            row[f"n_{label}"] = s["n"]
        rows.append(row)
    out = pd.DataFrame(rows)
    first = next(iter(periods))
    return out.sort_values(f"rmse_{first}").reset_index(drop=True)


# --------------------------------------------------------------------------
# 2. Forecasting backtest
# --------------------------------------------------------------------------

FORECAST_MODELS = {
    # name: regressors for next quarter's change in Bank Rate
    "Random walk (no change)": [],
    "Momentum only": ["di"],
    "Rule gap only": ["gap"],
    "Rule gap + momentum + rule change": ["gap", "di", "drule"],
}


@dataclass
class Backtest:
    rule_col: str
    scores: pd.DataFrame          # one row per forecasting model
    forecasts: pd.DataFrame       # quarter-by-quarter forecasts from every model


def _direction(x, band: float):
    x = np.asarray(x, dtype=float)
    return np.where(np.abs(x) >= band, np.sign(x), 0.0)


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, lags: int = 1) -> float:
    """Diebold-Mariano statistic on squared errors.

    d_t = e1^2 - e2^2. A positive value says forecast 1 has the larger errors,
    so forecast 2 is more accurate; above about 2 is significant at 5%.
    HAC variance with `lags` Bartlett lags.
    """
    d = np.asarray(e1) ** 2 - np.asarray(e2) ** 2
    n = len(d)
    if n < 8:
        return np.nan
    dc = d - d.mean()
    var = dc @ dc / n
    for L in range(1, lags + 1):
        var += 2 * (1 - L / (lags + 1)) * (dc[L:] @ dc[:-L]) / n
    return float(d.mean() / np.sqrt(var / n)) if var > 0 else np.nan


def forecast_backtest(q: pd.DataFrame, rule_col: str, first_forecast: str = "2002-01-01",
                      min_obs: int = 16, band: float = 0.1) -> Backtest:
    """One-quarter-ahead forecasts of Bank Rate, re-estimated every quarter.

    Each model regresses next quarter's change in Bank Rate on information
    known at quarter t:
        gap   = rule_t - i_t           (how far Bank Rate sits from the rule)
        di    = i_t - i_(t-1)          (momentum: the MPC tends to move in runs)
        drule = rule_t - rule_(t-1)    (which way the rule is heading)
    Coefficients come from an expanding window that ends at t, so no forecast
    uses data from its own future. Quarters touching the lower-bound period are
    left out of estimation and scoring. `band` (pp) is the move that counts as a
    hike or cut when scoring direction.
    """
    df = pd.DataFrame({"i": q["bank_rate"], "rule": q[rule_col]}).dropna()
    df["gap"] = df["rule"] - df["i"]
    df["di"] = df["i"].diff()
    df["drule"] = df["rule"].diff()
    df["di_next"] = df["i"].shift(-1) - df["i"]
    one_q = pd.offsets.QuarterBegin(1)
    df["free"] = (free_quarters(df.index) & free_quarters(df.index + one_q)
                  & free_quarters(df.index - one_q))

    rows = []
    for t in df.index[df.index >= first_forecast]:
        if pd.isna(df.at[t, "di_next"]) or not df.at[t, "free"]:
            continue
        hist = df.loc[: t - one_q]                       # outcome of t-1 is known at t
        hist = hist[hist["free"]].dropna(subset=["di_next", "di", "drule"])
        if len(hist) < min_obs:
            continue
        row = {"date": t + one_q, "actual_change": df.at[t, "di_next"], "rate_now": df.at[t, "i"]}
        for name, feats in FORECAST_MODELS.items():
            if not feats:
                row[name] = 0.0
                continue
            X = np.column_stack([np.ones(len(hist))] + [hist[f] for f in feats])
            b = np.linalg.lstsq(X, hist["di_next"].to_numpy(), rcond=None)[0]
            row[name] = b[0] + sum(b[k + 1] * df.at[t, f] for k, f in enumerate(feats))
        rows.append(row)
    fc = pd.DataFrame(rows).set_index("date")

    actual = fc["actual_change"].to_numpy()
    e_rw = fc["Random walk (no change)"].to_numpy() - actual
    act_dir = _direction(actual, band)
    scores = []
    for name in FORECAST_MODELS:
        e = fc[name].to_numpy() - actual
        scores.append({
            "model": name,
            "forecasts": len(fc),
            "rmse_pp": float(np.sqrt(np.mean(e ** 2))),
            "vs_random_walk": float(np.sqrt(np.mean(e ** 2)) / np.sqrt(np.mean(e_rw ** 2))),
            "direction_hit_rate": float((_direction(fc[name], band) == act_dir).mean()),
            "dm_vs_random_walk": np.nan if name.startswith("Random") else diebold_mariano(e_rw, e),
        })
    return Backtest(rule_col=rule_col, scores=pd.DataFrame(scores), forecasts=fc)


# --------------------------------------------------------------------------
# 3. Scorecard against actual MPC decisions
# --------------------------------------------------------------------------

def rate_decisions(bank_rate_daily: pd.Series, start: str = "1997-06-01") -> pd.DataFrame:
    """Every change in Bank Rate (one row per decision that moved the rate)."""
    s = bank_rate_daily.loc[start:]
    ch = s.diff()
    ev = ch[ch.abs() > 1e-9]
    return pd.DataFrame({"date": ev.index, "new_rate": s.loc[ev.index].to_numpy(),
                         "change": ev.to_numpy()})


def decision_scorecard(decisions: pd.DataFrame, q: pd.DataFrame, rule_col: str,
                       band: float = 0.25) -> tuple[pd.DataFrame, pd.DataFrame]:
    """For each rate change, what was the rule saying beforehand?

    Two signals, both from the last full quarter before the decision:
      level:     rule minus the Bank Rate in force just before the decision.
                 Above +band says hike, below -band says cut, otherwise neutral.
      direction: change in the rule over that quarter. Rising by more than
                 band/2 says hike, falling says cut.
    Returns the decision-by-decision table and a hit-rate summary per signal.
    """
    rows = []
    for _, d in decisions.iterrows():
        prev_q = (pd.Period(d["date"], freq="Q") - 1).to_timestamp()
        prev_q2 = (pd.Period(d["date"], freq="Q") - 2).to_timestamp()
        if prev_q not in q.index or prev_q2 not in q.index:
            continue
        rule_now, rule_before = q.at[prev_q, rule_col], q.at[prev_q2, rule_col]
        if pd.isna(rule_now) or pd.isna(rule_before):
            continue
        rate_before = d["new_rate"] - d["change"]
        level = rule_now - rate_before
        drift = rule_now - rule_before
        move = "hike" if d["change"] > 0 else "cut"
        level_call = "hike" if level > band else "cut" if level < -band else "neutral"
        dir_call = "hike" if drift > band / 2 else "cut" if drift < -band / 2 else "neutral"
        rows.append({
            "date": d["date"].date(),
            "move": move,
            "change_pp": round(d["change"], 2),
            "rule_minus_rate_pp": round(level, 2),
            "level_call": level_call,
            "rule_change_pp": round(drift, 2),
            "direction_call": dir_call,
        })
    tab = pd.DataFrame(rows)
    summary = []
    for sig in ("level_call", "direction_call"):
        right = tab[sig] == tab["move"]
        wrong = (tab[sig] != "neutral") & ~right
        summary.append({
            "signal": "Level (rule above or below Bank Rate)" if sig == "level_call"
                      else "Direction (rule rising or falling)",
            "decisions": len(tab),
            "right_way": int(right.sum()),
            "wrong_way": int(wrong.sum()),
            "neutral": int((tab[sig] == "neutral").sum()),
            "hikes_called": f"{int((right & (tab['move'] == 'hike')).sum())} of {int((tab['move'] == 'hike').sum())}",
            "cuts_called": f"{int((right & (tab['move'] == 'cut')).sum())} of {int((tab['move'] == 'cut').sum())}",
            "hit_rate": float(right.mean()) if len(tab) else np.nan,
        })
    return tab, pd.DataFrame(summary)
