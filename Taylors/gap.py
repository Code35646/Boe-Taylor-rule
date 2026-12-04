"""Output gap measures.

The Taylor rule needs an output gap: how far the economy is running above or
below its sustainable level, in % of potential output. Potential output isn't
observed, so we estimate it three ways:

1. HP filter on log real GDP (two-sided). The standard textbook approach, but it
   uses future data, so it shows what we know now, not what the MPC knew then.
2. One-sided HP filter. Re-run the filter each quarter using only data up to
   that quarter. Closer to a real-time view (it ignores data revisions).
3. Unemployment gap via Okun's law: gap = -okun * (u - u*), where u* is a very
   smooth trend in unemployment. Avoids most of the COVID distortion in GDP.

The COVID collapse in 2020 drags an HP trend down around it. With covid_adjust
we linearly interpolate log GDP across 2020Q1-2021Q2 before estimating the
trend, then measure the gap against actual GDP. The collapse still shows up in
the gap; it just doesn't distort potential output on either side.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COVID_START, COVID_END = "2020-01-01", "2021-04-01"


def hp_filter(y: np.ndarray, lam: float = 1600.0) -> np.ndarray:
    """Hodrick-Prescott trend.

    Solves min_t sum (y - t)^2 + lam * sum (second difference of t)^2,
    which gives t = (I + lam * D'D)^-1 y, with D the second-difference matrix.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n < 3:
        return y.copy()
    D = np.zeros((n - 2, n))
    for i in range(n - 2):
        D[i, i : i + 3] = (1.0, -2.0, 1.0)
    return np.linalg.solve(np.eye(n) + lam * D.T @ D, y)


def hp_filter_one_sided(y: np.ndarray, lam: float = 1600.0, min_obs: int = 20) -> np.ndarray:
    """End-point of the HP trend estimated on data up to each date."""
    y = np.asarray(y, dtype=float)
    out = np.full(len(y), np.nan)
    for t in range(min_obs - 1, len(y)):
        out[t] = hp_filter(y[: t + 1], lam)[-1]
    return out


def _covid_interpolated(log_gdp: pd.Series) -> pd.Series:
    s = log_gdp.copy()
    mask = (s.index >= COVID_START) & (s.index <= COVID_END)
    s[mask] = np.nan
    return s.interpolate(method="linear", limit_area="inside")


def gdp_gap(log_gdp: pd.Series, lam: float = 1600.0, one_sided: bool = False,
            covid_adjust: bool = True) -> pd.Series:
    """Output gap in % from log real GDP."""
    s = log_gdp.dropna()
    trend_input = _covid_interpolated(s) if covid_adjust else s
    # If the sample ends inside the COVID window the tail can't be interpolated
    trend_input = trend_input.fillna(s)
    vals = trend_input.to_numpy()
    trend = hp_filter_one_sided(vals, lam) if one_sided else hp_filter(vals, lam)
    return pd.Series(100 * (s.to_numpy() - trend), index=s.index)


def unemployment_gap(unemployment: pd.Series, okun: float = 2.0,
                     lam: float = 100_000.0) -> tuple[pd.Series, pd.Series]:
    """Okun's-law output gap and the unemployment trend (u*) behind it."""
    u = unemployment.dropna()
    u_star = pd.Series(hp_filter(u.to_numpy(), lam), index=u.index)
    return -okun * (u - u_star), u_star


def add_gaps(q: pd.DataFrame, okun: float = 2.0, u_lambda: float = 10_000.0) -> pd.DataFrame:
    q = q.copy()
    q["gap_hp"] = gdp_gap(q["log_gdp"])
    q["gap_hp_onesided"] = gdp_gap(q["log_gdp"], one_sided=True)
    q["gap_unemp"], q["u_star"] = unemployment_gap(q["unemployment"], okun=okun, lam=u_lambda)
    return q
