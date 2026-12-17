"""Taylor rules, an estimated MPC reaction function, and deviation analysis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PI_STAR = 2.0  # MPC's CPI inflation target since December 2003


def taylor_rule(inflation, gap, r_star: float = 2.0, pi_star: float = PI_STAR,
                a_pi: float = 0.5, a_y: float = 0.5):
    """Taylor (1993): i = r* + pi + a_pi * (pi - pi*) + a_y * gap.

    With a_pi = a_y = 0.5 and r* = 2 this is Taylor's original rule.
    The nominal rate responds 1 + a_pi to a 1pp rise in inflation, so the real
    rate rises (the "Taylor principle").
    """
    return r_star + inflation + a_pi * (inflation - pi_star) + a_y * gap


# --------------------------------------------------------------------------
# Estimated reaction function
# --------------------------------------------------------------------------

def ols_newey_west(y: np.ndarray, X: np.ndarray, lags: int = 4):
    """OLS with Newey-West (HAC) standard errors, Bartlett kernel."""
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    Xe = X * e[:, None]
    S = Xe.T @ Xe
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = Xe[L:].T @ Xe[:-L]
        S += w * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv * n / (n - k)
    r2 = 1 - (e @ e) / np.sum((y - y.mean()) ** 2)
    return beta, np.sqrt(np.diag(cov)), cov, r2


@dataclass
class ReactionFunction:
    start: str
    end: str
    n: int
    params: pd.Series     # c, rho, b_pi, b_y
    se: pd.Series
    r2: float
    long_run: pd.Series   # intercept, beta_pi, beta_y
    long_run_se: pd.Series

    def is_sensible(self) -> bool:
        """Economically sensible estimate: smoothing below 1, positive responses."""
        lr = self.long_run
        return self.params["rho"] < 0.97 and lr["beta_pi"] > 0 and lr["beta_y"] > 0

    def target(self, inflation, gap):
        """Rate the estimated rule aims for once smoothing has played out."""
        lr = self.long_run
        return lr["intercept"] + lr["beta_pi"] * inflation + lr["beta_y"] * gap

    def summary(self) -> str:
        p, se, lr, lse = self.params, self.se, self.long_run, self.long_run_se
        lines = [
            f"Estimated reaction function, {self.start} to {self.end} (n = {self.n}, R^2 = {self.r2:.3f})",
            "  i_t = c + rho * i_(t-1) + b_pi * pi_t + b_y * gap_t + e_t   (Newey-West SEs, 4 lags)",
        ]
        for name in p.index:
            t = p[name] / se[name]
            lines.append(f"    {name:<6} {p[name]:8.3f}   (se {se[name]:.3f}, t = {t:5.2f})")
        lines.append("  Long-run response (coefficient / (1 - rho)), delta-method SEs:")
        for name in lr.index:
            lines.append(f"    {name:<10} {lr[name]:8.3f}   (se {lse[name]:.3f})")
        verdict = "satisfied" if lr["beta_pi"] > 1 else "NOT satisfied"
        lines.append(f"  Taylor principle (beta_pi > 1): {verdict}")
        if p["rho"] >= 0.97:
            lines.append("  Warning: rho is close to or above 1, so the long-run coefficients are unreliable.")
        if not self.is_sensible():
            lines.append("  Warning: a long-run response has the wrong sign. Inflation and the output gap\n"
                         "  moved too little in this sample to pin down the MPC's reaction, so the\n"
                         "  estimated rule is left off the chart (use --show-estimated to force it).")
        return "\n".join(lines)


def estimate_reaction_function(rate: pd.Series, inflation: pd.Series, gap: pd.Series,
                               start: str, end: str, lags: int = 4) -> ReactionFunction:
    """Partial-adjustment Taylor rule estimated by OLS.

    i_t = c + rho * i_(t-1) + b_pi * pi_t + b_y * gap_t + e_t

    rho captures interest-rate smoothing: the MPC moves gradually towards its
    target. Long-run responses are b / (1 - rho).
    """
    df = pd.DataFrame({"i": rate, "i_lag": rate.shift(1), "pi": inflation, "gap": gap})
    df = df.loc[start:end].dropna()
    if len(df) < 12 or df["i"].std() < 1e-6:
        raise ValueError(
            f"Not enough variation to estimate the reaction function over {start:%Y-%m} to {end:%Y-%m} "
            f"({len(df)} usable quarters). Try a different --est-start / --est-end."
        )
    X =np.column_stack([np.ones(len(df)), df["i_lag"], df["pi"], df["gap"]])
    beta, se, cov, r2 = ols_newey_west(df["i"].to_numpy(), X, lags=lags)
    names = ["c", "rho", "b_pi", "b_y"]
    c, rho, b_pi, b_y = beta

    # Long-run coefficients g(beta) = (c, b_pi, b_y) / (1 - rho) and their
    # delta-method standard errors.
    k = 1 - rho
    lr = np.array([c, b_pi, b_y]) / k
    J = np.zeros((3, 4))
    for row, col in enumerate([0, 2, 3]):
        J[row, col] = 1 / k
        J[row, 1] = beta[col] / k**2
    lr_se = np.sqrt(np.diag(J @ cov @ J.T))

    lr_names = ["intercept", "beta_pi", "beta_y"]
    return ReactionFunction(
        start=f"{df.index[0].year}Q{df.index[0].quarter}",
        end=f"{df.index[-1].year}Q{df.index[-1].quarter}",
        n=len(df),
        params=pd.Series(beta, index=names),
        se=pd.Series(se, index=names),
        r2=r2,
        long_run=pd.Series(lr, index=lr_names),
        long_run_se=pd.Series(lr_se, index=lr_names),
    )


# --------------------------------------------------------------------------
# Deviations
# --------------------------------------------------------------------------

def find_episodes(deviation: pd.Series, rule: pd.Series, threshold: float = 1.0,
                  min_quarters: int = 2, elb: float = 0.75) -> pd.DataFrame:
    """Runs of quarters where Bank Rate sat more than `threshold` pp from the rule.

    A run where the rule is below the effective lower bound is labelled
    separately: Bank Rate couldn't follow it, and QE did part of the work.
    """
    sign = np.sign(deviation.where(deviation.abs() > threshold, 0))
    runs, current = [], None
    for date, sgn in sign.items():
        if sgn != 0 and current is not None and current["sign"] == sgn:
            current["end"] = date
        else:
            if current is not None:
                runs.append(current)
            current = {"sign": sgn, "start": date, "end": date} if sgn != 0 else None
    if current is not None:
        runs.append(current)

    rows = []
    for r in runs:
        d = deviation.loc[r["start"]: r["end"]]
        if len(d) < min_quarters:
            continue
        rule_min = rule.loc[r["start"]: r["end"]].min()
        if r["sign"] < 0:
            label = "too loose"
        elif rule_min < elb:
            label = "rule below lower bound (QE era)"
        else:
            label = "too tight"
        rows.append({
            "start": f"{r['start'].year}Q{r['start'].quarter}",
            "end": f"{r['end'].year}Q{r['end'].quarter}",
            "quarters": len(d),
            "verdict": label,
            "avg_gap_pp": round(d.mean(), 2),
            "largest_gap_pp": round(d.loc[d.abs().idxmax()], 2),
        })
    return pd.DataFrame(rows)
