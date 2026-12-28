"""How good is the Taylor rule at explaining and predicting Bank Rate?

Usage
-----
    python evaluate.py              # uses the cached data from run.py
    python evaluate.py --refresh    # re-download first

Three tests, written to output/:
  1. Specification comparison: 54 versions of the rule (neutral rate,
     inflation measure, output gap, coefficients) scored against Bank Rate.
  2. Forecasting backtest: one-quarter-ahead forecasts of Bank Rate, each made
     with data available at the time, against a no-change benchmark.
  3. Decision scorecard: every change in Bank Rate since 1997, and whether the
     rule pointed the right way in the quarter before.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from taylor import data, gap, rules  # noqa: E402
from taylor import evaluate as ev  # noqa: E402
from taylor.plots import GRID, INK, INK_2, SERIES, SOURCE  # noqa: E402

OUT = Path(__file__).resolve().parent / "output"

PERIODS = {
    "pre2009": ("1997-07-01", "2008-10-01"),   # BoE independence to the rate floor
    "post2022": ("2022-01-01", "2030-12-31"),  # since rates left the floor
    "all": ("1997-07-01", "2030-12-31"),       # both, lower-bound quarters excluded
}
PERIOD_NAMES = {"pre2009": "1997-2008", "post2022": "2022 on", "all": "Both periods"}


def spec_label(row) -> str:
    gap_name = {"unemp": "unemployment gap", "hp": "HP GDP gap", "hp_onesided": "real-time HP gap"}[row["gap"]]
    infl = "core CPI" if row["inflation"] == "core" else "CPI"
    return f"{row['coefficients']}, {infl}, {gap_name}, r* {row['r_star']:g}%"


def rule_series(q, row) -> pd.Series:
    a_pi, a_y = ev.COEFS[row["coefficients"]]
    return rules.taylor_rule(q[ev.INFL_COLS[row["inflation"]]], q[ev.GAP_COLS[row["gap"]]],
                             r_star=row["r_star"], a_pi=a_pi, a_y=a_y)


def plot_specs(specs: pd.DataFrame, path: Path, top: int = 10):
    """Best `top` specifications by RMSE over both periods, plus the classic rule."""
    df = specs.sort_values("rmse_all").head(top).copy()
    classic = specs[(specs.coefficients == "Taylor 1993") & (specs.inflation == "cpi")
                    & (specs.gap == "unemp") & (specs.r_star == 2.0)]
    if classic.index[0] not in df.index:
        df = pd.concat([df, classic])
    df = df.iloc[::-1]
    labels = [spec_label(r) for _, r in df.iterrows()]
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=150)
    y = np.arange(len(df))
    h = 0.38
    ax.barh(y + h / 2, df["rmse_pre2009"], height=h, color=SERIES[0], label="1997-2008")
    ax.barh(y - h / 2, df["rmse_post2022"], height=h, color=SERIES[1], label="2022 on")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5, color=INK)
    for i, lab in enumerate(labels):
        if "Taylor 1993, CPI, unemployment gap, r* 2%" == lab:
            ax.get_yticklabels()[i].set_fontweight("bold")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=INK_2, labelsize=9)
    ax.set_xlabel("Root mean squared gap between rule and Bank Rate (percentage points)", color=INK_2, fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 1.06), ncol=2)
    fig.suptitle("Which Taylor rule tracks Bank Rate best?", x=0.02, ha="left", fontsize=14,
                 fontweight="bold", color=INK)
    fig.text(0.02, 0.925, f"Best {top} of {len(specs)} specifications, ranked over both periods "
             "(classic rule in bold). Lower-bound years 2009-2021 excluded.", fontsize=9, color=INK_2)
    fig.text(0.02, 0.01, SOURCE, fontsize=7.5, color=INK_2)
    fig.subplots_adjust(left=0.38, right=0.97, top=0.88, bottom=0.11)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_backtest(bt: ev.Backtest, label: str, path: Path):
    fc = bt.forecasts
    best = "Rule gap + momentum + rule change"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=150, sharey=True,
                             gridspec_kw={"width_ratios": [2.2, 1.3]})
    for ax, (start, end) in zip(axes, [("2001-01-01", "2009-01-01"), ("2022-01-01", "2031-01-01")]):
        part = fc.loc[start:end]
        if part.empty:
            ax.set_visible(False)
            continue
        actual = part["rate_now"] + part["actual_change"]
        ax.plot(part.index, actual, "-", color=INK, lw=1.8, label="Actual Bank Rate", zorder=2)
        ax.plot(part.index, part["rate_now"] + part["Momentum only"], "o", ms=3.5, color=SERIES[2],
                label="Forecast: momentum only")
        ax.plot(part.index, part["rate_now"] + part[best], "o", ms=3.5, color=SERIES[0],
                label="Forecast: rule gap + momentum + rule change")
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK_2, labelsize=9)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0].set_ylabel("Bank Rate, quarterly average (%)", color=INK_2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    s = bt.scores.set_index("model")
    fig.suptitle("Forecasting next quarter's Bank Rate", x=0.02, ha="left", fontsize=14,
                 fontweight="bold", color=INK)
    fig.text(0.02, 0.87,
             f"Each forecast uses only data available at the time. Rule: {label}.\n"
             f"Error vs no-change forecast: momentum {s.loc['Momentum only', 'vs_random_walk']:.0%}, "
             f"with the rule {s.loc[best, 'vs_random_walk']:.0%}.", fontsize=9, color=INK_2)
    fig.text(0.02, 0.01, SOURCE + " The 2009-2021 lower-bound years are left out.", fontsize=7.5, color=INK_2)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.12, wspace=0.06)
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--refresh", action="store_true", help="re-download all series")
    p.add_argument("--okun", type=float, default=2.0)
    p.add_argument("--u-lambda", type=float, default=10_000.0)
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)

    raw = data.load_raw(refresh=args.refresh)
    q = gap.add_gaps(data.build_quarterly(raw), okun=args.okun, u_lambda=args.u_lambda)

    # 1. Specifications
    specs = ev.compare_specifications(q, PERIODS)
    specs.insert(0, "specification", [spec_label(r) for _, r in specs.iterrows()])
    specs.round(3).to_csv(OUT / "spec_comparison.csv", index=False)
    best_all = specs.sort_values("rmse_all").iloc[0]
    best_recent = specs.sort_values("rmse_post2022").iloc[0]

    # 2. Backtests for four rules
    candidates = {
        "Classic (CPI, unemployment gap, r* 2%)": rules.taylor_rule(q["cpi"], q["gap_unemp"], r_star=2.0),
        "Taylor 1999 (CPI, unemployment gap, r* 2%)": rules.taylor_rule(q["cpi"], q["gap_unemp"], r_star=2.0, a_y=1.0),
        "Real-time (CPI, one-sided HP gap, r* 1%)": rules.taylor_rule(q["cpi"], q["gap_hp_onesided"], r_star=1.0),
        f"Best fit ({spec_label(best_all)})": rule_series(q, best_all),
    }
    bt_rows, backtests = [], {}
    for name, series in candidates.items():
        q["_rule"] = series
        bt = ev.forecast_backtest(q, "_rule")
        backtests[name] = bt
        for _, r in bt.scores.iterrows():
            bt_rows.append({"rule": name, **r.to_dict()})
    bt_table = pd.DataFrame(bt_rows)
    bt_table.round(3).to_csv(OUT / "forecast_backtest.csv", index=False)
    full = bt_table[bt_table.model == "Rule gap + momentum + rule change"]
    best_bt_name = full.sort_values("rmse_pp").iloc[0]["rule"]

    # 3. Decision scorecard (classic rule and best fit)
    decisions = ev.rate_decisions(raw["bank_rate"])
    q["_rule"] = candidates["Classic (CPI, unemployment gap, r* 2%)"]
    card, card_sum = ev.decision_scorecard(decisions, q, "_rule")
    card.to_csv(OUT / "decision_scorecard.csv", index=False)
    q["_rule"] = candidates[best_bt_name]
    card_best, card_best_sum = ev.decision_scorecard(decisions, q, "_rule")
    q.drop(columns="_rule", inplace=True)

    files = [
        plot_specs(specs, OUT / "4_spec_comparison.png"),
        plot_backtest(backtests[best_bt_name], best_bt_name, OUT / "5_forecast_backtest.png"),
    ]

    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 60)
    top = specs.sort_values("rmse_all").head(8)[["specification", "rmse_pre2009", "rmse_post2022",
                                                  "rmse_all", "bias_all"]]
    show_bt = bt_table.copy()
    show_bt["rmse_pp"] = show_bt["rmse_pp"].round(3)
    show_bt["vs_random_walk"] = (show_bt["vs_random_walk"] * 100).round(0).astype(int).astype(str) + "%"
    show_bt["direction_hit_rate"] = (show_bt["direction_hit_rate"] * 100).round(0).astype(int).astype(str) + "%"
    show_bt["dm_vs_random_walk"] = show_bt["dm_vs_random_walk"].round(2)
    fmt_sum = lambda s: s.assign(hit_rate=(s["hit_rate"] * 100).round(0).astype(int).astype(str) + "%").to_string(index=False)

    report = "\n\n".join([
        "1. SPECIFICATION COMPARISON",
        f"{len(specs)} rules scored against quarterly Bank Rate, 2009Q2-2021Q4 excluded (rate at its floor).\n"
        "RMSE and bias in percentage points; bias above zero means the rule sat above Bank Rate.\n\n"
        + top.round(2).to_string(index=False),
        f"Best over both periods: {best_all['specification']} (RMSE {best_all['rmse_all']:.2f}pp)\n"
        f"Best since 2022:        {best_recent['specification']} (RMSE {best_recent['rmse_post2022']:.2f}pp)",
        "2. FORECASTING BACKTEST",
        "One-quarter-ahead forecasts of the change in Bank Rate, re-estimated each quarter on data available\n"
        "at the time. The neutral rate r* only moves the regression constant, so it makes no difference here. vs_random_walk = RMSE as a share of the no-change forecast's (below 100% is better).\n"
        "direction_hit_rate = share of quarters where the forecast got hike / hold / cut right (0.1pp band).\n"
        "dm_vs_random_walk = Diebold-Mariano statistic; above about 2 means significantly better.\n\n"
        + show_bt.to_string(index=False),
        "3. DECISION SCORECARD",
        "Every change in Bank Rate since June 1997, against what the rule said in the previous full quarter.\n\n"
        "Classic rule:\n" + fmt_sum(card_sum) + f"\n\n{best_bt_name}:\n" + fmt_sum(card_best_sum),
        "Most recent decisions (classic rule):\n" + card.tail(10).to_string(index=False),
    ])
    (OUT / "evaluation.txt").write_text(report + "\n")
    print(report)
    print("\nSaved:", *[f.name for f in files], "spec_comparison.csv", "forecast_backtest.csv",
          "decision_scorecard.csv", "evaluation.txt", sep="\n  ")


if __name__ == "__main__":
    main()
