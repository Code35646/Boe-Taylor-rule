"""Bank of England Taylor rule tracker.

Usage
-----
    python run.py                     # use cached data if present, otherwise download
    python run.py --refresh           # force a fresh download (do this after new ONS releases)
    python run.py --gap hp            # output gap from an HP filter on GDP
    python run.py --inflation core    # use core CPI instead of headline
    python run.py --r-star 1.0        # change the neutral real rate in the "low r*" rule

Outputs go to output/: three charts, a CSV of every quarterly series, and a
text summary with the estimated reaction function, the episodes where Bank Rate
strayed from the rule, and a snapshot of what the rule says today.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from taylor import data, gap, plots, rules

OUT = Path(__file__).resolve().parent / "output"

GAP_LABELS = {
    "unemp": "unemployment gap (Okun's law)",
    "hp": "HP-filter GDP gap",
    "hp_onesided": "one-sided HP-filter GDP gap",
}
INFLATION_COLS = {"cpi": ("cpi", "CPI"), "core": ("core_cpi", "Core CPI")}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--refresh", action="store_true", help="re-download all series")
    p.add_argument("--start", default="2000", help="first year to chart (default 2000)")
    p.add_argument("--gap", choices=GAP_LABELS, default="unemp", help="output gap measure")
    p.add_argument("--inflation", choices=INFLATION_COLS, default="cpi")
    p.add_argument("--okun", type=float, default=2.0, help="Okun's law coefficient (default 2)")
    p.add_argument("--u-lambda", type=float, default=10_000.0,
                   help="HP smoothing for trend unemployment u* (default 10000; higher = smoother)")
    p.add_argument("--show-estimated", action="store_true",
                   help="plot the estimated MPC rule even if its coefficients have the wrong sign")
    p.add_argument("--r-star", type=float, default=0.5,
                   help="neutral real rate for the low-r* rule (classic rule always uses 2)")
    p.add_argument("--est-start", default="1997Q3",
                   help="start of the reaction function sample (default 1997Q3, after BoE independence)")
    p.add_argument("--est-end", default="2008Q3",
                   help="end of the reaction function sample (default 2008Q3, before the rate floor)")
    p.add_argument("--threshold", type=float, default=1.0,
                   help="pp gap from the rule that counts as an episode (default 1.0)")
    return p.parse_args()


def quarter_ts(s: str) -> pd.Timestamp:
    return pd.Period(s, freq="Q").to_timestamp()


def snapshot(raw, q, args, infl_col, rf) -> str:
    """Rule-implied rate using the latest monthly data, for the next MPC meeting."""
    infl_raw = raw["cpi"] if infl_col == "cpi" else raw["core_cpi"]
    pi, pi_date = infl_raw.iloc[-1], infl_raw.index[-1]
    rate, rate_date = raw["bank_rate"].iloc[-1], raw["bank_rate"].index[-1]

    if args.gap == "unemp":
        u = raw["unemployment"]
        u_star_last = q["u_star"].dropna().iloc[-1]
        g = -args.okun * (u.iloc[-1] - u_star_last)
        g_note = f"unemployment {u.iloc[-1]:.1f}% ({u.index[-1]:%b %Y}) vs trend {u_star_last:.1f}%"
    else:
        col = "gap_hp" if args.gap == "hp" else "gap_hp_onesided"
        last = q[col].dropna()
        g = last.iloc[-1]
        g_note = f"GDP gap for {last.index[-1].year}Q{last.index[-1].quarter}"

    classic = rules.taylor_rule(pi, g, r_star=2.0)
    low = rules.taylor_rule(pi, g, r_star=args.r_star)
    est = rf.target(pi, g)
    lines = [
        "Snapshot from the latest data",
        f"  Bank Rate:  {rate:.2f}%  (as of {rate_date:%d %b %Y})",
        f"  Inflation:  {pi:.1f}%  ({INFLATION_COLS[args.inflation][1]}, {pi_date:%b %Y})",
        f"  Output gap: {g:+.2f}%  ({g_note})",
        f"  Classic Taylor rule (r* = 2):        {classic:5.2f}%   ({rate - classic:+.2f}pp vs Bank Rate)",
        f"  Taylor rule with r* = {args.r_star:g}:          {low:5.2f}%   ({rate - low:+.2f}pp vs Bank Rate)",
    ]
    if rf.is_sensible():
        lines.append(f"  Pre-2008 estimated MPC rule:         {est:5.2f}%   ({rate - est:+.2f}pp vs Bank Rate)")
    return "\n".join(lines)


def main():
    args = parse_args()
    OUT.mkdir(exist_ok=True)
    infl_col, infl_label = INFLATION_COLS[args.inflation]
    gap_col = {"unemp": "gap_unemp", "hp": "gap_hp", "hp_onesided": "gap_hp_onesided"}[args.gap]

    print("Loading data...")
    raw = data.load_raw(refresh=args.refresh)
    q = gap.add_gaps(data.build_quarterly(raw), okun=args.okun, u_lambda=args.u_lambda)

    pi, g = q[infl_col], q[gap_col]
    q["taylor_classic"] = rules.taylor_rule(pi, g, r_star=2.0)
    q["taylor_low_rstar"] = rules.taylor_rule(pi, g, r_star=args.r_star)

    rf = rules.estimate_reaction_function(
        q["bank_rate"], pi, g, start=quarter_ts(args.est_start), end=quarter_ts(args.est_end)
    )
    q["estimated_rule"] = rf.target(pi, g)

    view = q.loc[f"{args.start}-01-01":].dropna(subset=["bank_rate", infl_col, gap_col])
    view = view.copy()
    view["deviation"] = view["bank_rate"] - view["taylor_classic"]

    rule_labels = {
        "taylor_classic": "Classic Taylor rule (r* = 2%)",
        "taylor_low_rstar": f"Taylor rule, low r* ({args.r_star:g}%)",
    }
    if rf.is_sensible() or args.show_estimated:
        rule_labels["estimated_rule"] = f"Estimated MPC rule ({rf.start} to {rf.end} fit)"
    files = [
        plots.plot_rates(view, rule_labels, OUT / "1_bank_rate_vs_taylor.png"),
        plots.plot_deviation(view["deviation"], "classic Taylor rule", OUT / "2_deviation_from_rule.png"),
        plots.plot_inputs(view, infl_col, infl_label, OUT / "3_inflation_and_output_gap.png"),
    ]
    view.to_csv(OUT / "taylor_rule_quarterly.csv", float_format="%.3f")

    episodes = rules.find_episodes(view["deviation"], view["taylor_classic"], threshold=args.threshold)
    settings = (f"Settings: inflation = {infl_label}, output gap = {GAP_LABELS[args.gap]}, "
                f"Okun = {args.okun:g}, u* smoothing = {args.u_lambda:g}, inflation target = 2%")
    report = "\n\n".join([
        settings,
        rf.summary(),
        f"Episodes where Bank Rate sat more than {args.threshold:g}pp from the classic rule:\n"
        + (episodes.to_string(index=False) if len(episodes) else "  none"),
        snapshot(raw, q, args, infl_col, rf),
    ])
    (OUT / "summary.txt").write_text(report + "\n")
    print("\n" + report + "\n")
    print("Saved:", *[f.name for f in files], "taylor_rule_quarterly.csv", "summary.txt", sep="\n  ")


if __name__ == "__main__":
    main()
