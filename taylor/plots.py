"""Charts. Light theme, one y-axis per panel, direct labels on the lines."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
SHADE = "#f2f2f2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed order, never cycled
LOOSE, TIGHT = "#ec4647", "#257de0"  # diverging poles

# Bank Rate was cut to 0.5% in March 2009 and first raised again in December 2021
ELB_START, ELB_END = pd.Timestamp("2009-03-05"), pd.Timestamp("2021-12-16")

SOURCE = "Source: ONS (CPI, unemployment, GDP), Bank of England (Bank Rate). Author's calculations."


def _style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_minor_locator(mdates.YearLocator(1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def _shade_elb(ax, label=True):
    ax.axvspan(ELB_START, ELB_END, color=SHADE, zorder=0, linewidth=0)
    if label:
        ax.text(ELB_START + (ELB_END - ELB_START) / 2, 0.97,
                "Bank Rate at 0.75% or below, QE in use",
                transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=8, color=INK_2)


def _end_label(ax, s: pd.Series, text: str, color: str, dy: float = 0.0):
    s = s.dropna()
    ax.annotate(text, xy=(s.index[-1], s.iloc[-1]), xytext=(6, dy),
                textcoords="offset points", va="center", fontsize=8.5,
                color=INK, fontweight="bold")
    ax.plot(s.index[-1], s.iloc[-1], "o", color=color, markersize=4, zorder=5)


def _end_labels(ax, df: pd.DataFrame, items: list[tuple[str, str, str]], ylim):
    """Label several line ends, spreading labels so they never overlap."""
    lo, hi = ylim
    min_sep = 0.05 * (hi - lo)
    ends = []
    for col, text, color in items:
        s = df[col].dropna()
        y = min(max(s.iloc[-1], lo), hi)
        ends.append([y, y, s.index[-1], text, color])
    ends.sort(key=lambda e: e[0])
    for i in range(1, len(ends)):  # push up
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + min_sep)
    overflow = ends[-1][1] - hi
    if overflow > 0:  # shift the whole stack down if it ran off the top
        for e in ends:
            e[1] -= overflow
    pad = pd.Timedelta(days=150)
    for y, y_lab, x, text, color in ends:
        ax.plot(x, y, "o", color=color, markersize=4, zorder=5, clip_on=False)
        ax.annotate(text, xy=(x, y), xytext=(x + pad, y_lab), textcoords="data",
                    va="center", fontsize=8.5, color=INK, fontweight="bold",
                    annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color="#bdbdbd", linewidth=0.7,
                                    shrinkA=0, shrinkB=3))


def _title(fig, title, subtitle):
    fig.text(0.06, 0.965, title, fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.06, 0.915, subtitle, fontsize=9.5, color=INK_2, va="top")
    fig.text(0.06, 0.02, SOURCE, fontsize=7.5, color=INK_2)


def plot_rates(df: pd.DataFrame, rules: dict[str, str], path: Path,
               ylim: tuple[float, float] = (-6, 14)) -> Path:
    """Bank Rate against each rule. `rules` maps column name -> legend label."""
    fig, ax = plt.subplots(figsize=(11, 6))
    fig.subplots_adjust(left=0.06, right=0.86, top=0.80, bottom=0.1)
    _style(ax)
    _shade_elb(ax)
    ax.axhline(0, color="#bdbdbd", linewidth=0.8)

    ax.step(df.index, df["bank_rate"], where="post", color=SERIES[0], linewidth=2.2,
            label="Bank Rate (quarterly average)", zorder=4)
    styles = ["-", "-", (0, (4, 2))]
    for (col, label), color, ls in zip(rules.items(), SERIES[1:], styles):
        ax.plot(df.index, df[col], color=color, linewidth=1.6, linestyle=ls, label=label, zorder=3)

    lo, hi = ylim
    ax.set_ylim(lo, hi)
    short = ["Bank Rate", "Classic Taylor", "Low r* rule", "Estimated rule"]
    items = [("bank_rate", short[0], SERIES[0])] + [
        (c, s, col) for c, s, col in zip(rules, short[1:], SERIES[1:])
    ]
    _end_labels(ax, df, items, ylim)

    off = [c for c in rules if (df[c] < lo).any() or (df[c] > hi).any()]
    if off:
        ax.text(0.01, 0.02, f"Axis cut at {lo:g}% and {hi:g}%; some rule values go beyond it.",
                transform=ax.transAxes, fontsize=7.5, color=INK_2)

    ax.set_ylabel("%", color=INK_2, fontsize=9, rotation=0, labelpad=10)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.055, 0.885),
               ncol=4, frameon=False, fontsize=8.5, labelcolor=INK, handlelength=2.2)
    _title(fig, "Bank Rate against Taylor rule estimates",
           "Where the lines sit above Bank Rate, the rule called for higher rates than the MPC set")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_deviation(dev: pd.Series, rule_label: str, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(11, 5.2))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.78, bottom=0.11)
    _style(ax)
    _shade_elb(ax)
    colors = [LOOSE if v < 0 else TIGHT for v in dev]
    ax.bar(dev.index, dev.to_numpy(), width=80, color=colors, linewidth=0)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=TIGHT, label="Bank Rate above the rule (too tight)"),
                        Patch(color=LOOSE, label="Bank Rate below the rule (too loose)")],
               loc="upper left", bbox_to_anchor=(0.055, 0.875), ncol=2, frameon=False,
               fontsize=8.5, labelcolor=INK)
    ax.set_ylabel("pp", color=INK_2, fontsize=9, rotation=0, labelpad=10)
    lo = max(dev.min() - 0.5, -16)
    hi = min(dev.max() + 0.5, 16)
    ax.set_ylim(lo, hi)
    if dev.min() < lo or dev.max() > hi:
        ax.text(0.99, 0.03, f"Axis cut at {lo:g}pp; some bars go beyond it", transform=ax.transAxes,
                ha="right", fontsize=7.5, color=INK_2)
    _title(fig, "How far Bank Rate sat from the Taylor rule",
           f"Bank Rate minus {rule_label}, percentage points")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_inputs(df: pd.DataFrame, inflation_col: str, inflation_label: str, path: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)
    fig.subplots_adjust(left=0.06, right=0.88, top=0.84, bottom=0.08, hspace=0.25)
    for ax in (ax1, ax2):
        _style(ax)
        _shade_elb(ax, label=False)
        ax.set_ylabel("%", color=INK_2, fontsize=9, rotation=0, labelpad=10)

    ax1.plot(df.index, df[inflation_col], color=SERIES[0], linewidth=1.8)
    ax1.axhline(2, color=INK_2, linewidth=1, linestyle=(0, (3, 2)))
    ax1.text(df.index[0], 2.3, "2% target", fontsize=8, color=INK_2)
    _end_label(ax1, df[inflation_col], inflation_label, SERIES[0])
    ax1.set_title("Inflation", loc="left", fontsize=10, color=INK, fontweight="bold")

    ax2.axhline(0, color=INK_2, linewidth=0.8)
    gaps = [("gap_unemp", "Unemployment gap (Okun)"), ("gap_hp", "HP filter on GDP"),
            ("gap_hp_onesided", "One-sided HP")]
    for (col, label), color in zip(gaps, SERIES[1:]):
        ax2.plot(df.index, df[col], color=color, linewidth=1.6, label=label)
    gmin = df[[g for g, _ in gaps]].min().min()
    gmax = df[[g for g, _ in gaps]].max().max()
    ax2.set_ylim(max(gmin - 0.5, -8), min(gmax + 0.5, 8))
    if gmin < -8 or gmax > 8:
        ax2.text(0.99, 0.03, "Axis cut at ±8%; the 2020 COVID drop goes beyond it",
                 transform=ax2.transAxes, ha="right", fontsize=7.5, color=INK_2)
    ax2.legend(loc="lower left", frameon=False, fontsize=8.5)
    ax2.set_title("Output gap estimates (% of potential output)", loc="left",
                  fontsize=10, color=INK, fontweight="bold")
    _title(fig, "The two inputs to the Taylor rule", "Quarterly averages; grey band marks the QE years")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path
