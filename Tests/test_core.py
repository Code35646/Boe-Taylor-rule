"""Unit tests. Run with:  python -m pytest tests   (or just: python tests/test_core.py)"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from taylor import data, gap, rules  # noqa: E402


def test_parse_ons_monthly_and_quarterly():
    payload = {
        "months": [{"date": "2000 JAN", "value": "0.8"}, {"date": "2000 FEB", "value": "0.9"},
                   {"date": "2000 MAR", "value": ""}],
        "quarters": [{"date": "2000 Q1", "value": "300000"}, {"date": "2000 Q2", "value": "301000"}],
    }
    m = data.parse_ons_json(payload, "months")
    assert list(m.index) == [pd.Timestamp("2000-01-01"), pd.Timestamp("2000-02-01")]
    assert m.iloc[1] == 0.9
    qq = data.parse_ons_json(payload, "quarters")
    assert qq.index[1] == pd.Timestamp("2000-04-01")


def test_parse_boe_csv():
    text = "DATE,IUDBEDR\n02 Jan 2020,0.75\n03 Jan 2020,0.75\n11 Mar 2020,0.25\n"
    s = data.parse_boe_csv(text)
    assert s.index[-1] == pd.Timestamp("2020-03-11") and s.iloc[-1] == 0.25


def test_parse_boe_rejects_html():
    try:
        data.parse_boe_csv("<html>blocked</html>")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_hp_filter_keeps_linear_trend():
    y = np.linspace(0, 10, 50)
    assert np.allclose(gap.hp_filter(y), y)


def test_taylor_rule_at_target():
    # Inflation on target and no output gap: rate = r* + pi*
    assert rules.taylor_rule(2.0, 0.0, r_star=2.0) == 4.0
    # 1pp more inflation raises the rate 1.5pp
    assert rules.taylor_rule(3.0, 0.0) - rules.taylor_rule(2.0, 0.0) == 1.5


def test_reaction_function_recovers_known_coefficients():
    rng = np.random.default_rng(0)
    n = 400
    idx = pd.date_range("1900-01-01", periods=n, freq="QS")
    pi = pd.Series(2 + rng.normal(0, 1, n), index=idx)
    g = pd.Series(rng.normal(0, 1.5, n), index=idx)
    i = np.zeros(n)
    i[0] = 4
    for t in range(1, n):
        i[t] = 0.3 + 0.8 * i[t - 1] + 0.3 * pi.iloc[t] + 0.1 * g.iloc[t] + rng.normal(0, 0.05)
    rf = rules.estimate_reaction_function(pd.Series(i, index=idx), pi, g, idx[0], idx[-1])
    assert abs(rf.params["rho"] - 0.8) < 0.03
    assert abs(rf.long_run["beta_pi"] - 1.5) < 0.15


def test_find_episodes():
    idx = pd.date_range("2020-01-01", periods=6, freq="QS")
    dev = pd.Series([0, -2, -3, -0.5, 1.5, 1.6], index=idx)
    rule = pd.Series([3, 3, 3, 3, 3, 3], index=idx)
    ep = rules.find_episodes(dev, rule)
    assert list(ep["verdict"]) == ["too loose", "too tight"]
    assert ep.iloc[0]["quarters"] == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
