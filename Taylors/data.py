"""Download and cache UK macro data from the ONS and the Bank of England.

Series used
-----------
ONS (time series API, https://www.ons.gov.uk/.../timeseries/<cdid>/<dataset>/data)
    D7G7 / MM23  CPI annual rate, all items (%)
    DKO8 / MM23  CPI annual rate excluding energy, food, alcohol and tobacco (%)
    MGSX / LMS   Unemployment rate, aged 16 and over, seasonally adjusted (%)
    ABMI / QNA   Real GDP, chained volume measure, seasonally adjusted (GBP m)

Bank of England (Interactive Statistical Database)
    IUDBEDR      Official Bank Rate, daily (%)

Raw downloads are cached in data/raw/ as two-column CSVs (date, value), so the
analysis runs offline after the first fetch. If an API call fails you can
download the series by hand and save it in the same format.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import requests

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# A browser-like User-Agent: the BoE database rejects requests without one.
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
}

ONS_URL = "https://www.ons.gov.uk/{topic}/timeseries/{cdid}/{dataset}/data"
ONS_SERIES = {
    # name: (topic path, CDID, dataset, frequency block in the JSON)
    "cpi": ("economy/inflationandpriceindices", "d7g7", "mm23", "months"),
    "core_cpi": ("economy/inflationandpriceindices", "dko8", "mm23", "months"),
    "unemployment": (
        "employmentandlabourmarket/peoplenotinwork/unemployment",
        "mgsx",
        "lms",
        "months",
    ),
    "gdp": ("economy/grossdomesticproductgdp", "abmi", "qna", "quarters"),
}

BOE_URL = "https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp"
BOE_START = "01/Jan/1990"


# --------------------------------------------------------------------------
# Parsers (kept separate from the HTTP calls so they can be unit tested)
# --------------------------------------------------------------------------

def parse_ons_json(payload: dict, block: str) -> pd.Series:
    """Turn an ONS time series JSON payload into a float Series.

    Monthly dates look like "2000 JAN", quarterly ones like "2000 Q1".
    Both are indexed by the first day of the period.
    """
    rows = payload.get(block) or []
    if not rows:
        raise ValueError(f"ONS payload has no '{block}' data")
    df = pd.DataFrame(rows)[["date", "value"]]
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    if block == "months":
        idx = pd.to_datetime(df["date"].str.title(), format="%Y %b")
    elif block == "quarters":
        idx = pd.PeriodIndex(df["date"].str.replace(" ", ""), freq="Q").to_timestamp()
    else:
        raise ValueError(f"unsupported block: {block}")
    s = pd.Series(df["value"].to_numpy(), index=pd.DatetimeIndex(idx), name="value")
    return s.dropna().sort_index()


def parse_boe_csv(text: str) -> pd.Series:
    """Parse the BoE database CSV (columns DATE, <SERIES CODE>)."""
    if text.lstrip().startswith("<"):
        raise ValueError(
            "Bank of England returned an HTML page instead of CSV "
            "(usually a blocked request or a bad series code)"
        )
    df = pd.read_csv(io.StringIO(text))
    date_col, value_col = df.columns[0], df.columns[1]
    idx = pd.to_datetime(df[date_col].str.strip(), format="%d %b %Y")
    s = pd.Series(pd.to_numeric(df[value_col], errors="coerce").to_numpy(), index=idx, name="value")
    return s.dropna().sort_index()


# --------------------------------------------------------------------------
# Fetching and caching
# --------------------------------------------------------------------------

def fetch_ons(name: str, timeout: int = 30) -> pd.Series:
    topic, cdid, dataset, block = ONS_SERIES[name]
    url = ONS_URL.format(topic=topic, cdid=cdid, dataset=dataset)
    r = requests.get(url, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    return parse_ons_json(r.json(), block)


def fetch_bank_rate(timeout: int = 30) -> pd.Series:
    params = {
        "csv.x": "yes",
        "Datefrom": BOE_START,
        "Dateto": "now",
        "SeriesCodes": "IUDBEDR",
        "CSVF": "TN",
        "UsingCodes": "Y",
        "VPD": "Y",
        "VFD": "N",
    }
    r = requests.get(BOE_URL, params=params, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    return parse_boe_csv(r.text)


def _cache_path(name: str) -> Path:
    return RAW_DIR / f"{name}.csv"


def _read_cache(name: str) -> pd.Series:
    df = pd.read_csv(_cache_path(name), parse_dates=["date"])
    return pd.Series(df["value"].to_numpy(), index=pd.DatetimeIndex(df["date"]), name=name)


def _write_cache(name: str, s: pd.Series) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    s.rename("value").rename_axis("date").to_csv(_cache_path(name))


def get_series(name: str, refresh: bool = False) -> pd.Series:
    """Return one raw series, from cache if present, otherwise from the API."""
    path = _cache_path(name)
    if path.exists() and not refresh:
        return _read_cache(name)
    try:
        s = fetch_bank_rate() if name == "bank_rate" else fetch_ons(name)
    except Exception as exc:  # noqa: BLE001 - want one clear message for any failure
        if path.exists():
            print(f"  ! could not refresh {name} ({exc}); using cached copy")
            return _read_cache(name)
        raise RuntimeError(
            f"Could not download '{name}': {exc}\n"
            f"Download it manually and save it as {path} with columns 'date,value'."
        ) from exc
    _write_cache(name, s)
    print(f"  downloaded {name}: {len(s)} obs, {s.index.min():%Y-%m} to {s.index.max():%Y-%m}")
    return s.rename(name)


# --------------------------------------------------------------------------
# Building the quarterly dataset
# --------------------------------------------------------------------------

def _monthly_to_quarterly(s: pd.Series) -> pd.Series:
    """Quarterly mean, dropping quarters that don't yet have all three months."""
    g = s.resample("QS").agg(["mean", "count"])
    return g["mean"].where(g["count"] == 3)


def load_raw(refresh: bool = False) -> dict[str, pd.Series]:
    names = ["bank_rate", *ONS_SERIES]
    return {n: get_series(n, refresh=refresh) for n in names}


def build_quarterly(raw: dict[str, pd.Series]) -> pd.DataFrame:
    """Combine everything into one quarterly DataFrame (quarter-start index)."""
    q = pd.DataFrame(
        {
            # Daily Bank Rate averaged over the quarter
            "bank_rate": raw["bank_rate"].resample("QS").mean(),
            "cpi": _monthly_to_quarterly(raw["cpi"]),
            "core_cpi": _monthly_to_quarterly(raw["core_cpi"]),
            "unemployment": _monthly_to_quarterly(raw["unemployment"]),
            "gdp": raw["gdp"].resample("QS").mean(),
        }
    )
    q["log_gdp"] = np.log(q["gdp"])
    return q.sort_index()
