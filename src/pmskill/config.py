"""Paths and fixed design constants. Edit here, not in the scripts.

Every constant that shapes a result (split date, horizons, thresholds) is set
in this file and justified in reports/decisions.md.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# --- inputs (read-only) -----------------------------------------------------
# The trade census of Akey, Gregoire, Harvie and Martineau and the Gamma
# universe walk collected by the sibling `pmb` pipeline.
# data/source is a symlink (or set PMSKILL_SOURCE_ROOT) to the folder that holds the
# census under external/ and the Gamma walk under interim/. See README, "Reproduce".
SOURCE_ROOT = Path(os.environ.get("PMSKILL_SOURCE_ROOT", ROOT / "data" / "source"))
CENSUS = SOURCE_ROOT / "external" / "akey_gregoire_harvie_martineau"
GAMMA_MARKETS = SOURCE_ROOT / "interim" / "markets.parquet"
GAMMA_EVENTS = SOURCE_ROOT / "interim" / "events.parquet"

# --- working data (large, never committed) ----------------------------------
WORK = Path(os.environ.get("PMSKILL_WORK", ROOT / "data" / "work"))
FILLS = WORK / "fills"                 # slim fills, one parquet per month
TMP = WORK / "tmp"

# --- small committed artefacts ----------------------------------------------
LABELS = ROOT / "data" / "labels"
OUTPUTS = ROOT / "outputs"
REPORTS = ROOT / "reports"
SITE_DATA = ROOT / "docs" / "data"

SEED = 20261128

# --- design constants (see reports/decisions.md) ----------------------------
CENSUS_END = "2026-03-29"              # last full day of fills in the census
HORIZONS = {"30d": 30 * 86400, "7d": 7 * 86400, "1d": 86400, "1h": 3600}
MIN_VOLUME_USD = 1_000.0               # traded dollars before the snapshot
STALE_SECONDS = {"30d": 7 * 86400, "7d": 3 * 86400, "1d": 86400, "1h": 6 * 3600}
PRICE_CLIP = 0.005                     # logit / log-loss clipping

SKILL_K = (5, 10, 20, 50)
SKILL_K_MAIN = 10
SKILL_CUTOFF_LAG = 86400               # features may use data up to t_K + 24h
SKILL_MIN_LATER_MARKETS = 20
N_BOOT = 1000


def duck():
    """A DuckDB connection configured for out-of-core work on this machine."""
    import duckdb

    TMP.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.sql("set TimeZone='UTC'")
    con.sql(f"set temp_directory='{TMP}'")
    con.sql(f"set threads={os.environ.get('PMSKILL_THREADS', '12')}")
    con.sql(f"set memory_limit='{os.environ.get('PMSKILL_MEM', '24GB')}'")
    con.sql("set preserve_insertion_order=false")
    return con

# --- time split, fixed on 2026-11-28 before any model was fitted ------------
# 77.5% of sample markets close before 2026-02-21; the test period is everything
# from SPLIT on. VAL_START..SPLIT is the tuning fold inside the training period.
SPLIT = "2026-02-20"
VAL_START = "2026-01-20"


def ts(date: str) -> int:
    import datetime as dt

    return int(dt.datetime.fromisoformat(date).replace(tzinfo=dt.timezone.utc).timestamp())


SPLIT_TS = ts(SPLIT)
VAL_START_TS = ts(VAL_START)
CENSUS_END_TS = ts(CENSUS_END) + 86400
