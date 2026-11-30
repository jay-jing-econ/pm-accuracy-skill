"""Snapshot-level model frame for Part 1 and the capstone.

Every column is computed from fills strictly before the snapshot time (see
scripts/03_snapshots.py) or from text labels that do not depend on outcomes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .metrics import logit

CAT_COLS = ["horizon", "category", "resolution_type", "geo_scope"]
NUM_COLS = [
    "x_logit", "dist_half", "log_vol", "log_vol_24h", "vol_24h_share", "log_n_fills",
    "log_n_wallets", "wallet_hhi", "top_wallet_share", "log_oi", "age_days", "life_frac",
    "stale_hours", "drift_24h", "drift_7d", "range_24h", "range_7d", "sd_24h", "sd_7d",
    "vwap_gap", "buy_share_24h", "buy_share_all", "spread_proxy", "mid_gap",
    "event_n", "event_p_sum", "numeric_threshold", "is_yes_no", "has_fee",
]
FEATURES = CAT_COLS + NUM_COLS


def load_frame() -> pd.DataFrame:
    con = C.duck()
    df = con.sql(f"""
        with s as (
          select s.*, l.category, l.resolution_type, l.numeric_threshold, l.geo_scope
          from '{C.WORK}/snapshots.parquet' s
          join '{C.WORK}/market_labels.parquet' l using (market_id)
        )
        select s.*,
               count(*) over w as event_n,
               sum(p_last) over w as event_p_sum
        from s
        window w as (partition by event_id, horizon order by snap_ts
                     range between unbounded preceding and current row)
    """).df()
    # DuckDB returns rows in no fixed order; sort so every run sees the same frame
    df = df.sort_values(["market_id", "h_sec"]).reset_index(drop=True)
    p = df["p_last"].to_numpy()
    df["x_logit"] = logit(p)
    df["dist_half"] = np.abs(p - 0.5)
    df["log_vol"] = np.log1p(df["vol_usd"])
    df["log_vol_24h"] = np.log1p(df["vol_usd_24h"].fillna(0))
    df["vol_24h_share"] = df["vol_usd_24h"].fillna(0) / df["vol_usd"]
    df["log_n_fills"] = np.log1p(df["n_fills"])
    df["log_n_wallets"] = np.log1p(df["n_wallets"])
    df["log_oi"] = np.log1p(df["open_interest_sh"])
    df["age_days"] = (df["snap_ts"] - df["first_fill_ts"]) / 86400
    df["life_frac"] = df["age_days"] / (df["age_days"] + df["h_sec"] / 86400)
    df["stale_hours"] = (df["snap_ts"] - df["feat_max_ts"]) / 3600
    df["drift_24h"] = df["x_logit"] - logit(df["p_24h_ago"].to_numpy(dtype=float))
    df.loc[df["p_24h_ago"].isna(), "drift_24h"] = np.nan
    df["drift_7d"] = df["x_logit"] - logit(df["p_7d_ago"].to_numpy(dtype=float))
    df.loc[df["p_7d_ago"].isna(), "drift_7d"] = np.nan
    df["range_24h"] = df["hi_24h"] - df["lo_24h"]
    df["range_7d"] = df["hi_7d"] - df["lo_7d"]
    df["vwap_gap"] = df["x_logit"] - logit(df["vwap_24h"].to_numpy(dtype=float))
    df.loc[df["vwap_24h"].isna(), "vwap_gap"] = np.nan
    both = df["last_buy_ts"].notna() & df["last_sell_ts"].notna()
    df["spread_proxy"] = np.where(both, df["last_buy_p"] - df["last_sell_p"], np.nan)
    df["mid_gap"] = np.where(both, p - (df["last_buy_p"] + df["last_sell_p"]) / 2, np.nan)
    for c in ["numeric_threshold", "is_yes_no", "has_fee"]:
        df[c] = df[c].astype("float")
    for c in CAT_COLS:
        df[c] = df[c].fillna("unlabelled").astype("category")
    df["y"] = df["y"].astype(int)
    df[NUM_COLS] = df[NUM_COLS].round(8)      # see scripts/10_skill_model.py: exact ties, same bins
    return assign_split(df)


def assign_split(df: pd.DataFrame) -> pd.DataFrame:
    """Time split at the market level (reports/decisions.md S1-S3).

    train : market closed before the split, and its event has no test market
    test  : market closed on/after the split; only snapshots taken on/after it
    val   : the last slice of train (closing on/after VAL_START)
    other rows are dropped from modelling ("purged").
    """
    close, snap = df["close_ts"].to_numpy(), df["snap_ts"].to_numpy()
    is_test_mkt = close >= C.SPLIT_TS
    test = is_test_mkt & (snap >= C.SPLIT_TS)
    test_events = set(df.loc[is_test_mkt, "event_id"])
    train = (~is_test_mkt) & ~df["event_id"].isin(test_events).to_numpy()
    split = np.where(test, "test", np.where(train, "train", "purged"))
    split = np.where((split == "train") & (close >= C.VAL_START_TS), "val", split)
    df["split"] = split
    return df
