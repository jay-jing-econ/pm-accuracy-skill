"""Leakage tests. They read the built working data and fail if any feature
could have seen its label, or if the time split is not clean."""
from __future__ import annotations

import json

import numpy as np
import pytest

from pmskill import config as C

W = C.WORK


def one(con, sql):
    return con.sql(sql).fetchall()[0][0]


# ------------------------------------------------------------- Part 1: snapshots
def test_snapshot_features_precede_snapshot(con):
    assert one(con, f"select count(*) from '{W}/snapshots.parquet' where feat_max_ts >= snap_ts") == 0


def test_snapshot_taken_while_market_open(con):
    assert one(con, f"select count(*) from '{W}/snapshots.parquet' where close_ts <= snap_ts") == 0


def test_snapshot_features_recompute_from_earlier_fills_only(con):
    """Rebuild a random sample of rows from fills with ts < snap_ts and compare."""
    bad = one(con, f"""
        with s as (select * from '{W}/snapshots.parquet' using sample reservoir(300 rows) repeatable ({C.SEED % 1000})),
        r as (
          select s.market_id, s.horizon, count(*) as n, arg_max(f.p_yes, (f.ts, f.q, f.p_yes)) as p, max(f.ts) as mx
          from s join read_parquet('{C.FILLS}/*.parquet') f on f.market_id = s.market_id and f.ts < s.snap_ts
          group by 1, 2
        )
        select count(*) from s join r using (market_id, horizon)
        where r.n <> s.n_fills or abs(r.p - s.p_last) > 1e-6 or r.mx <> s.feat_max_ts""")
    assert bad == 0


def test_wallet_positions_at_snapshot_precede_it(con):
    assert one(con, f"""select count(*) from '{W}/snap_wallet.parquet' w
                        join '{W}/snapshots.parquet' s using (market_id, horizon)
                        where w.last_ts >= s.snap_ts""") == 0


# ------------------------------------------------------------- Part 1: split
def test_train_labels_known_before_split(frame):
    pre = frame[frame["split"].isin(["train", "val"])]
    assert (pre["close_ts"] < C.SPLIT_TS).all()
    assert (frame.loc[frame["split"] == "train", "close_ts"] < C.VAL_START_TS).all()


def test_test_rows_entirely_after_split(frame):
    te = frame[frame["split"] == "test"]
    assert len(te) > 0
    assert (te["snap_ts"] >= C.SPLIT_TS).all() and (te["close_ts"] >= C.SPLIT_TS).all()


def test_no_market_or_event_on_both_sides(frame):
    pre = frame[frame["split"].isin(["train", "val"])]
    te = frame[frame["split"] == "test"]
    assert not set(pre["market_id"]) & set(te["market_id"])
    assert not set(pre["event_id"]) & set(te["event_id"])


def test_test_share_is_roughly_a_fifth(frame):
    m = frame.drop_duplicates("market_id")
    share = (m["close_ts"] >= C.SPLIT_TS).mean()
    assert 0.18 <= share <= 0.27


def test_recalibration_vintages_use_only_closed_markets(con, frame):
    import pandas as pd

    from pmskill import metrics as M

    v = pd.read_parquet(W / "recal_vintages.parquet")
    row = v[v["n"] >= 500].sample(1, random_state=1).iloc[0]
    d = frame[(frame["category"].astype(str) == row["category"]) & (frame["close_ts"] < row["vintage_ts"])]
    assert len(d) == row["n"]
    a, b = M.calib_fit(d["p_last"], d["y"])
    assert abs(a - row["a"]) < 1e-9 and abs(b - row["b"]) < 1e-9


# ------------------------------------------------------------- Part 2: wallets
@pytest.mark.parametrize("K", C.SKILL_K)
def test_skill_features_precede_label_window(con, K):
    f = f"'{W}/skill_frame_K{K}.parquet'"
    assert one(con, f"select count(*) from {f} where feat_max_trade_ts > tk or tk >= cutoff") == 0
    assert one(con, f"select count(*) from {f} where n_later > 0 and label_min_entry_ts <= cutoff") == 0
    assert one(con, f"select count(*) from {f} where n_later > 0 and label_max_close_ts >= label_end") == 0


@pytest.mark.parametrize("K", C.SKILL_K)
def test_skill_cohorts_respect_split(con, K):
    f = f"'{W}/skill_frame_K{K}.parquet'"
    assert one(con, f"""select count(*) from {f} where cohort = 'train'
                        and (first_ts >= {C.SPLIT_TS} or cutoff >= {C.SPLIT_TS}
                             or (n_later > 0 and label_max_close_ts >= {C.SPLIT_TS}))""") == 0
    assert one(con, f"select count(*) from {f} where cohort = 'test' and first_ts < {C.SPLIT_TS}") == 0
    assert one(con, f"select count(*) - count(distinct wallet_id) from {f}") == 0


def test_first_trade_context_uses_closed_bars_only(con):
    """Each price attached to a trade must come from an hourly bar that had closed by then."""
    bad = one(con, f"""
        with t as (select * from '{W}/first_trades_enriched.parquet' using sample reservoir(2000 rows) repeatable (7)),
        chk as (
          select t.wallet_id, t.k, t.p_prev, t.p_1h_after,
                 (select arg_max(close, bar_end) from '{W}/market_hour.parquet' b
                  where b.market_id = t.market_id and b.bar_end <= t.ts) as p_prev_chk,
                 (select arg_max(close, bar_end) from '{W}/market_hour.parquet' b
                  where b.market_id = t.market_id and b.bar_end <= t.ts + 3600) as p_after_chk
          from t)
        select count(*) from chk
        where p_prev is distinct from p_prev_chk or p_1h_after is distinct from p_after_chk""")
    assert bad == 0


def test_capstone_scores_used_only_after_cutoff():
    p = C.OUTPUTS / "capstone.json"
    if not p.exists():
        pytest.skip("capstone not run")
    assert json.loads(p.read_text())["wallet_scores_used_after_their_cutoff_violations"] == 0


# ------------------------------------------------------------- accounting
def test_profits_sum_to_zero(con):
    pnl, stake = con.sql(f"select sum(pnl), sum(stake) from '{W}/wallet_market.parquet' where y is not null").fetchall()[0]
    assert abs(pnl) / stake < 1e-6
