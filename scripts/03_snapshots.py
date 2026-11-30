"""Stage 3: price snapshots at fixed horizons before each market's scheduled end.

A snapshot (market, horizon) sits at t = scheduled end - horizon. It is kept
only if everything that decides inclusion was knowable at t:
  * the market was still open at t (close time > t),
  * at least MIN_VOLUME_USD had traded before t,
  * the last trade before t is no older than the horizon's staleness limit.
The outcome is used for nothing here.

"Last price" is the largest fill in the last second that has a trade (ties
broken by price), so the value does not depend on file order.

Every feature is an aggregate of fills with ts < t. `feat_max_ts` records the
latest fill timestamp that entered each row, for the leakage tests.

Outputs (data/work):
  snapshots.parquet     one row per (market, horizon)
  snap_wallet.parquet   one row per (market, horizon, wallet): position at t
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmskill import config as C  # noqa: E402


def main() -> None:
    con = C.duck()
    fills = f"read_parquet('{C.FILLS}/*.parquet')"
    hz = " union all ".join(
        f"select '{k}' as horizon, {v} as h_sec, {C.STALE_SECONDS[k]} as stale_sec"
        for k, v in C.HORIZONS.items()
    )
    end_ts = f"epoch(timestamp '{C.CENSUS_END}' + interval 1 day)"
    t0 = time.time()
    con.sql(f"""
        create temp table cand as
        select m.market_id, h.horizon, h.h_sec, h.stale_sec,
               m.sched_end_ts - h.h_sec as snap_ts
        from '{C.WORK}/markets.parquet' m, ({hz}) h
        where m.resolution = 'resolved'
          and m.sched_end_ts is not null and m.close_ts is not null
          and m.close_ts > m.sched_end_ts - h.h_sec
          and m.close_ts < {end_ts}
    """)
    print("candidate snapshots:", con.sql("select count(*) from cand").fetchall()[0][0], flush=True)

    usd = "f.q * (case when f.taker_buys_yes then f.p_yes else 1 - f.p_yes end)"
    con.sql(f"""
        create temp table feat as
        select c.market_id, c.horizon, any_value(c.h_sec) as h_sec,
               any_value(c.snap_ts) as snap_ts, any_value(c.stale_sec) as stale_sec,
               max(f.ts) as feat_max_ts,
               min(f.ts) as first_fill_ts,
               arg_max(f.p_yes, (f.ts, f.q, f.p_yes)) as p_last,
               count(*) as n_fills,
               sum({usd}) as vol_usd,
               sum(f.q) as vol_sh,
               sum({usd}) filter (f.ts >= c.snap_ts - 86400) as vol_usd_24h,
               sum({usd}) filter (f.ts >= c.snap_ts - 604800) as vol_usd_7d,
               count(*) filter (f.ts >= c.snap_ts - 86400) as n_fills_24h,
               arg_max(f.p_yes, (f.ts, f.q, f.p_yes)) filter (f.ts < c.snap_ts - 86400) as p_24h_ago,
               arg_max(f.p_yes, (f.ts, f.q, f.p_yes)) filter (f.ts < c.snap_ts - 604800) as p_7d_ago,
               max(f.p_yes) filter (f.ts >= c.snap_ts - 86400) as hi_24h,
               min(f.p_yes) filter (f.ts >= c.snap_ts - 86400) as lo_24h,
               max(f.p_yes) filter (f.ts >= c.snap_ts - 604800) as hi_7d,
               min(f.p_yes) filter (f.ts >= c.snap_ts - 604800) as lo_7d,
               stddev_samp(f.p_yes) filter (f.ts >= c.snap_ts - 86400) as sd_24h,
               stddev_samp(f.p_yes) filter (f.ts >= c.snap_ts - 604800) as sd_7d,
               sum(f.p_yes * f.q) filter (f.ts >= c.snap_ts - 86400)
                 / nullif(sum(f.q) filter (f.ts >= c.snap_ts - 86400), 0) as vwap_24h,
               sum(f.q) filter (f.taker_buys_yes and f.ts >= c.snap_ts - 86400)
                 / nullif(sum(f.q) filter (f.ts >= c.snap_ts - 86400), 0) as buy_share_24h,
               sum(f.q) filter (f.taker_buys_yes) / nullif(sum(f.q), 0) as buy_share_all,
               arg_max(f.p_yes, (f.ts, f.q, f.p_yes)) filter (f.taker_buys_yes) as last_buy_p,
               arg_max(f.p_yes, (f.ts, f.q, f.p_yes)) filter (not f.taker_buys_yes) as last_sell_p,
               max(f.ts) filter (f.taker_buys_yes) as last_buy_ts,
               max(f.ts) filter (not f.taker_buys_yes) as last_sell_ts
        from cand c
        join {fills} f on f.market_id = c.market_id and f.ts < c.snap_ts
        group by c.market_id, c.horizon
    """)
    print(f"features aggregated in {time.time() - t0:.0f}s", flush=True)
    con.sql(f"""
        create temp table keep as
        select * from feat
        where vol_usd >= {C.MIN_VOLUME_USD}
          and snap_ts - feat_max_ts <= stale_sec
          and p_last > 0 and p_last < 1
    """)
    print("kept snapshots:", con.sql("select horizon, count(*) from keep group by 1 order by 1").fetchall(), flush=True)

    # wallet positions at the snapshot (both sides of every fill)
    t0 = time.time()
    con.sql(f"""
        copy (
          with w as (
            select k.market_id, k.horizon, f.taker_id as wallet_id,
                   (case when f.taker_buys_yes then f.q else -f.q end) as sh, f.q, f.ts, 0 as is_maker
            from keep k join {fills} f on f.market_id = k.market_id and f.ts < k.snap_ts
            union all
            select k.market_id, k.horizon, f.maker_id,
                   (case when f.taker_buys_yes then -f.q else f.q end), f.q, f.ts, 1
            from keep k join {fills} f on f.market_id = k.market_id and f.ts < k.snap_ts
          )
          select market_id, horizon, wallet_id,
                 sum(sh)::float as net_yes_sh, sum(q)::float as gross_sh,
                 sum(q * is_maker)::float as maker_sh, max(ts) as last_ts
          from w group by 1, 2, 3
        ) to '{C.WORK}/snap_wallet.parquet' (format parquet, compression zstd)
    """)
    print(f"wallet positions in {time.time() - t0:.0f}s", flush=True)
    con.sql(f"""
        copy (
          with conc as (
            select market_id, horizon, count(*) as n_wallets,
                   sum(gross_sh * gross_sh) / (sum(gross_sh) * sum(gross_sh)) as wallet_hhi,
                   max(gross_sh) / sum(gross_sh) as top_wallet_share,
                   sum(abs(net_yes_sh)) / 2 as open_interest_sh,
                   sum(maker_sh) / sum(gross_sh) * 2 as maker_share_check
            from '{C.WORK}/snap_wallet.parquet' group by 1, 2
          )
          select k.*, c.n_wallets, c.wallet_hhi, c.top_wallet_share, c.open_interest_sh,
                 m.event_id, m.y, m.start_ts, m.close_ts, m.sched_end_ts,
                 m.has_fee, m.is_yes_no, m.census_category
          from keep k join conc c using (market_id, horizon)
          join '{C.WORK}/markets.parquet' m using (market_id)
        ) to '{C.WORK}/snapshots.parquet' (format parquet, compression zstd)
    """)
    con.sql(f"""
        select horizon, count(*) as n, count(distinct event_id) as events,
               round(avg(y), 3) as y_mean, round(avg(p_last), 3) as p_mean,
               round(avg((p_last - y) * (p_last - y)), 4) as brier
        from '{C.WORK}/snapshots.parquet' group by 1 order by 2""").show()


if __name__ == "__main__":
    main()
