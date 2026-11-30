"""Stage 9: early-behaviour features and later-performance labels per wallet.

For each K in (5, 10, 20, 50):
  cutoff   = time of the wallet's K-th trade + 24 hours
  features = functions of the first K trades and of market prices up to the
             cutoff (never later)
  label    = return on markets the wallet first enters after the cutoff and
             that resolve inside the wallet's label window:
               training wallets (first trade before the split): before the split
               test wallets (first trade on/after the split):   by census end

Price context comes from hourly bars; a bar is only ever read once it has
closed (bar_end <= the time it is used at).

Outputs (data/work): market_hour.parquet, first_trades_enriched.parquet,
                     skill_frame_K{K}.parquet
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmskill import config as C  # noqa: E402
from pmskill.labeling import CATEGORIES  # noqa: E402

CLIP = "greatest(least({x}, 0.995), 0.005)"


def logit(x: str) -> str:
    c = CLIP.format(x=x)
    return f"ln({c} / (1 - {c}))"


def main() -> None:
    con = C.duck()
    W = C.WORK
    t0 = time.time()
    if not (W / "market_hour.parquet").exists():
        con.sql(f"""
            copy (
              with h as (
                select market_id, (ts // 3600) * 3600 + 3600 as bar_end,
                       arg_max(p_yes, (ts, q, p_yes)) as close, sum(q) as vol
                from read_parquet('{C.FILLS}/*.parquet') group by 1, 2
              )
              select *, sum(vol) over (partition by market_id order by bar_end) as cum_vol
              from h order by market_id, bar_end
            ) to '{W}/market_hour.parquet' (format parquet, compression zstd)""")
        print(f"hourly bars: {time.time() - t0:.0f}s", flush=True)
    con.sql(f"create temp view mh as select * from '{W}/market_hour.parquet'")

    # wallets that could ever get a label: at least 20 resolved markets in total
    con.sql(f"""
        create temp table elig as
        select wallet_id, first_ts, mm_share, n_trades
        from '{W}/wallet_summary.parquet'
        where n_resolved >= {C.SKILL_MIN_LATER_MARKETS} and n_trades >= {min(C.SKILL_K)}
    """)
    t0 = time.time()
    con.sql(f"""
        create temp table ft0 as
        select f.*, m.event_id, m.start_ts, m.close_ts, m.sched_end_ts, m.y, m.has_fee,
               l.category, l.resolution_type, l.numeric_threshold, l.geo_scope,
               sum(f.sh) over (partition by f.wallet_id, f.market_id order by f.k
                               rows between unbounded preceding and 1 preceding) as pos_before,
               f.ts - lag(f.ts) over (partition by f.wallet_id order by f.k) as gap_sec
        from '{W}/first_trades.parquet' f
        join elig e using (wallet_id)
        join '{W}/markets.parquet' m using (market_id)
        join '{W}/market_labels.parquet' l using (market_id)
    """)
    con.sql(f"""
        copy (
          with a as (
            select t.*, b.close as p_prev, b.cum_vol as cum_vol_prev
            from ft0 t asof left join mh b on t.market_id = b.market_id and b.bar_end <= t.ts
          ),
          b2 as (
            select a.*, b.close as p_24h
            from (select *, ts - 86400 as ts_m24 from a) a
            asof left join mh b on a.market_id = b.market_id and b.bar_end <= a.ts_m24
          ),
          c as (
            select b2.*, b.close as p_1h_after
            from (select *, ts + 3600 as ts_p1 from b2) b2
            asof left join mh b on b2.market_id = b.market_id and b.bar_end <= b2.ts_p1
          )
          select c.* exclude (ts_m24, ts_p1), v.a as recal_a, v.b as recal_b
          from c asof left join '{W}/recal_vintages.parquet' v
            on c.category = v.category and v.vintage_ts <= c.ts
        ) to '{W}/first_trades_enriched.parquet' (format parquet, compression zstd)""")
    print(f"enriched first trades: {time.time() - t0:.0f}s", flush=True)
    con.sql(f"create temp view ft as select * from '{W}/first_trades_enriched.parquet'")

    cat_shares = ",\n".join(
        f"avg((category = '{c}')::int) as share_{c}" for c in CATEGORIES)
    for K in C.SKILL_K:
        t0 = time.time()
        con.sql(f"""
            create or replace temp table cut as
            select f.wallet_id, f.ts as tk, f.ts + {C.SKILL_CUTOFF_LAG} as cutoff,
                   e.first_ts, e.mm_share,
                   case when e.first_ts < {C.SPLIT_TS} then {C.SPLIT_TS} else {C.CENSUS_END_TS} end as label_end,
                   case when e.first_ts < {C.SPLIT_TS} then 'train' else 'test' end as cohort
            from '{W}/first_trades.parquet' f join elig e using (wallet_id)
            where f.k = {K}
        """)
        # positions built by the first K trades, marked at the cutoff
        con.sql(f"""
            create or replace temp table pos as
            with p as (
              select t.wallet_id, t.market_id, any_value(c.cutoff) as cutoff,
                     sum(t.sh) as net_sh, sum(t.cash) as cash,
                     sum(case when t.sh > 0 then abs(t.sh) * t.p_vwap else 0 end) as buy_cost,
                     sum(case when t.sh < 0 then abs(t.sh) * (1 - t.p_vwap) else 0 end) as sell_ncost,
                     max((t.sh > 0)::int) as has_buy, max((t.sh < 0)::int) as has_sell,
                     arg_max(t.p_vwap, t.k) as p_own_last,
                     any_value(t.close_ts) as close_ts, any_value(t.y) as y
              from ft t join cut c using (wallet_id)
              where t.k <= {K}
              group by 1, 2
            )
            select p.*, b.close as p_mark_bar
            from p asof left join mh b on p.market_id = b.market_id and b.bar_end <= p.cutoff
        """)
        con.sql(f"""
            create or replace temp table posagg as
            select wallet_id,
                   sum(cash + net_sh * mark) as early_pnl,
                   sum(case when net_sh >= 0 then buy_cost else sell_ncost end) as early_stake,
                   avg((has_buy = 1 and has_sell = 1)::int) as two_sided_mkt_share,
                   avg(resolved::int) as resolved_by_cutoff_share,
                   avg(case when resolved then ((cash + net_sh * mark) > 0)::int end) as win_share_resolved
            from (
              select *, (close_ts is not null and close_ts <= cutoff and y is not null) as resolved,
                     case when close_ts is not null and close_ts <= cutoff and y is not null then y
                          else coalesce(p_mark_bar, p_own_last) end as mark
              from pos
            ) group by 1
        """)
        side = "(case when t.sh > 0 then t.p_vwap else 1 - t.p_vwap end)"
        sgn = "sign(t.sh)"
        con.sql(f"""
            create or replace temp table feats as
            select t.wallet_id,
                   count(distinct t.market_id) as n_markets,
                   count(distinct t.event_id) as n_events,
                   count(distinct t.category) as n_categories,
                   ln(1 + avg(abs(t.sh) * {side})) as log_stake_mean,
                   ln(1 + max(abs(t.sh) * {side})) as log_stake_max,
                   stddev_samp(abs(t.sh) * {side}) / nullif(avg(abs(t.sh) * {side}), 0) as stake_cv,
                   median(abs(t.sh) / (coalesce(t.cum_vol_prev, 0) + abs(t.sh))) as rel_size_med,
                   avg({side}) as side_price_mean,
                   avg(({side} < 0.2)::int) as longshot_share,
                   avg(({side} > 0.8)::int) as favourite_share,
                   ln(1 + median(greatest(t.sched_end_ts - t.ts, 0)) / 3600) as log_hours_to_end_med,
                   avg((t.sched_end_ts - t.ts < 86400)::int) as short_horizon_share,
                   ln(1 + median(greatest(t.ts - t.start_ts, 0)) / 3600) as log_mkt_age_med,
                   sum(t.n_maker_fills) / sum(t.n_fills) as maker_share,
                   avg(t.n_fills) as fills_per_trade,
                   ln(1 + (max(t.ts) - min(t.ts)) / 3600) as log_span_hours,
                   ln(1 + median(t.gap_sec)) as log_gap_med,
                   avg((coalesce(t.pos_before, 0) * t.sh < 0)::int) as exit_share,
                   avg({sgn} * (t.p_prev - t.p_24h)) as momentum,
                   avg({sgn} * (t.p_vwap - t.p_prev)) as paid_vs_prev,
                   avg({sgn} * (t.p_1h_after - t.p_vwap)) as markout_1h,
                   avg({sgn} * (1 / (1 + exp(-(t.recal_a + t.recal_b * {logit('t.p_vwap')}))) - t.p_vwap)) as mispricing_edge,
                   avg((t.resolution_type = 'scheduled')::int) as scheduled_share,
                   avg(t.numeric_threshold::int) as numeric_share,
                   avg((t.geo_scope = 'us')::int) as us_share,
                   avg(t.has_fee::int) as fee_market_share,
                   {cat_shares},
                   max(t.ts) as feat_max_trade_ts
            from ft t
            where t.k <= {K}
            group by 1
        """)
        con.sql(f"""
            create or replace temp table lab as
            select c.wallet_id,
                   count(*) as n_later, sum(wm.pnl) as pnl_later, sum(wm.stake) as stake_later,
                   count(*) filter (not wm.has_fee) as n_later_nofee,
                   sum(wm.pnl) filter (not wm.has_fee) as pnl_later_nofee,
                   sum(wm.stake) filter (not wm.has_fee) as stake_later_nofee,
                   min(wm.first_ts) as label_min_entry_ts, max(wm.close_ts) as label_max_close_ts
            from cut c join '{W}/wallet_market.parquet' wm using (wallet_id)
            where wm.first_ts > c.cutoff and wm.y is not null and wm.stake > 0
              and wm.close_ts < c.label_end
            group by 1
        """)
        con.sql(f"""
            copy (
              select c.wallet_id, c.cohort, c.first_ts, c.tk, c.cutoff, c.label_end,
                     c.mm_share as meta_mm_share,
                     f.* exclude (wallet_id),
                     p.early_pnl, p.early_stake,
                     p.early_pnl / nullif(p.early_stake, 0) as early_roi,
                     p.two_sided_mkt_share, p.resolved_by_cutoff_share, p.win_share_resolved,
                     coalesce(l.n_later, 0) as n_later, l.pnl_later, l.stake_later,
                     l.pnl_later / l.stake_later as roi_later,
                     coalesce(l.n_later_nofee, 0) as n_later_nofee,
                     l.pnl_later_nofee / nullif(l.stake_later_nofee, 0) as roi_later_nofee,
                     l.label_min_entry_ts, l.label_max_close_ts
              from cut c join feats f using (wallet_id) join posagg p using (wallet_id)
              left join lab l using (wallet_id)
              where c.cutoff < c.label_end
            ) to '{W}/skill_frame_K{K}.parquet' (format parquet, compression zstd)""")
        r = con.sql(f"""select cohort, count(*) as wallets_with_K,
                               sum((n_later >= {C.SKILL_MIN_LATER_MARKETS})::int) as eligible
                        from '{W}/skill_frame_K{K}.parquet' group by 1 order by 1""").fetchall()
        print(f"K={K}: {r} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
