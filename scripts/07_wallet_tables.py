"""Stage 7: wallet-level tables from the fills.

Every fill is seen twice, once from the taker and once from the maker.
A wallet "trade" is all of its fills in one market in one second (one
on-chain transaction, to a close approximation).

Outputs (data/work):
  wallet_market.parquet  one row per (wallet, market): entry time, position,
                         cash flows, realised profit and stake once resolved
  first_trades.parquet   each wallet's first 50 trades, in time order (k = 1..50)
  wallet_summary.parquet per-wallet totals

Profit in a resolved market = cash received - cash paid + net shares x outcome.
Stake = dollars paid for the side the wallet ended net long (YES purchases if
net long YES, NO-equivalent purchases otherwise). Gross of fees.

`mm_share` is the share of a wallet's volume that comes from resting (maker)
orders in markets where it rested orders on both sides: the two-sided-quoting
flag for likely market makers.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmskill import config as C  # noqa: E402

SIDES = """
    select f.ts, f.market_id, f.taker_id as wallet_id, f.p_yes, f.q,
           (case when f.taker_buys_yes then f.q else -f.q end) as sh, 0 as is_maker
    from {src} f
    union all
    select f.ts, f.market_id, f.maker_id, f.p_yes, f.q,
           (case when f.taker_buys_yes then -f.q else f.q end), 1
    from {src} f
"""


def main() -> None:
    con = C.duck()
    part_wm = C.WORK / "parts_wm"
    part_ft = C.WORK / "parts_ft"
    part_wm.mkdir(exist_ok=True)
    part_ft.mkdir(exist_ok=True)
    kmax = max(C.SKILL_K)
    for f in sorted(C.FILLS.glob("ym=*.parquet")):
        ym = f.stem
        o1, o2 = part_wm / f"{ym}.parquet", part_ft / f"{ym}.parquet"
        if o1.exists() and o2.exists():
            continue
        t0 = time.time()
        con.sql(f"""
            create or replace temp table wt as
            select wallet_id, market_id, ts,
                   sum(sh) as sh,
                   sum(-sh * p_yes) as cash,
                   sum(q) as gross_sh,
                   sum(p_yes * q) / sum(q) as p_vwap,
                   count(*) as n_fills,
                   sum(is_maker) as n_maker_fills,
                   sum(case when sh > 0 then q else 0 end) as buy_sh,
                   sum(case when sh > 0 then q * p_yes else 0 end) as buy_cost,
                   sum(case when sh < 0 then q else 0 end) as sell_sh,
                   sum(case when sh < 0 then q * (1 - p_yes) else 0 end) as sell_ncost,
                   sum(case when is_maker = 1 and sh > 0 then q else 0 end) as mk_buy_sh,
                   sum(case when is_maker = 1 and sh < 0 then q else 0 end) as mk_sell_sh
            from ({SIDES.format(src=f"'{f}'")})
            group by 1, 2, 3
        """)
        con.sql(f"""
            copy (
              select wallet_id, market_id, min(ts) as first_ts, max(ts) as last_ts,
                     count(*) as n_trades, sum(n_fills) as n_fills,
                     sum(n_maker_fills) as n_maker_fills,
                     sum(sh) as net_sh, sum(cash) as cash,
                     sum(buy_sh) as buy_sh, sum(buy_cost) as buy_cost,
                     sum(sell_sh) as sell_sh, sum(sell_ncost) as sell_ncost,
                     sum(mk_buy_sh) as mk_buy_sh, sum(mk_sell_sh) as mk_sell_sh
              from wt group by 1, 2
            ) to '{o1}.tmp' (format parquet, compression zstd)""")
        con.sql(f"""
            copy (
              select * from (
                select *, row_number() over (partition by wallet_id order by ts, market_id) as k_month,
                       count(*) over (partition by wallet_id) as n_month
                from wt
              ) where k_month <= {kmax}
            ) to '{o2}.tmp' (format parquet, compression zstd)""")
        Path(f"{o1}.tmp").rename(o1)
        Path(f"{o2}.tmp").rename(o2)
        print(f"{ym}: {time.time() - t0:.0f}s", flush=True)

    t0 = time.time()
    con.sql(f"""
        copy (
          with a as (
            select wallet_id, market_id, min(first_ts) as first_ts, max(last_ts) as last_ts,
                   sum(n_trades) as n_trades, sum(n_fills) as n_fills,
                   sum(n_maker_fills) as n_maker_fills,
                   sum(net_sh) as net_sh, sum(cash) as cash,
                   sum(buy_sh) as buy_sh, sum(buy_cost) as buy_cost,
                   sum(sell_sh) as sell_sh, sum(sell_ncost) as sell_ncost,
                   sum(mk_buy_sh) as mk_buy_sh, sum(mk_sell_sh) as mk_sell_sh
            from read_parquet('{part_wm}/*.parquet') group by 1, 2
          )
          select a.*, m.y, m.close_ts, m.event_id, m.has_fee,
                 (a.cash + a.net_sh * m.y)::double as pnl,
                 (case when a.net_sh >= 0 then a.buy_cost else a.sell_ncost end)::double as stake
          from a join '{C.WORK}/markets.parquet' m using (market_id)
        ) to '{C.WORK}/wallet_market.parquet' (format parquet, compression zstd)""")
    print(f"wallet_market: {time.time() - t0:.0f}s", flush=True)
    con.sql(f"""
        copy (
          select wallet_id, market_id, ts, sh, cash, gross_sh, p_vwap, n_fills, n_maker_fills, k
          from (
            select *, row_number() over (partition by wallet_id order by ts, market_id) as k
            from read_parquet('{part_ft}/*.parquet')
          ) where k <= {kmax}
          order by wallet_id, k
        ) to '{C.WORK}/first_trades.parquet' (format parquet, compression zstd)""")
    con.sql(f"""
        copy (
          with n as (
            select wallet_id, sum(n_month) as n_trades from (
              select distinct wallet_id, n_month, filename
              from read_parquet('{part_ft}/*.parquet', filename = true) where k_month = 1
            ) group by 1
          ),
          wm as (
            select wallet_id, min(first_ts) as first_ts, max(last_ts) as last_ts,
                   count(*) as n_markets,
                   count(*) filter (y is not null) as n_resolved,
                   sum(pnl) filter (y is not null) as pnl,
                   sum(stake) filter (y is not null) as stake,
                   sum(n_fills) as n_fills, sum(n_maker_fills) as n_maker_fills,
                   sum(buy_sh + sell_sh) as gross_sh,
                   avg((buy_sh > 0 and sell_sh > 0)::int) as frac_two_sided,
                   sum(case when mk_buy_sh > 0 and mk_sell_sh > 0 then mk_buy_sh + mk_sell_sh else 0 end)
                     / nullif(sum(buy_sh + sell_sh), 0) as mm_share
            from '{C.WORK}/wallet_market.parquet' group by 1
          )
          select wm.*, n.n_trades from wm join n using (wallet_id)
        ) to '{C.WORK}/wallet_summary.parquet' (format parquet, compression zstd)""")
    print(f"first trades + summary: {time.time() - t0:.0f}s", flush=True)
    con.sql(f"""select count(*) as wallet_markets, count(distinct wallet_id) as wallets,
                       sum((y is not null)::int) as resolved,
                       round(sum(pnl), 0) as pnl_sum, round(sum(stake), 0) as stake_sum
                from '{C.WORK}/wallet_market.parquet'""").show()
    con.sql(f"select count(*) as rows, count(distinct wallet_id) as wallets from '{C.WORK}/first_trades.parquet'").show()


if __name__ == "__main__":
    main()
