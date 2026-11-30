"""Stage 1: slim, YES-normalised fills.

Reads the 588M-fill census (long string keys, 22 GB) once and writes a compact
copy: integer wallet ids, integer market ids, and every fill expressed in the
market's reference outcome (outcome index 0 - never guessed, read from the
census `predictions` table).

A fill in the complementary token at price q is the same economic trade as the
opposite side of the reference token at 1 - q, so one signed quantity and one
price describe both tokens.

Outputs (data/work):
  wallets.parquet          wallet_id <-> address
  tokens.parquet           prediction_id -> market_id, outcome_idx
  fills/ym=YYYY-MM.parquet ts, market_id, maker_id, taker_id, p_yes, q, taker_buys_yes
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmskill import config as C  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-months", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    con = C.duck()
    C.FILLS.mkdir(parents=True, exist_ok=True)
    trades_glob = f"{C.CENSUS}/trades/*/*/*/*.parquet"

    tok = C.WORK / "tokens.parquet"
    if a.force or not tok.exists():
        con.sql(f"""
            copy (
              select prediction_id, market_id::integer as market_id,
                     outcome_idx::tinyint as outcome_idx, outcome, winner
              from '{C.CENSUS}/predictions.parquet'
              where n_outcomes = 2
            ) to '{tok}' (format parquet, compression zstd)""")
    wal = C.WORK / "wallets.parquet"
    if a.force or not wal.exists():
        t0 = time.time()
        con.sql(f"""
            copy (
              with a as (
                select maker_address as address, count(*) as n_maker, 0 as n_taker
                from read_parquet('{trades_glob}') group by 1
                union all
                select taker_address, 0, count(*)
                from read_parquet('{trades_glob}') group by 1
              ), b as (
                select address, sum(n_maker) as n_maker_fills, sum(n_taker) as n_taker_fills
                from a group by 1
              )
              select (row_number() over (order by address))::integer as wallet_id, *
              from b
            ) to '{wal}' (format parquet, compression zstd)""")
        print(f"wallets built in {time.time() - t0:.0f}s", flush=True)

    months = sorted(
        (p.parent.name.split("=")[1], p.name.split("=")[1])
        for p in Path(C.CENSUS, "trades").glob("year=*/month=*")
    )
    if a.limit_months:
        months = months[: a.limit_months]
    for y, m in months:
        out = C.FILLS / f"ym={y}-{m}.parquet"
        if out.exists() and not a.force:
            continue
        t0 = time.time()
        src = f"{C.CENSUS}/trades/year={y}/month={m}/*/*.parquet"
        tmp = out.with_suffix(".tmp")
        con.sql(f"""
            copy (
              select epoch(t.timestamp)::bigint as ts,
                     k.market_id,
                     mw.wallet_id as maker_id,
                     tw.wallet_id as taker_id,
                     (case when k.outcome_idx = 0 then t.price else 1 - t.price end)::float as p_yes,
                     t.quantity::float as q,
                     (t.taker_bought = (k.outcome_idx = 0)) as taker_buys_yes
              from read_parquet('{src}') t
              join '{tok}' k on t.prediction_id = k.prediction_id
              join '{wal}' mw on t.maker_address = mw.address
              join '{wal}' tw on t.taker_address = tw.address
              order by k.market_id, ts
            ) to '{tmp}' (format parquet, compression zstd)""")
        tmp.rename(out)
        n = con.sql(f"select count(*) from '{out}'").fetchall()[0][0]
        print(f"{y}-{m}: {n:,} fills in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
