"""Stage 0: measure the source data and write reports/00_data_inventory.md.

Every count in the report is computed here from the files on disk.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmskill import config as C  # noqa: E402


def main() -> None:
    con = C.duck()
    A = C.CENSUS
    q = lambda s: con.sql(s).fetchall()  # noqa: E731
    schema = lambda f: ", ".join(f"`{r[0]}` {r[1].lower()}" for r in q(f"describe select * from {f}"))  # noqa: E731
    trades = f"read_parquet('{A}/trades/*/*/*/*.parquet')"
    n_tr, t0, t1 = q(f"select count(*), min(timestamp)::date, max(timestamp)::date from {trades}")[0]
    n_wal = q(f"""select count(*) from (select maker_address a from {trades} union select taker_address from {trades})""")[0][0]
    by_year = q(f"select year(timestamp), count(*) from {trades} group by 1 order by 1")
    mk = q(f"""select count(*), count(distinct event_id), sum((close_time is null)::int),
                      sum((expiration_time is null)::int), sum(coalesce(has_fee, false)::int)
               from '{A}/markets.parquet'""")[0]
    cats = q(f"select category, count(*) from '{A}/markets.parquet' group by 1 order by 2 desc")
    ev = q(f"select count(*), sum((series_id is not null)::int), count(distinct series_id) from '{A}/events.parquet'")[0]
    pr = q(f"select count(*), sum((n_outcomes = 2)::int) from '{A}/predictions.parquet'")[0]
    res = q(f"select resolution, count(*) from '{C.WORK}/markets.parquet' group by 1 order by 2 desc")
    traded = q(f"select count(distinct market_id) from read_parquet('{C.FILLS}/*.parquet')")[0][0]
    n_slim = q(f"select count(*) from read_parquet('{C.FILLS}/*.parquet')")[0][0]
    gm = q(f"select count(*) from '{C.GAMMA_MARKETS}'")[0][0]
    joined = q(f"""select count(*) from '{A}/markets.parquet' a
                   join '{C.GAMMA_MARKETS}' g on cast(a.market_id as varchar) = g.market_id""")[0][0]
    life = q(f"""select quantile_cont(epoch(expiration_time) - epoch(market_start_time), [0.25, 0.5, 0.75, 0.9])
                 from '{A}/markets.parquet'""")[0][0]
    early = q(f"""select avg((close_time < expiration_time)::int) from '{A}/markets.parquet'
                  where close_time is not null and expiration_time is not null""")[0][0]
    endchk = q(f"""
        with s as (select distinct market_id from '{C.WORK}/snapshots.parquet')
        select count(*), avg((g.end_date_epoch = m.sched_end_ts)::int),
               avg((abs(m.close_ts - m.sched_end_ts) <= 60)::int), avg((m.close_ts = m.sched_end_ts)::int)
        from '{C.WORK}/markets.parquet' m join s using (market_id)
        join (select try_cast(market_id as integer) as market_id, end_date_epoch from '{C.GAMMA_MARKETS}') g using (market_id)
    """)[0] if (C.WORK / "snapshots.parquet").exists() else None
    post = q(f"select count(*), count(distinct condition_id) from '{C.SOURCE_ROOT}/interim/trades/dataapi_fills.parquet'")[0]
    fm = lambda x: f"{x:,}"  # noqa: E731

    md = f"""# Data inventory

Measured by `scripts/00_inventory.py` from the files on disk, except where a
cell says otherwise.

## What exists

The parent repository (`pmb`) is a collection pipeline. Three of its holdings
matter for this project.

| Table | Location (under the data root) | Rows | Key | What it holds |
|---|---|---:|---|---|
| **Trade census: fills** | `external/akey_gregoire_harvie_martineau/trades/year=/month=/day=/data.parquet` | {fm(n_tr)} | fill | every Polymarket fill {t0} → {t1}, all topics, with both counterparties |
| Census: markets | `…/markets.parquet` | {fm(mk[0])} | `market_id` | question, event, start / close / scheduled-end times, fee flag |
| Census: events | `…/events.parquet` | {fm(ev[0])} | `event_id` | title, series, mutually-exclusive flag |
| Census: tokens | `…/predictions.parquet` | {fm(pr[0])} | `prediction_id` (token) | market, outcome name, outcome index, **winner** |
| Census: bars | `…/ohlcv_5m/`, `ohlcv_1h/`, `ohlcv_1d.parquet` | — | token × bar | trade-price bars (not used: rebuilt from fills so that both tokens share one price) |
| Census: wallet summaries | `…/user_features.parquet`, `user_pnl_summary.parquet`, `pnl_change_monthly.parquet` | — | wallet | full-history aggregates (**not used**: they would leak the future into any early-behaviour feature) |
| Gamma universe | `interim/markets.parquet`, `interim/events.parquet` | {fm(gm)} markets | `market_id` | descriptions and platform tags, walk of 2026-09-08 |
| Post-census fills | `interim/trades/dataapi_fills.parquet` | {fm(post[0])} | fill | 2026-03-29 → 2026-11-09, **midterm-race markets only** ({fm(post[1])} markets) |
| CLOB midpoints | `interim/prices/clob_1m/` | 2.2 bn (parent repo's stock-take; not re-counted) | token × minute | political markets only, from 2024-03 |

### Schemas used

- **fills**: {schema(trades)}
- **markets**: {schema(f"'{A}/markets.parquet'")}
- **events**: {schema(f"'{A}/events.parquet'")}
- **tokens (`predictions`)**: {schema(f"'{A}/predictions.parquet'")}

## Answers to the questions in the brief

- **Date range.** Fills run {t0} → {t1}. Activity is extremely back-loaded:
  {"; ".join(f"{int(y)}: {fm(n)}" for y, n in by_year)} fills.
- **How markets link to events.** `markets.event_id` → `events.event_id`
  ({fm(mk[1])} events for {fm(mk[0])} markets). {fm(ev[1])} of {fm(ev[0])} events also belong to one of
  {fm(ev[2])} recurring series (`nba-2026`, `btc-up-or-down-hourly`, …).
- **How resolution is recorded.** `predictions.winner` per token. {fm(pr[1])} of {fm(pr[0])} tokens
  belong to two-outcome markets. After reading the outcome index:
  {"; ".join(f"{r}: {fm(n)}" for r, n in res)} markets. `markets.outcome_yes` is
  populated for fewer markets and is not used.
- **Do trades carry wallets, sides, sizes, prices, maker/taker?** Yes, all of
  them: `maker_address`, `taker_address`, `taker_bought` (aggressor side),
  `price`, `quantity` (shares). {fm(n_wal)} distinct wallets.
- **Topics.** The census has a 7-class category derived from platform tags
  ({"; ".join(f"{c}: {fm(n)}" for c, n in cats)}). It is kept aside as a
  consistency check on the LLM labels.
- **Market lifetimes.** Scheduled life (start → scheduled end) quartiles:
  {life[0] / 3600:.1f} h, {life[1] / 3600:.1f} h, {life[2] / 86400:.1f} d; 90th percentile {life[3] / 86400:.1f} d.
  {early:.1%} of markets close before their scheduled end.
- **Is the scheduled end set in advance?** The design takes price snapshots at fixed times before
  `expiration_time`, so that field must not be the realised close in disguise. {("Among the " + fm(endchk[0]) + " sample markets it equals the Gamma API's `endDate` for " + format(endchk[1], ".1%") + ", is within a minute of the realised close for " + format(endchk[2], ".1%") + " (short crypto windows that close on schedule) and is exactly equal to it for " + format(endchk[3], ".1%") + ". An edit of `endDate` by the platform before the walk cannot be ruled out.") if endchk else "(run after stage 3 to fill this in)"}
- **Fees.** {fm(mk[4])} markets carry a taker fee flag; the fee schedule itself is not in the data.

## What is missing, and what was done about it

| Gap | Consequence | Handling |
|---|---|---|
| No quotes or order books (a single book snapshot exists) | "Price" must come from trades; no true spread | Price = last trade before the snapshot with a staleness cap; spread proxied by the gap between the last taker buy and sell |
| Fills after 2026-03-29 cover midterm races only | Cannot extend the all-topic analysis past the census | Analysis window = the census |
| Fee schedule not recorded | Profits are gross of fees | Fee-bearing markets excluded in sensitivity checks |
| CLOB midpoints only for political markets | Cannot use midpoints as the price for all topics | Not used |
| No human topic labels | LLM label quality unverified by a person | 300-market blind sample written for hand labelling; status "pending human validation" |
| `ANTHROPIC_API_KEY` not set in this environment | API labelling path could not be run here | Labels produced in batches by Claude Haiku sub-agents with the same prompt, cached to `data/labels/topic_labels.csv`; the API path is in `scripts/04_label_topics.py api` |

Nothing essential is missing: outcomes and a full price history (as trades)
are both present, so no new pull from the Gamma or CLOB APIs was needed.

## Working copy built from the census

`scripts/01_build_fills.py` writes a slim copy: {fm(n_slim)} fills on {fm(traded)} two-outcome
markets, integer wallet and market ids, every fill expressed in the market's
reference outcome (outcome index 0). {fm(n_tr - n_slim)} fills on markets with more than
two outcomes are dropped. Gamma metadata joins for {fm(joined)} of {fm(mk[0])} census markets.
"""
    (C.REPORTS / "00_data_inventory.md").write_text(md)
    print(md[:1500])


if __name__ == "__main__":
    main()
