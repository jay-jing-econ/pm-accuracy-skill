"""Stage 2: one row per binary market, with its resolution.

Sources: census `markets`, `events`, `predictions`; Gamma universe walk for
descriptions and tags (context for the topic labels only).

The reference outcome is outcome index 0 ("Yes", "Up", "Over", or the first
listed team). `y` is 1 when the reference outcome won. Markets where neither
token won (voided / 50-50) or no winner is recorded (unresolved at the end of
the census) get y = NULL and are excluded downstream.

Output: data/work/markets.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmskill import config as C  # noqa: E402


def main() -> None:
    con = C.duck()
    out = C.WORK / "markets.parquet"
    con.sql(f"""
        copy (
          with res as (
            select market_id::integer as market_id,
                   max(case when outcome_idx = 0 then outcome end) as outcome0,
                   max(case when outcome_idx = 1 then outcome end) as outcome1,
                   max(case when outcome_idx = 0 then winner::int end) as w0,
                   max(case when outcome_idx = 1 then winner::int end) as w1
            from '{C.CENSUS}/predictions.parquet'
            where n_outcomes = 2
            group by 1
          ),
          g as (
            select try_cast(market_id as integer) as market_id,
                   description, tag_slugs
            from '{C.GAMMA_MARKETS}'
          )
          select m.market_id::integer as market_id,
                 m.event_id,
                 m.question,
                 e.title as event_title,
                 e.series_id,
                 e.mutually_exclusive,
                 m.category as census_category,
                 g.tag_slugs,
                 left(g.description, 400) as description,
                 r.outcome0, r.outcome1,
                 (r.outcome0 = 'Yes') as is_yes_no,
                 case when r.w0 = 1 and r.w1 = 0 then 1
                      when r.w0 = 0 and r.w1 = 1 then 0 end as y,
                 case when r.w0 is null and r.w1 is null then 'unresolved'
                      when r.w0 + r.w1 = 1 then 'resolved'
                      else 'void' end as resolution,
                 epoch(m.market_start_time)::bigint as start_ts,
                 epoch(m.close_time)::bigint as close_ts,
                 epoch(m.expiration_time)::bigint as sched_end_ts,
                 coalesce(m.has_fee, false) as has_fee
          from '{C.CENSUS}/markets.parquet' m
          join res r on r.market_id = m.market_id
          left join '{C.CENSUS}/events.parquet' e on e.event_id = m.event_id
          left join g on g.market_id = m.market_id
        ) to '{out}' (format parquet, compression zstd)""")
    con.sql(f"""
        select resolution, count(*) as n, count(distinct event_id) as events,
               avg(y) as share_ref_wins
        from '{out}' group by 1 order by 2 desc""").show()


if __name__ == "__main__":
    main()
