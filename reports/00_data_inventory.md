# Data inventory

Measured by `scripts/00_inventory.py` from the files on disk, except where a
cell says otherwise.

## What exists

The parent repository (`pmb`) is a collection pipeline. Three of its holdings
matter for this project.

| Table | Location (under the data root) | Rows | Key | What it holds |
|---|---|---:|---|---|
| **Trade census: fills** | `external/akey_gregoire_harvie_martineau/trades/year=/month=/day=/data.parquet` | 588,287,492 | fill | every Polymarket fill 2022-11-21 → 2026-03-29, all topics, with both counterparties |
| Census: markets | `…/markets.parquet` | 729,133 | `market_id` | question, event, start / close / scheduled-end times, fee flag |
| Census: events | `…/events.parquet` | 316,429 | `event_id` | title, series, mutually-exclusive flag |
| Census: tokens | `…/predictions.parquet` | 1,458,223 | `prediction_id` (token) | market, outcome name, outcome index, **winner** |
| Census: bars | `…/ohlcv_5m/`, `ohlcv_1h/`, `ohlcv_1d.parquet` | — | token × bar | trade-price bars (not used: rebuilt from fills so that both tokens share one price) |
| Census: wallet summaries | `…/user_features.parquet`, `user_pnl_summary.parquet`, `pnl_change_monthly.parquet` | — | wallet | full-history aggregates (**not used**: they would leak the future into any early-behaviour feature) |
| Gamma universe | `interim/markets.parquet`, `interim/events.parquet` | 3,215,031 markets | `market_id` | descriptions and platform tags, walk of 2026-09-08 |
| Post-census fills | `interim/trades/dataapi_fills.parquet` | 3,175,217 | fill | 2026-03-29 → 2026-11-09, **midterm-race markets only** (8,071 markets) |
| CLOB midpoints | `interim/prices/clob_1m/` | 2.2 bn (parent repo's stock-take; not re-counted) | token × minute | political markets only, from 2024-03 |

### Schemas used

- **fills**: `trade_id` varchar, `timestamp` timestamptz_ns, `market_id` varchar, `event_id` varchar, `prediction_id` varchar, `outcome` varchar, `winner` boolean, `category` varchar, `category_original` varchar, `price` double, `quantity` double, `maker_address` varchar, `taker_address` varchar, `taker_bought` boolean, `day` varchar, `month` varchar, `year` bigint
- **markets**: `market_id` bigint, `question` varchar, `category` varchar, `category_original` varchar, `event_id` varchar, `outcome_yes` boolean, `market_start_time` timestamptz_ns, `close_time` timestamptz_ns, `expiration_time` timestamptz_ns, `can_close_early` boolean, `taker_base_fee` bigint, `has_fee` boolean
- **events**: `event_id` varchar, `event_ticker` varchar, `series_id` varchar, `title` varchar, `category` varchar, `category_original` varchar, `event_start_time` timestamptz_ns, `mutually_exclusive` boolean, `volume` double, `open_interest` double, `n_questions` uinteger, `multi_category_flag` boolean
- **tokens (`predictions`)**: `prediction_id` varchar, `market_id` bigint, `outcome` varchar, `outcome_idx` bigint, `n_outcomes` bigint, `negative_token` varchar, `winner` boolean

## Answers to the questions in the brief

- **Date range.** Fills run 2022-11-21 → 2026-03-29. Activity is extremely back-loaded:
  2022: 1,739; 2023: 193,491; 2024: 31,225,307; 2025: 142,467,376; 2026: 414,399,579 fills.
- **How markets link to events.** `markets.event_id` → `events.event_id`
  (316,362 events for 729,133 markets). 293,277 of 316,429 events also belong to one of
  1,237 recurring series (`nba-2026`, `btc-up-or-down-hourly`, …).
- **How resolution is recorded.** `predictions.winner` per token. 1,458,050 of 1,458,223 tokens
  belong to two-outcome markets. After reading the outcome index:
  resolved: 667,794; unresolved: 61,213; void: 18 markets. `markets.outcome_yes` is
  populated for fewer markets and is not used.
- **Do trades carry wallets, sides, sizes, prices, maker/taker?** Yes, all of
  them: `maker_address`, `taker_address`, `taker_bought` (aggressor side),
  `price`, `quantity` (shares). 2,480,104 distinct wallets.
- **Topics.** The census has a 7-class category derived from platform tags
  (Sports: 371,214; Crypto: 267,203; Politics: 30,763; Weather: 20,910; Finance: 18,264; Culture: 16,390; Tech: 4,389). It is kept aside as a
  consistency check on the LLM labels.
- **Market lifetimes.** Scheduled life (start → scheduled end) quartiles:
  23.9 h, 32.0 h, 7.6 d; 90th percentile 18.1 d.
  20.1% of markets close before their scheduled end.
- **Is the scheduled end set in advance?** The design takes price snapshots at fixed times before
  `expiration_time`, so that field must not be the realised close in disguise. Among the 165,980 sample markets it equals the Gamma API's `endDate` for 99.4%, is within a minute of the realised close for 3.5% (short crypto windows that close on schedule) and is exactly equal to it for 0.0%. An edit of `endDate` by the platform before the walk cannot be ruled out.
- **Fees.** 111,257 markets carry a taker fee flag; the fee schedule itself is not in the data.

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

`scripts/01_build_fills.py` writes a slim copy: 588,258,938 fills on 614,883 two-outcome
markets, integer wallet and market ids, every fill expressed in the market's
reference outcome (outcome index 0). 28,554 fills on markets with more than
two outcomes are dropped. Gamma metadata joins for 728,490 of 729,133 census markets.
