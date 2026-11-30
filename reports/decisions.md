# Decisions

One line of reasoning each. Entries are in the order they were made. The
section "Primary metrics" was written on 2026-11-28 **before any model was
fitted or any test-period result was computed**; the only test-period facts
known at that point were row counts.

## Data

| # | Decision | Why |
|---|---|---|
| D1 | Analysis window = the trade census, 2022-11-21 to 2026-03-29, all topics. | It is the only source here with every market's fills and both counterparties; the post-census pull covers midterm races only. |
| D2 | Binary markets only; one outcome per market = outcome index 0 (read from the census `predictions` table, never guessed). A fill in the other token at price q is recorded as the opposite side of the reference token at 1 − q. | Yes/No tokens are complements; one signed position and one price per market avoids double counting. |
| D3 | Resolution = exactly one token flagged `winner`. 18 markets with no winner (void / 50-50) and 61,213 unresolved at census end are dropped. | The brief excludes voids; unresolved markets have no label. |
| D4 | "End of market" = the scheduled end (`expiration_time`), not the realised close. A snapshot at *end − h* is kept only if the market was still open then. | The realised close is known only after the fact; conditioning on it leaks outcome timing for markets that can resolve early. Everything that decides inclusion is knowable at the snapshot. |
| D5 | Horizons 30d, 7d, 1d **and 1h**. | Median market life is 1.3 days; without a short horizon most sports and crypto markets never enter. |
| D6 | Price = last trade before the snapshot (the largest fill in the last second with a trade), no older than 7d / 3d / 1d / 6h for the four horizons. | The census has trades, not quotes. A staleness cap keeps "the price" meaningful; the cap scales with the horizon. |
| D7 | Minimum volume = $1,000 traded **before the snapshot** (taker cash outlay). | Below that a single small order sets the price. Measured before the snapshot so the filter uses no future information. |
| D8 | Wallet "trade" = all of a wallet's fills in one market in one second. | One order can fill against many makers; counting fills would let one click count as ten trades. |
| D9 | Profit in a market = cash in − cash out + net shares × outcome, resolved markets only. Stake = dollars paid for the side the wallet ended net long. Return = Σ profit / Σ stake. Gross of fees. | Path-free and exact for hold-to-resolution traders; fee schedules changed over the window and are not in the data, so fee-bearing markets are handled as a sensitivity instead. |
| D10 | Label unit for the LLM = platform series where one exists, else the event; 18,573 units cover every series with a fill and every stand-alone event in the price sample or with ≥ 50 fills. | Events in a series share a topic by construction; labelling 316k events one by one would buy nothing. |
| D11 | The model sees titles and questions only, not the platform's tags. | Keeps the platform-derived category as an independent consistency check. |
| D12 | Taxonomy of 12 topics + `other`, and three attributes (resolution type, numeric threshold, geography). See `data/labels/prompt.md`. | Proposed from the largest series and a sample of stand-alone events. |

## Split (fixed before modelling)

| # | Decision | Why |
|---|---|---|
| S1 | Split date **2026-02-20 00:00 UTC**. Markets closing before it are training; markets closing on or after it are test, and only their snapshots taken on or after the split are used. | 77.5% of sample markets close before 2026-02-21, so the test period holds the last ~22%. |
| S2 | Tuning fold = markets closing 2026-01-20 → 2026-02-20; models are tuned there, then refitted on all pre-split data. | Time-ordered validation inside the training period. |
| S3 | An event with any test market is removed from training. | Markets in an event share news; no event on both sides. |
| S4 | Part 2 training wallets: first trade before the split; features up to 24h after the K-th trade; label from markets first entered after that cutoff and **resolved before the split**. Test wallets: first trade on or after the split; label from markets resolved by the end of the census. | No post-split fill or outcome touches training. |
| S5 | "Top quintile" threshold for the skill label is the 80th percentile of later return among **training** wallets, applied unchanged to test wallets. | The label definition itself must not use test data. |

## Primary metrics (written before looking at test results)

**Part 1 — is the gap predictable?** Test-set mean Brier score and mean log
loss, pooled over horizons, of the LightGBM challenger minus the better of two
baselines (raw price; price recalibrated by topic × horizon on training data),
with event-clustered 95% bootstrap intervals (1,000 draws). The gap is called
predictable only if the interval for the difference excludes zero on both
metrics. Per-horizon and per-topic numbers are secondary.

**Part 2a — does skill exist?** Spearman correlation of a wallet's return
between two disjoint random halves of its resolved markets (wallets with ≥ 20
markets per half), against a permutation benchmark.

**Part 2b — can it be predicted early?** On test wallets at K = 10: ROC-AUC
for the top-quintile label, LightGBM against the one-feature heuristic (profit
on the first K trades). Secondary: PR-AUC, precision in the top-scored decile,
calibration, realised later return of the top decile against the rest; K = 5,
20, 50; profitable-or-not label.

**Capstone.** Change in test Brier and log loss when the net position of
predicted-skilled wallets is added to the Part 1 challenger, same intervals.

A null on any of these is reported as a null.

## Modelling choices

| # | Decision | Why |
|---|---|---|
| M1 | LightGBM in Part 1 starts from the price: logit(price) is the initial score and trees learn corrections only. | The model can never do worse than "trust the price" for lack of capacity; any gain is a real correction. |
| M2 | Small grid (leaves 7/15/31, min leaf 100/400, L2 1/20), early stopping on the validation fold, then one refit on all pre-split data with the round count scaled by the extra data. | Enough to tune, small enough that the validation fold is not over-fitted. |
| M3 | Recalibration baseline is fitted per topic × horizon when the cell has ≥ 500 training rows, else per horizon. | Thin cells would add noise to a baseline that is supposed to be hard to beat. |
| M4 | Skill models use raw (unshrunk) later return as the label and gross-of-fee profits. | Shrinkage would use information across wallets from the label window; fees are handled as a sensitivity. |
| M5 | Tuning fold for the skill models = the latest 20% of training wallets by first-trade time. | Time-ordered inside the training period. Their label windows overlap the earlier wallets' in calendar time; both lie wholly before the split. |
| M6 | Likely market makers = wallets with ≥ 50% of volume from resting orders in markets where they rested orders on both sides. The flag uses the wallet's full history and is used for **reporting strata only**, never as a feature. | The brief asks for them to be analysed separately; a full-history flag as a feature would leak. |
| M7 | Capstone: a wallet's score enters a snapshot only if its scoring cutoff (10th trade + 24h) precedes the snapshot. Training-period wallets get out-of-fold scores. | No wallet is scored with information from after the snapshot, and no wallet is scored by a model that saw its own label. |
| M8 | Specialty shrinkage constant k per topic comes from that topic's split-half reliability: k = n_half·(1−ρ)/ρ. | Data-driven; k reads as "resolved markets needed before a record is half signal". |
| M9 | SHAP values are exact TreeSHAP from LightGBM's `pred_contrib`. | Same algorithm as the `shap` package, one dependency fewer. |

## Things changed after seeing a result (all disclosed)

| # | Change | When | Effect on conclusions |
|---|---|---|---|
| P1 | "Last price" tie-break made deterministic (largest fill in the last second). | After the automated recompute test found 13% of snapshots had several prints in their last second. Whole pipeline re-run. | None. Across P1 and P4 the primary Brier difference moved from −0.00023 to −0.00030; its interval included zero every time. |
| P2 | Trading-rule sanity check: a second entry rule (worst of last print, 24h average, last same-side taker price) added next to the original (last print). | After the original rule showed an implausible test return. Both are reported. | Turns an apparent profit into a loss; consistent with the primary null. |
| P3 | Post-hoc diagnostics for Part 1 (model without microstructure features; 24h average price as a forecast). | After the primary test result. Labelled post hoc in the output file. | Explanatory only. |
| P4 | Row order of model frames fixed by sorting; model features rounded to 8 decimals. | After two runs picked different near-tied hyper-parameters, and a full rebuild moved the skill AUC in the fourth decimal (parallel float sums differ in their last bits, which changes which values tie). | None; makes runs reproducible. |
| P5 | Calibration split by the LLM's resolution-type attribute, and the interval the primary test would have had with rows treated as independent, added to the outputs. | After the primary result, to back two statements in the write-up with files. | Explanatory only. |
