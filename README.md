# Market accuracy and trader skill on Polymarket

**On 588 million Polymarket trades, the price turns out to be hard to beat: a 33-feature gradient-boosted model does not improve on it in a held-out period. Traders are easier to read: a wallet's first ten trades pick out a group 1.9× as likely to be profitable later (AUC 0.61).**

**Results site: <https://jay-jing-econ.github.io/pm-accuracy-skill/>** (source in [`docs/`](docs/index.html); to view locally, `python -m http.server --directory docs`). Every number: [`reports/results_memo.md`](reports/results_memo.md).

| | |
|---|---|
| ![Calibration](docs/figures/calibration.png) | ![Model against the price](docs/figures/gap_model.png) |
| ![Skill score deciles](docs/figures/skill_deciles.png) | ![Skill across topics](docs/figures/specialty.png) |

## What I was trying to predict or learn

**How accurate are prediction-market prices, and can we tell early which traders are skilled, and at what?**

1. **Market accuracy.** Label every market's topic with an LLM, measure how well prices match outcomes by topic, then test whether the gap between price and outcome is predictable from market features.
2. **Trader skill.** Test whether skill exists at all, then predict from a wallet's first trades whether it will be a good trader later, and in which topics.
3. **Capstone.** Does knowing *who* holds a market improve the price forecast?

The same three problems show up in spend data: categorising free-text transactions, scoring a new account from its first few transactions, and checking that a risk score means what it says.

## What I found

| Question | Answer | Evidence (test period unless noted) |
|---|---|---|
| Are prices accurate? | Yes. Prices miss realised frequencies by **0.5 points** on average. Favourites win slightly more often than priced (slope 1.05), and "Yes" is a little overpriced on open-ended "will it happen by…" questions (log-odds tilt −0.24, against −0.03 for scheduled events). | 235,878 price snapshots, 166,010 markets, 69,799 events |
| Is the remaining gap predictable? | **No.** LightGBM changes the Brier score by −0.00030 (−0.30%), 95% interval [−0.00069, +0.00003]; log loss −0.00086 [−0.00211, +0.00012]. | 49,972 snapshots in 12,821 events after the split |
| Can you trade on it? | No. The rule looks spectacular at the last printed price (+77% per dollar) and shows no profit at a realistic one (−9%, interval −17.5% to +1.3%). | Threshold chosen on validation |
| Does knowing who is trading help? | **No.** Adding the net position of high-scored wallets changes the Brier score by +0.00007 [−0.00004, +0.00017]. | Same test snapshots |
| Does trader skill exist? | Yes, but it is thin: return on one half of a wallet's events predicts the other half with rank correlation **0.075** (shuffled benchmark < 0.004). It is 0.24 among likely market makers and zero in sports. | 320,012 wallets, all periods |
| Can skill be seen early? | **Yes, modestly.** From the first 10 trades: AUC **0.61** for "profitable later", **0.58** for "top fifth by return". The top-scored tenth is profitable 58% of the time against 31% overall (1.9×). Profit on those first trades alone scores 0.52. | 52,639 wallets that first traded after the split |
| Is skill topic-specific? | Mostly not. Within-topic persistence averages 0.16, cross-topic 0.14. A wallet's starting topic does not predict where it later does best (49.4% do better "at home"). | 72,583 wallets for the home-topic test |

Three of these are nulls. They are reported as nulls: the primary metrics were written down in [`reports/decisions.md`](reports/decisions.md) before any test result existed.

## Why this approach

- **One outcome per market, clustered by event.** Yes and No tokens are complements and markets in an event share news, so every interval resamples whole events. Treating rows as independent would have turned the main null into a "significant" finding (interval [−0.00048, −0.00014] instead of one that includes zero).
- **Snapshots at fixed times before the scheduled end**, kept only if the market was still open. Using the realised close would leak the timing of the outcome.
- **The challenger starts from the price.** LightGBM takes logit(price) as its initial score and learns corrections only, so a gain must be a real correction. Baselines are the raw price and the price recalibrated by topic.
- **LLM for categorisation, not prediction.** Claude Haiku labelled 18,572 series and events from question text alone into 12 topics plus three attributes. The platform's own tags were withheld so they could serve as an independent check (97.8% agreement). Labels are cached, so reruns cost nothing. (No API key was available in the build environment, so the labels were produced in batches by Claude Haiku sub-agents with the same prompt; the API path in `04_label_topics.py api` is written but was not exercised.)
- **Early-behaviour features that could be computed in production**: price paid, bet size relative to volume, maker share, pacing, exits, price moves after entry, and whether the trades sat on the side Part 1 called underpriced (using only a recalibration fitted on earlier months).
- **Skill before prediction.** A split-half test with a permutation benchmark comes first; without persistence there would be nothing to predict.

## How I validated it

- **One time split, fixed before modelling** (2026-02-20; the last 22% of markets). Training markets closed before it; test snapshots and test wallets start after it. Tuning used a validation fold inside the training period. An event with any test market is removed from training.
- **Pre-registered primary metrics** and a log of everything changed after seeing a result ([`reports/decisions.md`](reports/decisions.md)).
- **Automated leakage tests** (`tests/`, 27 tests): every feature timestamp precedes its label window; a random sample of features is rebuilt from earlier fills only; no market, event or wallet sits on both sides of the split; profits across all wallets sum to zero. One of these tests caught a real reproducibility bug (ties in "last price") during the build.
- **Baselines everywhere**: raw price, recalibrated price, base rate, a one-feature heuristic.
- **Reproducible**: fixed seeds, sorted frames, rounded features. Two full rebuilds from the fills gave identical output files, apart from last-bit float noise (1e-18) in two pooled-return columns.
- **Still pending**: human validation of the LLM labels. A blind 300-market sample is in [`data/labels/validation_sample.csv`](data/labels/validation_sample.csv); `python scripts/04_label_topics.py score` reports accuracy, per-topic precision and recall, and Cohen's kappa once `human_label` is filled in.

## Limitations

- Prices are last trades, not quotes, and profits are before fees. The trading-rule check shows how much that matters.
- A wallet is not a person. Likely market makers (two-sided resting orders) are reported separately; wash trading may inflate volume features.
- Scoring a wallet needs 20 later resolved markets, which keeps 18% of wallets: the active survivors.
- The test period is five and a half weeks in early 2026, dominated by sports and short crypto markets. The 30-day horizon has only 335 test snapshots.
- "Top fifth by return" partly rewards risk-taking; the top-scored tenth on that label still has a negative median return. "Profitable later" is the more useful target.
- The strong persistence in US-election markets largely reflects one correlated bet across many 2024 events.

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate      # Python 3.12
pip install -r requirements.txt
ln -s /path/to/data data/source                    # or export PMSKILL_SOURCE_ROOT=/path/to/data
make all PY=python                                 # about 20 minutes on a 14-core laptop, 36 GB RAM
```

`data/source` must contain the trade census under `external/akey_gregoire_harvie_martineau/` (the Akey, Grégoire, Harvie and Martineau Polymarket dataset, CC-BY 4.0, <https://huggingface.co/datasets/vgregoire/polymarket-users>) and a Gamma API market walk under `interim/markets.parquet` (used only for descriptions). Topic labels come from the committed cache; with `ANTHROPIC_API_KEY` set, `make labels` labels any missing units through the API.

| Step | Script | Output |
|---|---|---|
| 0 | `00_inventory.py` | `reports/00_data_inventory.md` |
| 1–3 | `01_build_fills.py`, `02_build_markets.py`, `03_snapshots.py` | slim fills, markets, price snapshots (`data/work`, not committed) |
| 4 | `04_label_topics.py` | `data/labels/topic_labels.csv`, validation sample |
| 5–6 | `05_calibration.py`, `06_gap_model.py` | calibration tables, test comparison |
| 7–11 | `07_wallet_tables.py` … `11_specialty.py` | persistence, skill model, specialty |
| 12 | `12_capstone.py` | who-is-trading test |
| 13–14 | `13_build_site.py`, `14_write_memo.py` | `docs/data/site.json`, figures, results memo |

Small aggregated results are committed in `outputs/`; raw trades and intermediate tables are not.

## Tools

Python, DuckDB, pandas, scikit-learn, LightGBM, SciPy, matplotlib; the site is hand-written HTML and SVG with no dependencies. **LLM topic labelling used Claude (Haiku), and the project was developed with Claude Code.**
