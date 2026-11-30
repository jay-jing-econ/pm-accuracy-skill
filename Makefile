# Runs the whole project in order, from the trade census to the results site.
# Large intermediate files go to data/work (never committed).
PY ?= python
export PYTHONHASHSEED = 0

.PHONY: all inventory data labels part1 part2 capstone site test clean-work

all: data labels part1 part2 capstone site inventory test

data:            ## slim fills, market table, price snapshots
	$(PY) scripts/01_build_fills.py
	$(PY) scripts/02_build_markets.py
	$(PY) scripts/03_snapshots.py

labels:          ## topic labels from the committed cache (no API call unless units are missing)
	$(PY) scripts/04_label_topics.py prepare
	@if [ -n "$$ANTHROPIC_API_KEY" ]; then $(PY) scripts/04_label_topics.py api; fi
	$(PY) scripts/04_label_topics.py apply
	$(PY) scripts/04_label_topics.py check
	$(PY) scripts/04_label_topics.py score

part1:           ## calibration by topic, then the gap model
	$(PY) scripts/05_calibration.py
	$(PY) scripts/06_gap_model.py

part2:           ## wallet tables, persistence, early-skill model, specialty
	$(PY) scripts/07_wallet_tables.py
	$(PY) scripts/08_skill_persistence.py
	$(PY) scripts/09_skill_features.py
	$(PY) scripts/10_skill_model.py
	$(PY) scripts/11_specialty.py

capstone:
	$(PY) scripts/12_capstone.py

site:            ## docs/data/site.json, the README figures and the results memo
	$(PY) scripts/13_build_site.py
	$(PY) scripts/14_write_memo.py

inventory:
	$(PY) scripts/00_inventory.py

test:
	$(PY) -m pytest -q tests

clean-work:
	rm -rf data/work/fills data/work/parts_* data/work/tmp data/work/*.parquet
