"""The committed label cache and validation sample are well formed."""
from __future__ import annotations

import csv

from pmskill import config as C
from pmskill.labeling import CATEGORIES, GEO, RES_TYPES


def test_label_cache_values_are_in_taxonomy():
    rows = list(csv.DictReader((C.LABELS / "topic_labels.csv").open()))
    assert len(rows) > 10_000
    assert {r["category"] for r in rows} <= set(CATEGORIES)
    assert {r["resolution_type"] for r in rows} <= set(RES_TYPES)
    assert {r["geo_scope"] for r in rows} <= set(GEO)
    assert len({r["unit_id"] for r in rows}) == len(rows)


def test_validation_sample_is_blind_and_untouched_by_the_model():
    rows = list(csv.DictReader((C.LABELS / "validation_sample.csv").open()))
    assert len(rows) == 300
    assert "model_label" not in rows[0]
    # human labels are either still empty or valid taxonomy codes
    assert {r["human_label"].strip() for r in rows} <= set(CATEGORIES) | {""}
