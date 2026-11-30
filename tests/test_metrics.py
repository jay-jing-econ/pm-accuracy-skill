"""Unit tests for the metric code (no data needed)."""
from __future__ import annotations

import numpy as np

from pmskill import metrics as M
from pmskill.labeling import CATEGORIES, parse_line


def test_calibration_fit_recovers_truth():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.02, 0.98, 200_000)
    y = (rng.uniform(size=p.size) < p).astype(float)
    a, b = M.calib_fit(p, y)
    assert abs(a) < 0.03 and abs(b - 1) < 0.03
    # a market that is not extreme enough: true prob is more extreme than price
    q = M.expit(1.3 * M.logit(p))
    y2 = (rng.uniform(size=p.size) < q).astype(float)
    assert abs(M.calib_fit(p, y2)[1] - 1.3) < 0.05


def test_ece_zero_for_perfect_and_positive_for_biased():
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 1, 400_000)
    y = (rng.uniform(size=p.size) < p).astype(float)
    assert M.ece(p, y) < 0.005
    assert M.ece(np.clip(p + 0.1, 0, 1), y) > 0.05


def test_cluster_bootstrap_is_wider_than_iid_when_clusters_matter():
    rng = np.random.default_rng(2)
    cl = np.repeat(np.arange(200), 50)
    v = rng.normal(size=200)[cl] + 0.1 * rng.normal(size=cl.size)
    wide = M.ClusterBoot(cl, n_boot=400).mean_ci(v)
    iid = M.ClusterBoot(np.arange(cl.size), n_boot=400).mean_ci(v)
    assert (wide["hi"] - wide["lo"]) > 3 * (iid["hi"] - iid["lo"])
    assert wide["n_events"] == 200


def test_bootstrap_is_seeded():
    cl = np.arange(500) % 40
    v = np.random.default_rng(3).normal(size=500)
    assert M.ClusterBoot(cl).mean_ci(v) == M.ClusterBoot(cl).mean_ci(v)


def test_label_parser_rejects_bad_lines():
    assert parse_line('{"id":"E:1","c":"sports","r":"scheduled","n":false,"g":"us"}')["category"] == "sports"
    assert parse_line('{"id":"E:1","c":"football","r":"scheduled","n":false,"g":"us"}') is None
    assert parse_line('{"id":"E:1","c":"sports","r":"scheduled","n":"no","g":"us"}') is None
    assert parse_line("not json") is None
    assert len(CATEGORIES) == 13
