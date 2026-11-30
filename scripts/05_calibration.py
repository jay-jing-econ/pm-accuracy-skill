"""Stage 5: how well do prices match outcomes, by topic and horizon?

Descriptive, on every resolved snapshot (train and test periods together):
calibration curves, Brier score, log loss, expected calibration error, and the
slope and intercept of outcome on logit(price). All intervals are event-level
bootstraps.

Reading the slope: 1 is perfect; above 1 means prices are not extreme enough
(favourites win more often than priced, longshots less often) - the classic
favourite-longshot bias. The intercept is a tilt toward (positive) or against
(negative) the reference outcome, which is "Yes" in Yes/No markets.

Outputs: outputs/calibration_summary.csv, calibration_curves.csv, favourite_longshot.csv,
         calibration_by_resolution_type.csv, sample_counts.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmskill import config as C  # noqa: E402
from pmskill import metrics as M  # noqa: E402
from pmskill.features import load_frame  # noqa: E402

BINS = np.array([0, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, 1.0])
MIN_CELL = 300          # snapshots needed before a topic x horizon cell is reported
SLOPE_BOOT = 300


def cell_summary(d: pd.DataFrame) -> dict:
    p, y = d["p_last"].to_numpy(), d["y"].to_numpy()
    boot = M.ClusterBoot(d["event_id"].to_numpy())
    out = {"n": len(d), "n_markets": d["market_id"].nunique(), "n_events": boot.n_clusters,
           "mean_price": float(p.mean()), "outcome_rate": float(y.mean())}
    for name, v in [("brier", M.brier_i(p, y)), ("logloss", M.logloss_i(p, y))]:
        r = boot.mean_ci(v)
        out.update({name: r["est"], f"{name}_lo": r["lo"], f"{name}_hi": r["hi"]})
    r = boot.stat_ci(lambda w: M.ece(p, y, w=w), n_boot=SLOPE_BOOT)
    out.update({"ece": r["est"], "ece_lo": r["lo"], "ece_hi": r["hi"]})
    a = boot.stat_ci(lambda w: M.calib_fit(p, y, w)[0], n_boot=SLOPE_BOOT)
    b = boot.stat_ci(lambda w: M.calib_fit(p, y, w)[1], n_boot=SLOPE_BOOT)
    out.update({"intercept": a["est"], "intercept_lo": a["lo"], "intercept_hi": a["hi"],
                "slope": b["est"], "slope_lo": b["lo"], "slope_hi": b["hi"]})
    return out


def curve(d: pd.DataFrame) -> list[dict]:
    p, y = d["p_last"].to_numpy(), d["y"].to_numpy()
    boot = M.ClusterBoot(d["event_id"].to_numpy(), n_boot=500)
    b = np.clip(np.digitize(p, BINS[1:-1]), 0, len(BINS) - 2)
    rows = []
    for k in range(len(BINS) - 1):
        m = b == k
        if m.sum() < 30:
            continue
        r = boot.mean_ci(y, m)
        rows.append({"bin_lo": float(BINS[k]), "bin_hi": float(BINS[k + 1]), "n": int(m.sum()),
                     "mean_price": float(p[m].mean()), "outcome_rate": r["est"],
                     "lo": r["lo"], "hi": r["hi"]})
    return rows


def main() -> None:
    df = load_frame()
    df = df[df["category"] != "unlabelled"].copy()
    summ, curves = [], []
    cats = ["all"] + sorted(df["category"].astype(str).unique())
    for cat in cats:
        dc = df if cat == "all" else df[df["category"] == cat]
        for hz in ["all"] + list(C.HORIZONS):
            d = dc if hz == "all" else dc[dc["horizon"] == hz]
            if len(d) < MIN_CELL:
                continue
            summ.append({"category": cat, "horizon": hz, **cell_summary(d)})
            for r in curve(d):
                curves.append({"category": cat, "horizon": hz, **r})
        print(cat, "done", flush=True)
    pd.DataFrame(summ).to_csv(C.OUTPUTS / "calibration_summary.csv", index=False)
    pd.DataFrame(curves).to_csv(C.OUTPUTS / "calibration_curves.csv", index=False)

    # favourite-longshot, folded: each snapshot once, from the favourite's side
    fav_p = np.maximum(df["p_last"], 1 - df["p_last"]).to_numpy()
    fav_won = np.where(df["p_last"] >= 0.5, df["y"], 1 - df["y"]).astype(float)
    fb = np.array([.5, .6, .7, .8, .9, .95, .99, 1.0])
    rows = []
    for hz in ["all"] + list(C.HORIZONS):
        m_h = np.ones(len(df), bool) if hz == "all" else (df["horizon"] == hz).to_numpy()
        boot = M.ClusterBoot(df["event_id"].to_numpy()[m_h], n_boot=500)
        fp, fw = fav_p[m_h], fav_won[m_h]
        k = np.clip(np.digitize(fp, fb[1:-1]), 0, len(fb) - 2)
        for j in range(len(fb) - 1):
            m = k == j
            if m.sum() < 30:
                continue
            r = boot.mean_ci(fw - fp, m)
            rows.append({"horizon": hz, "fav_lo": float(fb[j]), "fav_hi": float(fb[j + 1]),
                         "n": int(m.sum()), "mean_fav_price": float(fp[m].mean()),
                         "fav_win_rate": float(fw[m].mean()),
                         "edge": r["est"], "edge_lo": r["lo"], "edge_hi": r["hi"]})
    pd.DataFrame(rows).to_csv(C.OUTPUTS / "favourite_longshot.csv", index=False)

    # by the LLM's resolution-type attribute: scheduled event vs open-ended deadline
    by_res = [{"resolution_type": k, **cell_summary(d)}
              for k, d in df.groupby(df["resolution_type"].astype(str)) if len(d) >= MIN_CELL]
    pd.DataFrame(by_res).to_csv(C.OUTPUTS / "calibration_by_resolution_type.csv", index=False)

    counts = {
        "snapshots": int(len(df)), "markets": int(df["market_id"].nunique()),
        "events": int(df["event_id"].nunique()),
        "by_horizon": df.groupby("horizon", observed=True).size().to_dict(),
        "by_split": df.groupby("split").size().to_dict(),
        "first_snapshot": pd.to_datetime(df["snap_ts"].min(), unit="s").date().isoformat(),
        "last_close": pd.to_datetime(df["close_ts"].max(), unit="s").date().isoformat(),
    }
    (C.OUTPUTS / "sample_counts.json").write_text(json.dumps(counts, indent=2))
    print(pd.DataFrame(summ).query("horizon == 'all'")[
        ["category", "n", "n_events", "brier", "ece", "slope", "slope_lo", "slope_hi", "intercept"]
    ].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
