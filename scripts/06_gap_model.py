"""Stage 6: is the gap between price and outcome predictable?

Target: the outcome (0/1) of the reference side.
Baselines:  (i) the raw price; (ii) the price recalibrated by topic x horizon,
            fitted on training data only.
Challengers: a logistic regression and LightGBM on logit(price) plus features
            known at the snapshot. LightGBM starts from the price (the price's
            logit is its initial score) and learns corrections only.

Protocol: tune on the validation fold (inside the training period), refit on
all pre-split data, score once on the test period. Differences between models
carry event-clustered bootstrap intervals.

Outputs: outputs/gap_model_test.json, gap_model_tuning.csv, gap_model_shap.csv,
         gap_trading_rule.json; data/work/gap_predictions.parquet,
         data/work/recal_vintages.parquet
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
from pmskill.features import CAT_COLS, FEATURES, load_frame  # noqa: E402
from pmskill.gapmodel import (MIN_RECAL, apply_recal, compare, fit_logit, fit_recal,  # noqa: E402
                              lgb_fit, lgb_pred, pred_logit, trading_rule, tune_lgb)


def main() -> None:
    df = load_frame()
    df = df[df["category"].astype(str) != "unlabelled"].reset_index(drop=True)
    for c in CAT_COLS:
        df[c] = df[c].cat.remove_unused_categories()
    tr, va, te = (df[df["split"] == s].copy() for s in ["train", "val", "test"])
    pre = pd.concat([tr, va])
    print({s: len(x) for s, x in [("train", tr), ("val", va), ("test", te)]},
          "purged", int((df["split"] == "purged").sum()), flush=True)

    # --- tune on the validation fold
    tune_tbl, params, best_iter = tune_lgb(tr, va)
    tune_tbl.to_csv(C.OUTPUTS / "gap_model_tuning.csv", index=False)
    c_tbl = []
    for c_reg in [0.01, 0.1, 1.0]:
        m, ref, cols = fit_logit(tr, c_reg)
        c_tbl.append((float(M.logloss_i(pred_logit(m, ref, cols, va), va["y"]).mean()), c_reg))
    c_best = min(c_tbl)[1]
    recal_tr = fit_recal(tr)
    b_tr = lgb_fit(tr, params, best_iter)
    val_preds = {"price": va["p_last"].to_numpy(), "recal": apply_recal(recal_tr, va),
                 "logit": pred_logit(*fit_logit(tr, c_best), va), "lgbm": lgb_pred(b_tr, va)}
    val_res = compare(va, val_preds)

    # --- refit on all pre-split data, score the test period once
    rounds = max(1, int(round(best_iter * len(pre) / len(tr))))
    booster = lgb_fit(pre, params, rounds)
    recal = fit_recal(pre)
    lg = fit_logit(pre, c_best)
    preds = {"price": te["p_last"].to_numpy(), "recal": apply_recal(recal, te),
             "logit": pred_logit(*lg, te), "lgbm": lgb_pred(booster, te)}
    res = {
        "split": C.SPLIT, "val_start": C.VAL_START,
        "rows": {"train": len(tr), "val": len(va), "test": len(te),
                 "purged": int((df["split"] == "purged").sum())},
        "lgbm_params": {**params, "rounds": rounds, "best_iter_val": best_iter},
        "logit_C": c_best,
        "validation": val_res,
        "test": {"all": compare(te, preds)},
    }
    for hz in C.HORIZONS:
        res["test"][f"horizon={hz}"] = compare(te, preds, (te["horizon"] == hz).to_numpy())
    for cat in sorted(te["category"].astype(str).unique()):
        m = (te["category"].astype(str) == cat).to_numpy()
        if m.sum() >= 300:
            res["test"][f"category={cat}"] = compare(te, preds, m)
    # calibration of each model on test
    res["test_calibration"] = {k: dict(zip(["intercept", "slope"], M.calib_fit(p, te["y"]))) | {"ece": M.ece(p, te["y"])}
                               for k, p in preds.items()}
    (C.OUTPUTS / "gap_model_test.json").write_text(json.dumps(res, indent=2, default=float))

    # --- TreeSHAP attributions on the test period
    contrib = booster.predict(te[FEATURES], pred_contrib=True)[:, :-1]
    shap = pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(contrib).mean(axis=0)})
    shap.sort_values("mean_abs_shap", ascending=False).to_csv(C.OUTPUTS / "gap_model_shap.csv", index=False)

    # --- sanity check: a simple trading rule, threshold chosen on validation
    rule = {"note": "buy the side LightGBM calls underpriced by more than delta, hold to resolution; "
                    "fee-bearing markets and prices outside 2-98c excluded; gross of fees. "
                    "'last' enters at the last print (not executable when that print is unrepresentative); "
                    "'worst_recent' enters at the worst of last print, 24h average and last same-side taker "
                    "price. The second entry rule was added after the first one's test result was seen.",
            "by_entry": {}}
    pv = lgb_pred(b_tr, va)
    boot = M.ClusterBoot(te["event_id"].to_numpy())
    for entry in ["last", "worst_recent"]:
        rule["by_entry"][entry] = {}
        for cost in [0.0, 0.01, 0.02]:
            cands = []
            for dl in [0.02, 0.03, 0.05, 0.08]:
                rv, bv = trading_rule(va, pv, dl, cost, entry)
                if bv.sum() >= 200:
                    cands.append((float(np.nanmean(rv)), dl))
            best = max(cands)
            ret, bet = trading_rule(te, preds["lgbm"], best[1], cost, entry)
            rule["by_entry"][entry][f"{cost:.2f}"] = {
                "delta": best[1], "val_mean_return": best[0], "test_bets": int(bet.sum()),
                "test_mean_return": boot.mean_ci(np.nan_to_num(ret), bet),
                "test_median_entry_price": float(np.nanmedian(np.where(bet, np.minimum(te["p_last"], 1 - te["p_last"]), np.nan)))}
    (C.OUTPUTS / "gap_trading_rule.json").write_text(json.dumps(rule, indent=2, default=float))

    # --- post-hoc diagnostics (NOT pre-registered; run after the primary test result was seen)
    micro = ["mid_gap", "vwap_gap", "spread_proxy"]
    feats_nm = [f for f in FEATURES if f not in micro]
    b_nm = lgb_fit(pre, params, rounds, features=feats_nm)
    boot_all = M.ClusterBoot(te["event_id"].to_numpy())
    y_te = te["y"].to_numpy()
    def diff(pa, pb):
        return {k: boot_all.mean_ci(f(pa, y_te) - f(pb, y_te)) for k, f in [("brier", M.brier_i), ("logloss", M.logloss_i)]}
    vw = te["vwap_24h"].fillna(te["p_last"]).clip(0.001, 0.999).to_numpy()
    res["post_hoc"] = {
        "note": "diagnostics added after the primary result; they explain it and change no conclusion",
        "lgbm_without_microstructure_features_minus_price": diff(lgb_pred(b_nm, te, feats_nm), preds["price"]),
        "vwap24h_as_forecast_minus_price": diff(vw, preds["price"]),
        "blend_half_last_half_vwap_minus_price": diff((vw + preds["price"]) / 2, preds["price"]),
        "lgbm_minus_blend": diff(preds["lgbm"], (vw + preds["price"]) / 2),
        # what the interval would be if snapshots were (wrongly) treated as independent
        "lgbm_minus_price_if_rows_were_independent": {
            k: M.ClusterBoot(np.arange(len(te))).mean_ci(f(preds["lgbm"], y_te) - f(preds["price"], y_te))
            for k, f in [("brier", M.brier_i), ("logloss", M.logloss_i)]},
    }
    # how far the final model moves the price on the test period (descriptive, for the methods text)
    move = np.abs(np.asarray(preds["lgbm"], dtype=float) - np.asarray(preds["price"], dtype=float))
    res["model_adjustment"] = {
        "n": int(len(move)), "median_abs": float(np.median(move)), "mean_abs": float(move.mean()),
        "p90_abs": float(np.quantile(move, 0.9)), "share_within_1pt": float((move < 0.01).mean()),
        "share_within_2pt": float((move < 0.02).mean()), "share_over_5pt": float((move > 0.05).mean()),
    }
    (C.OUTPUTS / "gap_model_test.json").write_text(json.dumps(res, indent=2, default=float))

    # --- predictions for the capstone; recalibration vintages for Part 2
    out = df[["market_id", "horizon", "event_id", "snap_ts", "close_ts", "split", "y", "p_last"]].copy()
    out["p_lgbm_final"] = lgb_pred(booster, df)      # in-sample for pre-split rows; test rows are out of sample
    out.to_parquet(C.WORK / "gap_predictions.parquet", index=False)

    vint = []
    for q in pd.date_range("2023-07-01", C.CENSUS_END, freq="MS", tz="UTC"):
        past = df[df["close_ts"] < q.timestamp()]
        if len(past) < MIN_RECAL or past["y"].nunique() < 2:
            continue
        a0, b0 = M.calib_fit(past["p_last"], past["y"])
        for cat in df["category"].cat.categories:
            dc = past[past["category"] == cat]
            a, b = M.calib_fit(dc["p_last"], dc["y"]) if len(dc) >= MIN_RECAL and dc["y"].nunique() == 2 else (a0, b0)
            if not np.isfinite(a + b):
                a, b = a0, b0
            vint.append({"vintage_ts": int(q.timestamp()), "category": cat, "a": a, "b": b, "n": len(dc)})
    pd.DataFrame(vint).to_parquet(C.WORK / "recal_vintages.parquet", index=False)

    t = res["test"]["all"]
    print("TEST", {k: round(v["brier"]["est"], 5) for k, v in t["models"].items()})
    for k, v in t["diffs"].items():
        print(f"  {k}: brier {v['brier']['est']:+.5f} [{v['brier']['lo']:+.5f}, {v['brier']['hi']:+.5f}]"
              f"  logloss {v['logloss']['est']:+.5f} [{v['logloss']['lo']:+.5f}, {v['logloss']['hi']:+.5f}]")


if __name__ == "__main__":
    main()
