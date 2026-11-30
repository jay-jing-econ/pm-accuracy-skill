"""Stage 12 (capstone): does knowing *who* is trading improve the price forecast?

For every snapshot, wallets holding a position are split by their Part 2
score (computed from their first 10 trades). A wallet counts only if its
scoring cutoff precedes the snapshot. Added features:

  net position of high-score wallets / open interest      (two score models)
  net position of low-score wallets / open interest
  share of open interest held by high-score wallets
  score-weighted tilt of all scored holders

The same LightGBM protocol as Stage 6 is run with and without these features
and the two are compared on the test period, paired, with event-clustered
intervals.

Scores for training-period wallets are out-of-fold; the scoring models were
fitted on pre-split labels only, so no test-period outcome enters a feature.

Outputs: outputs/capstone.json, outputs/capstone_shap.csv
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
from pmskill.gapmodel import lgb_fit, lgb_pred, tune_lgb  # noqa: E402

LABELS = ["top_quintile", "profitable"]


def who_features(con) -> pd.DataFrame:
    parts = []
    for lab in LABELS:
        parts.append(con.sql(f"""
            select w.market_id, w.horizon,
                   sum(w.net_yes_sh) filter (s.score >= s.hi_thr) / nullif(sum(abs(w.net_yes_sh)) / 2, 0) as hi_net_{lab},
                   sum(w.net_yes_sh) filter (s.score <= s.lo_thr) / nullif(sum(abs(w.net_yes_sh)) / 2, 0) as lo_net_{lab},
                   sum(abs(w.net_yes_sh)) filter (s.score >= s.hi_thr) / nullif(sum(abs(w.net_yes_sh)), 0) as hi_oi_share_{lab},
                   sum((s.score - s.hi_thr) * w.net_yes_sh) / nullif(sum(abs(w.net_yes_sh)), 0) as tilt_{lab},
                   count(*) filter (s.score >= s.hi_thr) as n_hi_{lab},
                   max(s.cutoff) as who_max_cutoff_{lab}
            from '{C.WORK}/snap_wallet.parquet' w
            join '{C.WORK}/snapshots.parquet' x using (market_id, horizon)
            join '{C.WORK}/wallet_scores_{lab}.parquet' s
              on s.wallet_id = w.wallet_id and s.cutoff < x.snap_ts
            group by 1, 2
        """).df())
    return parts[0].merge(parts[1], on=["market_id", "horizon"], how="outer")


def main() -> None:
    con = C.duck()
    df = load_frame()
    df = df[df["category"].astype(str) != "unlabelled"].reset_index(drop=True)
    for c in CAT_COLS:
        df[c] = df[c].cat.remove_unused_categories()
    who = who_features(con)
    hz_dtype = df["horizon"].dtype
    df["horizon"] = df["horizon"].astype(str)
    df = df.merge(who, on=["market_id", "horizon"], how="left")
    df["horizon"] = df["horizon"].astype(hz_dtype)
    df = df.sort_values(["market_id", "h_sec"]).reset_index(drop=True)
    new = [c for c in who.columns if c.split("_")[0] in ("hi", "lo", "tilt", "n")]
    for c in new:
        if c.startswith(("hi_net", "lo_net", "hi_oi", "n_hi")):
            df[c] = df[c].fillna(0.0)
        df[c] = df[c].astype(float).round(8)
    cutoff_cols = [c for c in who.columns if c.startswith("who_max_cutoff")]
    leak = int(sum((df[c] >= df["snap_ts"]).sum() for c in cutoff_cols))
    tr, va, te = (df[df["split"] == s].copy() for s in ["train", "val", "test"])
    pre = pd.concat([tr, va])
    feats_who = FEATURES + new

    out = {"new_features": new, "rows": {"train": len(tr), "val": len(va), "test": len(te)},
           "wallet_scores_used_after_their_cutoff_violations": leak,
           "test_coverage": {"snapshots_with_a_high_score_holder": float((te[f"n_hi_{LABELS[0]}"] > 0).mean()),
                             "mean_share_of_open_interest_high_score": float(te[f"hi_oi_share_{LABELS[0]}"].mean())}}
    preds = {"price": te["p_last"].to_numpy()}
    for name, feats in [("lgbm_base", FEATURES), ("lgbm_who", feats_who)]:
        _, params, best_iter = tune_lgb(tr, va, feats)
        rounds = max(1, int(round(best_iter * len(pre) / len(tr))))
        b = lgb_fit(pre, params, rounds, features=feats)
        preds[name] = lgb_pred(b, te, feats)
        out[f"{name}_params"] = {**params, "rounds": rounds}
        if name == "lgbm_who":
            contrib = b.predict(te[feats], pred_contrib=True)[:, :-1]
            shap = pd.DataFrame({"feature": feats, "mean_abs_shap": np.abs(contrib).mean(axis=0)})
            shap = shap.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
            shap["rank"] = shap.index + 1
            shap["is_who_feature"] = shap["feature"].isin(new)
            shap.to_csv(C.OUTPUTS / "capstone_shap.csv", index=False)

    def block(mask=None):
        d = te if mask is None else te[mask]
        boot = M.ClusterBoot(d["event_id"].to_numpy())
        y = d["y"].to_numpy()
        pp = {k: (v if mask is None else v[mask]) for k, v in preds.items()}
        r = {"n": int(len(d)), "n_events": boot.n_clusters,
             "models": {k: {"brier": boot.mean_ci(M.brier_i(v, y)), "logloss": boot.mean_ci(M.logloss_i(v, y))}
                        for k, v in pp.items()}}
        for a, b_ in [("lgbm_who", "lgbm_base"), ("lgbm_who", "price"), ("lgbm_base", "price")]:
            r[f"{a}_minus_{b_}"] = {"brier": boot.mean_ci(M.brier_i(pp[a], y) - M.brier_i(pp[b_], y)),
                                    "logloss": boot.mean_ci(M.logloss_i(pp[a], y) - M.logloss_i(pp[b_], y))}
        return r

    out["test"] = {"all": block()}
    for hz in C.HORIZONS:
        out["test"][f"horizon={hz}"] = block((te["horizon"] == hz).to_numpy())
    out["test"]["snapshots_with_a_high_score_holder"] = block((te[f"n_hi_{LABELS[0]}"] > 0).to_numpy())

    # a model-free look: does the high-score net position line up with the outcome beyond the price?
    resid = te["y"].to_numpy() - te["p_last"].to_numpy()
    for lab in LABELS:
        x = te[f"hi_net_{lab}"].to_numpy()
        m = te[f"n_hi_{lab}"].to_numpy() > 0
        boot = M.ClusterBoot(te["event_id"].to_numpy()[m])
        long_, short_ = x[m] > 0.02, x[m] < -0.02
        out[f"direct_{lab}"] = {
            "n_with_high_score_holder": int(m.sum()),
            "outcome_minus_price_when_high_score_net_long": boot.mean_ci(resid[m], long_),
            "outcome_minus_price_when_high_score_net_short": boot.mean_ci(resid[m], short_)}
    (C.OUTPUTS / "capstone.json").write_text(json.dumps(out, indent=2, default=float))
    a = out["test"]["all"]
    for k in ["lgbm_who_minus_lgbm_base", "lgbm_who_minus_price", "lgbm_base_minus_price"]:
        v = a[k]
        print(f"{k}: brier {v['brier']['est']:+.5f} [{v['brier']['lo']:+.5f}, {v['brier']['hi']:+.5f}] "
              f"logloss {v['logloss']['est']:+.5f} [{v['logloss']['lo']:+.5f}, {v['logloss']['hi']:+.5f}]")
    print(json.dumps({k: out[k] for k in out if k.startswith("direct") or k == "test_coverage"}, indent=1, default=float))
    print(pd.read_csv(C.OUTPUTS / "capstone_shap.csv").query("is_who_feature").to_string(index=False))


if __name__ == "__main__":
    main()
