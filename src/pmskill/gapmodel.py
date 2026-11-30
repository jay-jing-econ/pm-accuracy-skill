"""Part 1 models: baselines, logistic challenger, LightGBM challenger, evaluation.

Shared by scripts/06_gap_model.py and scripts/12_capstone.py.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import config as C
from . import metrics as M
from .features import CAT_COLS, FEATURES, NUM_COLS
from .lgb import LGB_BASE, get as get_lgb

lgb = get_lgb()
MIN_RECAL = 500


# ---------------------------------------------------------------- baselines
def fit_recal(d: pd.DataFrame) -> dict:
    """Logistic recalibration per topic x horizon, pooled by horizon when thin."""
    fits = {}
    for hz, dh in d.groupby("horizon", observed=True):
        fits[("__all__", hz)] = M.calib_fit(dh["p_last"], dh["y"])
        for cat, dc in dh.groupby("category", observed=True):
            if len(dc) >= MIN_RECAL and dc["y"].nunique() == 2:
                fits[(cat, hz)] = M.calib_fit(dc["p_last"], dc["y"])
    return fits


def apply_recal(fits: dict, d: pd.DataFrame) -> np.ndarray:
    x = d["x_logit"].to_numpy()
    out = np.empty(len(d))
    keys = list(zip(d["category"].astype(str), d["horizon"].astype(str)))
    for i, k in enumerate(keys):
        a, b = fits.get(k, fits[("__all__", k[1])])
        out[i] = a + b * x[i]
    return M.expit(out)


# ---------------------------------------------------------------- logistic
def design(d: pd.DataFrame, ref: dict | None = None):
    """Design matrix for the logistic challenger; `ref` holds training statistics."""
    num = d[NUM_COLS].astype(float)
    if ref is None:
        med = num.median()
        cats = {c: sorted(d[c].astype(str).unique()) for c in CAT_COLS}
    else:
        med, cats = ref["med"], ref["cats"]
    miss = num.isna().astype(float).add_suffix("__missing")
    num = num.fillna(med)
    if ref is None:
        mu, sd = num.mean(), num.std().replace(0, 1)
    else:
        mu, sd = ref["mu"], ref["sd"]
    num = (num - mu) / sd
    parts = [num, miss]
    for c in CAT_COLS:
        for v in cats[c][1:]:
            parts.append(pd.DataFrame({f"{c}={v}": (d[c].astype(str) == v).astype(float)}, index=d.index))
    for v in cats["category"][1:]:
        parts.append(pd.DataFrame(
            {f"x_logit*category={v}": (d["category"].astype(str) == v).astype(float) * d["x_logit"]},
            index=d.index))
    X = pd.concat(parts, axis=1)
    return X, {"med": med, "cats": cats, "mu": mu, "sd": sd}


def fit_logit(dtr: pd.DataFrame, c_reg: float):
    from sklearn.linear_model import LogisticRegression

    X, ref = design(dtr)
    m = LogisticRegression(C=c_reg, max_iter=2000)
    m.fit(X.to_numpy(), dtr["y"].to_numpy())
    return m, ref, list(X.columns)


def pred_logit(model, ref, cols, d):
    X, _ = design(d, ref)
    return model.predict_proba(X[cols].to_numpy())[:, 1]


# ---------------------------------------------------------------- lightgbm
def lgb_fit(dtr, params, rounds, dva=None, features=FEATURES):
    tr = lgb.Dataset(dtr[features], dtr["y"], init_score=dtr["x_logit"], free_raw_data=False)
    cb = [lgb.log_evaluation(0)]
    valid = []
    if dva is not None:
        valid = [lgb.Dataset(dva[features], dva["y"], init_score=dva["x_logit"], reference=tr)]
        cb.append(lgb.early_stopping(100, verbose=False))
    return lgb.train({**LGB_BASE, **params, "seed": C.SEED}, tr, num_boost_round=rounds,
                     valid_sets=valid, callbacks=cb)


def lgb_pred(b, d, features=FEATURES):
    return M.expit(d["x_logit"].to_numpy() + b.predict(d[features], raw_score=True))


GRID = [dict(num_leaves=nl, min_data_in_leaf=md, lambda_l2=l2)
        for nl, md, l2 in itertools.product([7, 15, 31], [100, 400], [1.0, 20.0])]


def tune_lgb(tr, va, features=FEATURES):
    rows = []
    for g in GRID:
        b = lgb_fit(tr, g, 3000, va, features)
        p = lgb_pred(b, va, features)
        rows.append({**g, "best_iter": b.best_iteration,
                     "val_logloss": float(M.logloss_i(p, va["y"]).mean()),
                     "val_brier": float(M.brier_i(p, va["y"]).mean())})
    t = pd.DataFrame(rows).sort_values("val_logloss").reset_index(drop=True)
    best = t.iloc[0]
    params = {k: (int(best[k]) if k != "lambda_l2" else float(best[k])) for k in ["num_leaves", "min_data_in_leaf", "lambda_l2"]}
    return t, params, int(best["best_iter"])


# ---------------------------------------------------------------- evaluation
def compare(te: pd.DataFrame, preds: dict[str, np.ndarray], mask=None) -> dict:
    d = te if mask is None else te[mask]
    if len(d) == 0:
        return {}
    boot = M.ClusterBoot(d["event_id"].to_numpy())
    y = d["y"].to_numpy()
    out = {"n": int(len(d)), "n_markets": int(d["market_id"].nunique()), "n_events": boot.n_clusters,
           "models": {}, "diffs": {}}
    per = {}
    for name, p in preds.items():
        p = p if mask is None else p[mask]
        per[name] = {"brier": M.brier_i(p, y), "logloss": M.logloss_i(p, y)}
        out["models"][name] = {k: boot.mean_ci(v) for k, v in per[name].items()}
    for a, b in [("lgbm", "price"), ("lgbm", "recal"), ("logit", "price"), ("logit", "recal"), ("recal", "price")]:
        if a in per and b in per:
            out["diffs"][f"{a}_minus_{b}"] = {k: boot.mean_ci(per[a][k] - per[b][k]) for k in ["brier", "logloss"]}
    return out


def trading_rule(d, q, delta, cost, entry="worst_recent"):
    """Buy the side the model says is underpriced by more than delta; hold to resolution.

    entry="last": pay the last trade price plus `cost` per share.
    entry="worst_recent": pay the worst of the last trade, the 24h average price and the
    last price a taker paid on that side, plus `cost` - a price someone could plausibly
    have got, which matters because the model disagrees most with unrepresentative prints.
    """
    p, y = d["p_last"].to_numpy(), d["y"].to_numpy()
    ok = (d["has_fee"].to_numpy() == 0) & (p > 0.02) & (p < 0.98)
    buy_yes = ok & (q - p > delta)
    buy_no = ok & (p - q > delta)
    if entry == "last":
        ask, bid = p, p
    else:
        vw = d["vwap_24h"].fillna(d["p_last"]).to_numpy()
        ask = np.fmax(np.fmax(p, vw), d["last_buy_p"].fillna(d["p_last"]).to_numpy())
        bid = np.fmin(np.fmin(p, vw), d["last_sell_p"].fillna(d["p_last"]).to_numpy())
    stake = np.where(buy_yes, ask + cost, np.where(buy_no, 1 - bid + cost, np.nan))
    payoff = np.where(buy_yes, y, np.where(buy_no, 1 - y, np.nan))
    ret = (payoff - stake) / stake
    return ret, buy_yes | buy_no
