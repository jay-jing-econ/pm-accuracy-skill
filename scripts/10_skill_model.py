"""Stage 10: predict later trading skill from a wallet's first K trades.

Label (main): later return in the top quintile, where the quintile threshold is
the 80th percentile among *training* wallets. Secondary: later return > 0.
Models: base rate, a one-feature heuristic (return on the first K trades,
marked at the cutoff), logistic regression, LightGBM.

Training wallets first traded before the split and are labelled only with
markets resolved before it; test wallets first traded on or after the split.
Tuning uses the latest 20% of training wallets (by first-trade time).

Outputs: outputs/skill_model.json, skill_model_deciles_{label}.csv, skill_model_shap_{label}.csv,
         skill_exclusions.json; data/work/wallet_scores_{label}.parquet
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmskill import config as C  # noqa: E402
from pmskill import metrics as M  # noqa: E402
from pmskill.labeling import CATEGORIES  # noqa: E402
from pmskill.lgb import LGB_BASE, get as get_lgb  # noqa: E402

lgb = get_lgb()
N_BOOT = 500
FEATS = [
    "early_roi", "early_pnl_slog", "n_markets", "n_events", "n_categories", "log_stake_mean",
    "log_stake_max", "stake_cv", "rel_size_med", "side_price_mean", "longshot_share",
    "favourite_share", "log_hours_to_end_med", "short_horizon_share", "log_mkt_age_med",
    "maker_share", "fills_per_trade", "log_span_hours", "log_gap_med", "exit_share",
    "two_sided_mkt_share", "momentum", "paid_vs_prev", "markout_1h", "mispricing_edge",
    "scheduled_share", "numeric_share", "us_share", "fee_market_share",
    "resolved_by_cutoff_share", "win_share_resolved",
] + [f"share_{c}" for c in CATEGORIES]
GRID = [dict(num_leaves=nl, min_data_in_leaf=200, lambda_l2=l2) for nl in (15, 31) for l2 in (1.0, 20.0)]


def load(K: int) -> pd.DataFrame:
    d = pd.read_parquet(C.WORK / f"skill_frame_K{K}.parquet").sort_values("wallet_id").reset_index(drop=True)
    d["early_pnl_slog"] = np.sign(d["early_pnl"]) * np.log1p(np.abs(d["early_pnl"]))
    d["early_roi"] = d["early_roi"].clip(-1, 20)
    for c in FEATS:
        # parallel aggregation can differ in the last float bits between runs; rounding
        # makes ties exact so LightGBM builds the same histogram bins every time
        d[c] = d[c].astype(float).round(8)
    return d


def lgb_fit(dtr, ycol, params, rounds, dva=None):
    tr = lgb.Dataset(dtr[FEATS], dtr[ycol])
    cb, valid = [lgb.log_evaluation(0)], []
    if dva is not None:
        valid = [lgb.Dataset(dva[FEATS], dva[ycol], reference=tr)]
        cb.append(lgb.early_stopping(100, verbose=False))
    return lgb.train({**LGB_BASE, **params, "seed": C.SEED}, tr, num_boost_round=rounds,
                     valid_sets=valid, callbacks=cb)


def tune(tr, va, ycol):
    best = None
    for g in GRID:
        b = lgb_fit(tr, ycol, g, 3000, va)
        ll = float(M.logloss_i(b.predict(va[FEATS]), va[ycol]).mean())
        if best is None or ll < best[0]:
            best = (ll, g, b.best_iteration)
    return best[1], best[2]


class Logit:
    def __init__(self, cols, c_reg=0.1):
        self.cols, self.c = cols, c_reg

    def _x(self, d):
        x = d[self.cols].astype(float)
        miss = x.isna().astype(float).add_suffix("__na")
        x = ((x.fillna(self.med) - self.mu) / self.sd).clip(-8, 8)
        return pd.concat([x, miss[self.na_cols]], axis=1).to_numpy()

    def fit(self, d, ycol):
        x = d[self.cols].astype(float)
        self.med = x.median()
        self.mu, self.sd = x.fillna(self.med).mean(), x.fillna(self.med).std().replace(0, 1)
        self.na_cols = [f"{c}__na" for c in self.cols if x[c].isna().mean() > 0.005]
        self.m = LogisticRegression(C=self.c, max_iter=3000).fit(self._x(d), d[ycol])
        return self

    def predict(self, d):
        return self.m.predict_proba(self._x(d))[:, 1]


def boot_ci(fn, n, rng, n_boot=N_BOOT):
    reps = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        try:
            reps.append(fn(i))
        except ValueError:
            pass
    return [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]


def top_decile_stats(te, s, idx=None):
    d = te if idx is None else te.iloc[idx]
    s = s if idx is None else s[idx]
    top = s >= np.quantile(s, 0.9)
    def pooled(m):
        return float(d["pnl_later"].to_numpy()[m].sum() / d["stake_later"].to_numpy()[m].sum())
    r = d["roi_later"].to_numpy()
    return {"pooled_roi_top": pooled(top), "pooled_roi_rest": pooled(~top),
            "median_roi_top": float(np.median(r[top])), "median_roi_rest": float(np.median(r[~top])),
            "share_profitable_top": float((r[top] > 0).mean()), "share_profitable_rest": float((r[~top] > 0).mean())}


def evaluate(te, y, scores: dict, rng, ref="lgbm", base="heuristic") -> dict:
    y = np.asarray(y)
    n = len(y)
    out = {"n_wallets": int(n), "base_rate": float(y.mean()), "models": {}}
    for name, s in scores.items():
        prec = lambda i=None, s=s: float(  # noqa: E731
            (y if i is None else y[i])[(s if i is None else s[i]) >= np.quantile(s if i is None else s[i], 0.9)].mean())
        m = {"roc_auc": float(roc_auc_score(y, s)),
             "roc_auc_ci": boot_ci(lambda i, s=s: roc_auc_score(y[i], s[i]), n, rng),
             "pr_auc": float(average_precision_score(y, s)),
             "pr_auc_ci": boot_ci(lambda i, s=s: average_precision_score(y[i], s[i]), n, rng, 200),
             "precision_top_decile": prec(), "precision_top_decile_ci": boot_ci(prec, n, rng),
             "lift_top_decile": prec() / float(y.mean())}
        if name != "heuristic_raw":
            a, b = M.calib_fit(np.clip(s, 1e-4, 1 - 1e-4), y)
            m.update({"calib_intercept": a, "calib_slope": b, "ece": M.ece(s, y),
                      "brier": float(M.brier_i(s, y).mean())})
        st = top_decile_stats(te, s)
        m["later_return"] = st
        m["later_return_ci"] = {
            "median_roi_top_minus_rest": boot_ci(
                lambda i, s=s: (lambda q: q["median_roi_top"] - q["median_roi_rest"])(top_decile_stats(te, s, i)), n, rng, 200),
            "share_profitable_top_minus_rest": boot_ci(
                lambda i, s=s: (lambda q: q["share_profitable_top"] - q["share_profitable_rest"])(top_decile_stats(te, s, i)), n, rng, 200)}
        out["models"][name] = m
    if ref in scores and base in scores:
        d = lambda i: roc_auc_score(y[i], scores[ref][i]) - roc_auc_score(y[i], scores[base][i])  # noqa: E731
        out[f"auc_{ref}_minus_{base}"] = {"est": float(d(np.arange(n))), "ci": boot_ci(d, n, rng)}
    return out


def run(K: int, rng, main: bool) -> dict:
    d = load(K)
    counts = {"wallets_with_K_trades_and_20_resolved_ever": d.groupby("cohort").size().to_dict(),
              "eligible_20_later_markets": d[d["n_later"] >= C.SKILL_MIN_LATER_MARKETS].groupby("cohort").size().to_dict()}
    e = d[d["n_later"] >= C.SKILL_MIN_LATER_MARKETS].copy()
    tr_all = e[e["cohort"] == "train"].sort_values(["first_ts", "wallet_id"]).reset_index(drop=True)
    te = e[e["cohort"] == "test"].reset_index(drop=True)
    thr = float(tr_all["roi_later"].quantile(0.8))
    res = {"K": K, "counts": counts, "top_quintile_threshold_roi": thr}
    cut = int(len(tr_all) * 0.8)
    tr, va = tr_all.iloc[:cut], tr_all.iloc[cut:]
    for label, ycol in [("top_quintile", "y_top"), ("profitable", "y_prof")]:
        if not main and label == "profitable":
            continue
        for x in (tr_all, te):
            x["y_top"] = (x["roi_later"] >= thr).astype(int)
            x["y_prof"] = (x["roi_later"] > 0).astype(int)
        tr, va = tr_all.iloc[:cut], tr_all.iloc[cut:]
        params, best_iter = tune(tr, va, ycol)
        rounds = max(1, int(round(best_iter * len(tr_all) / len(tr))))
        booster = lgb_fit(tr_all, ycol, params, rounds)
        c_best = min((float(M.logloss_i(Logit(FEATS, c).fit(tr, ycol).predict(va), va[ycol]).mean()), c)
                     for c in (0.01, 0.1, 1.0))[1]
        logit = Logit(FEATS, c_best).fit(tr_all, ycol)
        heur = Logit(["early_roi"], 1.0).fit(tr_all, ycol)
        scores = {"base_rate": np.full(len(te), tr_all[ycol].mean()) + rng.normal(0, 1e-9, len(te)),
                  "heuristic": heur.predict(te), "logit": logit.predict(te),
                  "lgbm": booster.predict(te[FEATS])}
        r = evaluate(te, te[ycol].to_numpy(), scores, rng)
        r["lgbm_params"] = {**params, "rounds": rounds}
        r["logit_C"] = c_best
        r["train_wallets"], r["train_base_rate"] = int(len(tr_all)), float(tr_all[ycol].mean())
        res[label] = r
        if main:
            # score deciles and TreeSHAP attributions on test wallets
            tq = te.assign(score=scores["lgbm"])
            tq["decile"] = pd.qcut(tq["score"].rank(method="first"), 10, labels=False) + 1
            dec = tq.groupby("decile").agg(
                n=("wallet_id", "size"), mean_score=("score", "mean"), share_top_quintile=("y_top", "mean"),
                share_profitable=("y_prof", "mean"), median_roi_later=("roi_later", "median"),
                pnl=("pnl_later", "sum"), stake=("stake_later", "sum")).reset_index()
            dec["pooled_roi_later"] = dec["pnl"] / dec["stake"]
            dec.drop(columns=["pnl", "stake"]).to_csv(C.OUTPUTS / f"skill_model_deciles_{label}.csv", index=False)
            contrib = booster.predict(te[FEATS], pred_contrib=True)[:, :-1]
            x = te[FEATS].to_numpy(dtype=float)
            direction = [float(np.corrcoef(np.nan_to_num(x[:, j], nan=np.nanmedian(x[:, j])), contrib[:, j])[0, 1])
                         if np.nanstd(x[:, j]) > 0 and contrib[:, j].std() > 0 else 0.0 for j in range(len(FEATS))]
            pd.DataFrame({"feature": FEATS, "mean_abs_shap": np.abs(contrib).mean(axis=0),
                          "direction": direction}).sort_values("mean_abs_shap", ascending=False).to_csv(
                C.OUTPUTS / f"skill_model_shap_{label}.csv", index=False)
        if main:
            # scores for every wallet with K trades (used by the capstone):
            # out-of-fold for training wallets, the final model for everyone else
            oof = np.zeros(len(tr_all))
            fold = np.random.default_rng(C.SEED).integers(0, 5, len(tr_all))
            for k in range(5):
                bk = lgb_fit(tr_all[fold != k], ycol, params, rounds)
                oof[fold == k] = bk.predict(tr_all.loc[fold == k, FEATS])
            rest = d[~d["wallet_id"].isin(tr_all["wallet_id"])]
            sc = pd.concat([
                pd.DataFrame({"wallet_id": tr_all["wallet_id"], "cutoff": tr_all["cutoff"], "score": oof}),
                pd.DataFrame({"wallet_id": rest["wallet_id"], "cutoff": rest["cutoff"],
                              "score": booster.predict(rest[FEATS])})])
            sc["hi_thr"], sc["lo_thr"] = float(np.quantile(oof, 0.9)), float(np.quantile(oof, 0.1))
            sc.to_parquet(C.WORK / f"wallet_scores_{label}.parquet", index=False)
        if main and label == "top_quintile":
            # stratified views: likely market makers (full-history flag, reporting only)
            mm = te["meta_mm_share"].fillna(0).to_numpy() >= 0.5
            sub = lambda m: evaluate(te[m].reset_index(drop=True), te[ycol].to_numpy()[m],  # noqa: E731
                                     {k: v[m] for k, v in scores.items() if k != "base_rate"}, rng)
            res["top_quintile_excl_market_makers"] = sub(~mm)
            if mm.sum() >= 300 and te[ycol].to_numpy()[mm].min() != te[ycol].to_numpy()[mm].max():
                res["top_quintile_market_makers_only"] = sub(mm)
            # label recomputed on fee-free markets only
            nf_tr = tr_all[tr_all["n_later_nofee"] >= C.SKILL_MIN_LATER_MARKETS]
            m = (te["n_later_nofee"] >= C.SKILL_MIN_LATER_MARKETS).to_numpy()
            y_nf = (te["roi_later_nofee"].to_numpy()[m] >= nf_tr["roi_later_nofee"].quantile(0.8)).astype(int)
            res["top_quintile_label_on_fee_free_markets"] = {
                "n_wallets": int(m.sum()), "base_rate": float(y_nf.mean()),
                "roc_auc_lgbm": float(roc_auc_score(y_nf, scores["lgbm"][m])),
                "roc_auc_heuristic": float(roc_auc_score(y_nf, scores["heuristic"][m]))}
    return res


def main() -> None:
    rng = np.random.default_rng(C.SEED)
    con = C.duck()
    tot = con.sql(f"""select count(*), sum((n_trades >= {C.SKILL_K_MAIN})::int),
                             sum((n_resolved >= {C.SKILL_MIN_LATER_MARKETS})::int)
                      from '{C.WORK}/wallet_summary.parquet'""").fetchall()[0]
    out = {"split": C.SPLIT, "min_later_markets": C.SKILL_MIN_LATER_MARKETS,
           "wallets_total": int(tot[0]), "wallets_with_10_trades": int(tot[1]),
           "wallets_with_20_resolved_markets_ever": int(tot[2]), "by_K": {}}
    for K in C.SKILL_K:
        r = run(K, rng, main=(K == C.SKILL_K_MAIN))
        out["by_K"][str(K)] = r
        t = r["top_quintile"]
        print(f"K={K}: test n={t['n_wallets']} base={t['base_rate']:.3f} " + " ".join(
            f"{k}={v['roc_auc']:.3f}" for k, v in t["models"].items()), flush=True)
    (C.OUTPUTS / "skill_model.json").write_text(json.dumps(out, indent=2, default=float))
    m = out["by_K"][str(C.SKILL_K_MAIN)]
    elig = m["counts"]["eligible_20_later_markets"]
    (C.OUTPUTS / "skill_exclusions.json").write_text(json.dumps({
        "wallets_total": out["wallets_total"], "wallets_with_10_trades": out["wallets_with_10_trades"],
        "wallets_with_20_resolved_markets_ever": out["wallets_with_20_resolved_markets_ever"],
        "eligible_train": elig.get("train", 0), "eligible_test": elig.get("test", 0),
        "share_of_all_wallets_eligible": (elig.get("train", 0) + elig.get("test", 0)) / out["wallets_total"],
    }, indent=2))


if __name__ == "__main__":
    main()
