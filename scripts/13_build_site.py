"""Stage 13: assemble docs/data/site.json and the README figures.

Reads only the small files in outputs/. Every number on the site and in the
README figures comes from here, so each one traces to a file in outputs/.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmskill import config as C  # noqa: E402
from pmskill.features import CAT_COLS, FEATURES, NUM_COLS  # noqa: E402
from pmskill.labeling import CATEGORIES, PRETTY  # noqa: E402
from pmskill.lgb import LGB_BASE  # noqa: E402

O = C.OUTPUTS
FIG = C.ROOT / "docs" / "figures"
FEATURE_LABELS = {
    "early_roi": "Return on the first 10 trades", "early_pnl_slog": "Dollar profit on the first 10 trades",
    "n_markets": "Number of markets traded", "n_events": "Number of events traded",
    "n_categories": "Number of topics traded", "log_stake_mean": "Average bet size",
    "log_stake_max": "Largest bet", "stake_cv": "Variation in bet size",
    "rel_size_med": "Bet size relative to market volume", "side_price_mean": "Average price paid (favourites vs longshots)",
    "longshot_share": "Share of bets on longshots (< 20c)", "favourite_share": "Share of bets on favourites (> 80c)",
    "log_hours_to_end_med": "Time left to resolution at entry", "short_horizon_share": "Share of bets within a day of resolution",
    "log_mkt_age_med": "Age of the market at entry", "maker_share": "Share of fills from resting orders (maker)",
    "fills_per_trade": "Fills per trade", "log_span_hours": "Time taken to make the first 10 trades",
    "log_gap_med": "Typical gap between trades", "exit_share": "Share of trades that reduce a position",
    "two_sided_mkt_share": "Share of markets traded in both directions", "momentum": "Trades with the last day's price move",
    "paid_vs_prev": "Price paid relative to the last hourly close", "markout_1h": "Price move in the hour after entry",
    "mispricing_edge": "On the side Part 1 calls underpriced", "scheduled_share": "Share of bets on scheduled events",
    "numeric_share": "Share of bets on numeric thresholds", "us_share": "Share of bets on US topics",
    "fee_market_share": "Share of bets in fee-bearing markets", "resolved_by_cutoff_share": "Share of early bets already resolved",
    "win_share_resolved": "Win rate on early bets already resolved",
}
FEATURE_LABELS.update({f"share_{k}": f"Share of bets in {v}" for k, v in PRETTY.items()})
MODEL_LABELS = {"recal": "Price, recalibrated by topic", "logit": "Logistic regression",
                "lgbm": f"LightGBM ({len(FEATURES)} features)", "lgbm_who": "LightGBM + who is trading"}
HZ_LABELS = {"all": "All horizons", "30d": "30 days before end", "7d": "7 days before end",
             "1d": "1 day before end", "1h": "1 hour before end"}


def jload(name):
    return json.loads((O / name).read_text())


def clean(x):
    """JSON-safe: NaN/inf -> None, numpy -> python."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def repo_url() -> str:
    if os.environ.get("PMSKILL_REPO_URL"):
        return os.environ["PMSKILL_REPO_URL"]
    try:
        u = subprocess.run(["git", "-C", str(C.ROOT), "remote", "get-url", "origin"],
                           capture_output=True, text=True, check=True).stdout.strip()
        if u.startswith("git@github.com:"):
            u = "https://github.com/" + u.split(":", 1)[1]
        return u.removesuffix(".git")
    except subprocess.CalledProcessError:
        return ""


def build() -> dict:
    summ = pd.read_csv(O / "calibration_summary.csv")
    curves = pd.read_csv(O / "calibration_curves.csv")
    counts = jload("sample_counts.json")
    gap = jload("gap_model_test.json")
    rule = jload("gap_trading_rule.json")
    pers = jload("skill_persistence.json")
    skill = jload("skill_model.json")
    excl = jload("skill_exclusions.json")
    cap = jload("capstone.json")
    home = jload("specialty_home.json")
    lab = jload("label_consistency.json")
    val = jload("label_validation.json")
    mat = pd.read_csv(O / "specialty_matrix.csv")
    shr = pd.read_csv(O / "specialty_shrinkage.csv")
    fl = pd.read_csv(O / "favourite_longshot.csv")
    inv = jload("data_inventory.json")

    cats = [c for c in ["all"] + list(PRETTY) if c in set(summ["category"])]
    cal = {"topics": [{"key": c, "label": "All topics" if c == "all" else PRETTY[c]} for c in cats],
           "horizons": [{"key": h, "label": HZ_LABELS[h]} for h in ["all", "30d", "7d", "1d", "1h"]],
           "curves": {}, "summary": {}}
    for (c, h), g in curves.groupby(["category", "horizon"]):
        cal["curves"][f"{c}|{h}"] = g[["mean_price", "outcome_rate", "lo", "hi", "n"]].round(4).values.tolist()
    for _, r in summ.iterrows():
        cal["summary"][f"{r['category']}|{r['horizon']}"] = {
            k: r[k] for k in ["n", "n_markets", "n_events", "brier", "brier_lo", "brier_hi", "logloss", "ece",
                              "ece_lo", "ece_hi", "slope", "slope_lo", "slope_hi", "intercept", "intercept_lo",
                              "intercept_hi", "mean_price", "outcome_rate"]}
    cal["favourite_longshot"] = fl[fl["horizon"] == "all"].round(4).to_dict("records")
    cal["by_resolution"] = pd.read_csv(O / "calibration_by_resolution_type.csv").set_index("resolution_type")[
        ["n", "intercept", "intercept_lo", "intercept_hi", "ece", "slope"]].to_dict("index")

    def gap_rows(block):
        rows = []
        for m in ["recal", "logit", "lgbm"]:
            d = block["diffs"][f"{m}_minus_price"]
            rows.append({"model": m, "label": MODEL_LABELS[m], "brier": d["brier"], "logloss": d["logloss"]})
        return rows

    g_all = gap["test"]["all"]
    gapd = {"rows": gap_rows(g_all), "n": g_all["n"], "n_events": g_all["n_events"],
            "price_brier": g_all["models"]["price"]["brier"]["est"],
            "price_logloss": g_all["models"]["price"]["logloss"]["est"],
            "by_horizon": {h: {"n": gap["test"][f"horizon={h}"]["n"],
                               "lgbm": gap["test"][f"horizon={h}"]["diffs"]["lgbm_minus_price"],
                               "price_brier": gap["test"][f"horizon={h}"]["models"]["price"]["brier"]["est"]}
                           for h in C.HORIZONS},
            "by_topic": {k.split("=")[1]: {"n": v["n"], "lgbm": v["diffs"]["lgbm_minus_price"]}
                         for k, v in gap["test"].items() if k.startswith("category=")},
            "rows_split": gap["rows"], "params": gap["lgbm_params"], "post_hoc": gap["post_hoc"],
            "validation_lgbm_minus_price": gap["validation"]["diffs"]["lgbm_minus_price"],
            "trading_rule": rule}
    c_all = cap["test"]["all"]
    gapd["rows"].append({"model": "lgbm_who", "label": MODEL_LABELS["lgbm_who"],
                         "brier": c_all["lgbm_who_minus_price"]["brier"],
                         "logloss": c_all["lgbm_who_minus_price"]["logloss"]})
    gapd["who_minus_base"] = c_all["lgbm_who_minus_lgbm_base"]
    gapd["who_coverage"] = cap["test_coverage"]

    k10 = skill["by_K"][str(C.SKILL_K_MAIN)]
    sk = {"labels": {}, "by_K": [], "exclusions": excl, "persistence": pers,
          "threshold_roi": k10["top_quintile_threshold_roi"]}
    for lb in ["profitable", "top_quintile"]:
        b = k10[lb]
        dec = pd.read_csv(O / f"skill_model_deciles_{lb}.csv")
        shap = pd.read_csv(O / f"skill_model_shap_{lb}.csv").head(12)
        ycol = "share_profitable" if lb == "profitable" else "share_top_quintile"
        sk["labels"][lb] = {
            "n": b["n_wallets"], "base_rate": b["base_rate"], "train_wallets": b["train_wallets"],
            "train_base_rate": b["train_base_rate"],
            "models": {m: {k: v[k] for k in ["roc_auc", "roc_auc_ci", "pr_auc", "precision_top_decile",
                                              "precision_top_decile_ci", "lift_top_decile", "later_return"]}
                       | {k: v.get(k) for k in ["ece", "calib_slope"]}
                       for m, v in b["models"].items()},
            "auc_diff": b["auc_lgbm_minus_heuristic"],
            "deciles": [{"decile": int(r["decile"]), "n": int(r["n"]), "rate": float(r[ycol]),
                         "median_roi": float(r["median_roi_later"]), "pooled_roi": float(r["pooled_roi_later"]),
                         "share_profitable": float(r["share_profitable"])} for _, r in dec.iterrows()],
            "shap": [{"feature": r["feature"], "label": FEATURE_LABELS.get(r["feature"], r["feature"]),
                      "value": float(r["mean_abs_shap"]), "direction": float(r["direction"])}
                     for _, r in shap.iterrows()]}
    for K, v in skill["by_K"].items():
        t = v["top_quintile"]
        sk["by_K"].append({"K": int(K), "n": t["n_wallets"],
                           **{m: t["models"][m]["roc_auc"] for m in ["heuristic", "logit", "lgbm"]},
                           "lgbm_ci": t["models"]["lgbm"]["roc_auc_ci"]})
    sk["market_makers"] = {k: {"n": k10[k]["n_wallets"], "auc": k10[k]["models"]["lgbm"]["roc_auc"],
                               "auc_ci": k10[k]["models"]["lgbm"]["roc_auc_ci"]}
                           for k in ["top_quintile_excl_market_makers", "top_quintile_market_makers_only"] if k in k10}
    sk["fee_free"] = k10["top_quintile_label_on_fee_free_markets"]

    topics = [t for t in PRETTY if t in set(shr["topic"])]
    piv = mat.pivot(index="topic_a", columns="topic_b", values="spearman").reindex(index=topics, columns=topics)
    npiv = mat.pivot(index="topic_a", columns="topic_b", values="n_wallets").reindex(index=topics, columns=topics)
    diag = np.diag(piv.to_numpy())
    off = piv.to_numpy()[~np.eye(len(topics), dtype=bool)]
    spec = {"topics": [{"key": t, "label": PRETTY[t]} for t in topics],
            "matrix": piv.round(3).values.tolist(), "n": npiv.values.tolist(),
            "diag_mean": float(np.nanmean(diag)), "offdiag_mean": float(np.nanmean(off)),
            "shrinkage": shr.replace([np.inf, -np.inf], np.nan).to_dict("records"), "home": home}

    # the data section: what the source holds and how the two samples are cut from it
    data = {k: inv[k] for k in ["fills", "first_day", "last_day", "wallets", "markets", "events", "series",
                                "fills_by_year", "fills_by_month", "gamma_markets", "scheduled_end_check",
                                "provenance"]}
    data["resolved_markets"] = inv["markets_by_resolution"]["resolved"]
    data["min_volume_usd"] = C.MIN_VOLUME_USD
    data["n_topics"] = len([c for c in CATEGORIES if c != "other"])

    # the method section: settings and sizes of the two models
    method = {
        "gap": {"n_features": len(FEATURES), "n_numeric": len(NUM_COLS), "n_categorical": len(CAT_COLS),
                "params": gap["lgbm_params"], "grid_size": int(len(pd.read_csv(O / "gap_model_tuning.csv"))),
                "adjustment": gap["model_adjustment"]},
        "skill": {"n_features": int(len(pd.read_csv(O / "skill_model_shap_profitable.csv"))),
                  "params": {lb: k10[lb]["lgbm_params"] for lb in ["profitable", "top_quintile"]},
                  "K": C.SKILL_K_MAIN, "lag_hours": C.SKILL_CUTOFF_LAG / 3600,
                  "min_later_markets": C.SKILL_MIN_LATER_MARKETS},
        "learning_rate": LGB_BASE["learning_rate"], "n_boot": C.N_BOOT,
    }

    lg = next(r for r in gapd["rows"] if r["model"] == "lgbm")
    prof = sk["labels"]["profitable"]
    a_all = cal["summary"]["all|all"]
    head = {
        "ece_pp": a_all["ece"] * 100, "slope": a_all["slope"], "slope_ci": [a_all["slope_lo"], a_all["slope_hi"]],
        "snapshots": counts["snapshots"], "markets": counts["markets"], "events": counts["events"],
        "gap_brier": lg["brier"], "gap_rel_pct": lg["brier"]["est"] / gapd["price_brier"] * 100,
        "gap_significant": bool(lg["brier"]["hi"] < 0 and lg["logloss"]["hi"] < 0),
        "gap_features": len(FEATURES),
        "skill_auc": prof["models"]["lgbm"]["roc_auc"], "skill_auc_ci": prof["models"]["lgbm"]["roc_auc_ci"],
        "skill_top_decile": prof["models"]["lgbm"]["precision_top_decile"], "skill_base": prof["base_rate"],
        "skill_lift": prof["models"]["lgbm"]["lift_top_decile"],
        "persistence_rho": pers["event_split"]["spearman"], "test_wallets": prof["n"],
    }
    return clean({
        "meta": {"generated": dt.date.today().isoformat(), "split": C.SPLIT, "val_start": C.VAL_START,
                 "window": ["2022-11-21", C.CENSUS_END], "counts": counts, "repo_url": repo_url(),
                 "labels": {"units": lab["units_labelled"], "consistency": lab["agreement"],
                            "markets_compared": lab["markets_compared"], "human_validation": val["status"],
                            "human_n": val["n_labelled"], "human_accuracy": val.get("accuracy"),
                            "human_kappa": val.get("cohens_kappa")}},
        "headline": head, "data": data, "method": method,
        "calibration": cal, "gap": gapd, "skill": sk, "specialty": spec,
    })


def figures(d: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401

    FIG.mkdir(parents=True, exist_ok=True)
    blue, ink, ink2, muted, grid, surf = "#2a78d6", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": "#c3c2b7",
                         "axes.labelcolor": ink2, "xtick.color": muted, "ytick.color": muted,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": surf,
                         "axes.facecolor": surf, "axes.grid": True, "grid.color": grid, "grid.linewidth": 0.8,
                         "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": ink,
                         "axes.titlelocation": "left", "savefig.dpi": 160, "savefig.bbox": "tight"})
    # 1 calibration
    c = np.array(d["calibration"]["curves"]["all|all"], dtype=float)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], color="#c3c2b7", lw=1)
    ax.errorbar(c[:, 0], c[:, 1], yerr=[c[:, 1] - c[:, 2], c[:, 3] - c[:, 1]], color=blue, lw=2, marker="o",
                ms=6, mec=surf, mew=1.5, capsize=0)
    h = d["headline"]
    ax.set(xlabel="Market price (implied probability)", ylabel="Share that resolved in favour", xlim=(0, 1), ylim=(0, 1),
           title=f"Prices match outcomes: calibration error {h['ece_pp']:.1f} points\n"
                 f"({h['snapshots']:,} price snapshots, {h['markets']:,} markets)")
    ax.set_aspect("equal")
    fig.savefig(FIG / "calibration.png")
    plt.close(fig)
    # 2 gap model forest
    rows = d["gap"]["rows"]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    ys = np.arange(len(rows))[::-1]
    for y, r in zip(ys, rows):
        b = r["brier"]
        ax.plot([b["lo"], b["hi"]], [y, y], color=blue, lw=2, solid_capstyle="round")
        ax.plot(b["est"], y, "o", color=blue, ms=7, mec=surf, mew=1.5)
    ax.axvline(0, color=ink2, lw=1)
    ax.set_yticks(ys, [r["label"] for r in rows])
    ax.tick_params(axis="y", colors=ink2)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    ax.xaxis.set_major_formatter(lambda v, _: "0" if abs(v) < 1e-12 else f"{v:+.4f}")
    ax.set(xlabel="Brier score minus the raw price's (test period; left of zero = better)", ylim=(-0.6, len(rows) - 0.4),
           title=f"No model beats the price out of sample\n(price Brier {d['gap']['price_brier']:.4f}; "
                 f"{d['gap']['n']:,} test snapshots, event-clustered 95% intervals)")
    fig.savefig(FIG / "gap_model.png")
    plt.close(fig)
    # 3 skill deciles
    p = d["skill"]["labels"]["profitable"]
    dec = p["deciles"]
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.bar([r["decile"] for r in dec], [r["rate"] for r in dec], width=0.62, color=blue)
    ax.axhline(p["base_rate"], color=ink2, lw=1)
    ax.text(1 - 0.4, p["base_rate"] + 0.012, f"all test wallets: {p['base_rate']:.0%}", color=ink2, fontsize=9)
    ax.grid(axis="x", visible=False)
    ax.set_xticks(range(1, 11))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set(xlabel="Score decile from the first 10 trades (10 = highest)", ylabel="Share profitable later",
           title=f"Ten trades are enough to rank wallets (AUC {p['models']['lgbm']['roc_auc']:.2f})\n"
                 f"{p['n']:,} wallets that first traded after the split")
    fig.savefig(FIG / "skill_deciles.png")
    plt.close(fig)
    # 4 specialty heatmap
    s = d["specialty"]
    m = np.array([[np.nan if v is None else v for v in row] for row in s["matrix"]], dtype=float)
    labs = [t["label"] for t in s["topics"]]
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    im = ax.imshow(m, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f0efec", "#cde2fb", "#3987e5", "#0d366b"]),
                   vmin=0, vmax=max(0.4, np.nanmax(m)))
    ax.set_xticks(range(len(labs)), labs, rotation=45, ha="right")
    ax.set_yticks(range(len(labs)), labs)
    ax.tick_params(colors=ink2, length=0)
    ax.grid(visible=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(labs)), minor=True)
    ax.set_yticks(np.arange(-.5, len(labs)), minor=True)
    ax.grid(which="minor", color=surf, linewidth=2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("Rank correlation of wallet returns", color=ink2)
    ax.set_title(f"Skill is mostly general: within a topic {s['diag_mean']:.2f}, across topics {s['offdiag_mean']:.2f}\n"
                 "(diagonal = same topic, two disjoint sets of events)")
    fig.savefig(FIG / "specialty.png")
    plt.close(fig)


def main() -> None:
    d = build()
    C.SITE_DATA.mkdir(parents=True, exist_ok=True)
    (C.SITE_DATA / "site.json").write_text(json.dumps(d, separators=(",", ":")))
    figures(d)
    print(json.dumps(d["headline"], indent=1))
    print("site.json bytes:", (C.SITE_DATA / "site.json").stat().st_size)


if __name__ == "__main__":
    main()
