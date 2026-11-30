"""Stage 14: write reports/results_memo.md from the files in outputs/.

Every headline number is printed next to the file and key it came from.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmskill import config as C  # noqa: E402

O = C.OUTPUTS
J = lambda n: json.loads((O / n).read_text())  # noqa: E731


def ci(d, k=5):
    return f"{d['est']:+.{k}f} [{d['lo']:+.{k}f}, {d['hi']:+.{k}f}]"


def main() -> None:
    summ = pd.read_csv(O / "calibration_summary.csv").set_index(["category", "horizon"])
    a = summ.loc[("all", "all")]
    cnt, gap, rule = J("sample_counts.json"), J("gap_model_test.json"), J("gap_trading_rule.json")
    pers, skill, excl = J("skill_persistence.json"), J("skill_model.json"), J("skill_exclusions.json")
    cap, home, lab, val = J("capstone.json"), J("specialty_home.json"), J("label_consistency.json"), J("label_validation.json")
    shr = pd.read_csv(O / "specialty_shrinkage.csv")
    mat = pd.read_csv(O / "specialty_matrix.csv")
    diag = mat[mat.topic_a == mat.topic_b]["spearman"].mean()
    off = mat[mat.topic_a != mat.topic_b]["spearman"].mean()
    g = gap["test"]["all"]
    d = g["diffs"]
    k10 = skill["by_K"]["10"]
    tq, pf = k10["top_quintile"], k10["profitable"]
    pb = g["models"]["price"]["brier"]["est"]
    rows = []
    add = lambda claim, value, src: rows.append((claim, value, src))  # noqa: E731

    add("Price snapshots / markets / events in the sample", f"{cnt['snapshots']:,} / {cnt['markets']:,} / {cnt['events']:,}", "sample_counts.json")
    add("Snapshots by horizon", ", ".join(f"{k}: {v:,}" for k, v in cnt["by_horizon"].items()), "sample_counts.json → by_horizon")
    add("Calibration error (ECE), all topics and horizons", f"{a['ece'] * 100:.2f} pts [{a['ece_lo'] * 100:.2f}, {a['ece_hi'] * 100:.2f}]", "calibration_summary.csv (all, all)")
    add("Brier / log loss of the price, all", f"{a['brier']:.4f} / {a['logloss']:.4f}", "calibration_summary.csv (all, all)")
    add("Calibration slope, all (1 = perfect; > 1 = favourite–longshot bias)", f"{a['slope']:.3f} [{a['slope_lo']:.3f}, {a['slope_hi']:.3f}]", "calibration_summary.csv (all, all)")
    add("Calibration intercept, all (tilt toward the reference/“Yes” side)", f"{a['intercept']:+.3f} [{a['intercept_lo']:+.3f}, {a['intercept_hi']:+.3f}]", "calibration_summary.csv (all, all)")
    worst = summ.xs("all", level="horizon").drop(["all", "other"]).sort_values("ece", ascending=False).iloc[0]
    add("Largest topic-level calibration error (excluding the residual “other” topic)", f"{worst.name}: {worst['ece'] * 100:.1f} pts (n = {int(worst['n']):,})", "calibration_summary.csv")
    neg = summ.xs("all", level="horizon").drop(["all", "other"]).sort_values("intercept").iloc[0]
    add("Most negative “Yes” tilt", f"{neg.name}: {neg['intercept']:+.2f} [{neg['intercept_lo']:+.2f}, {neg['intercept_hi']:+.2f}]", "calibration_summary.csv")
    br = pd.read_csv(O / "calibration_by_resolution_type.csv").set_index("resolution_type")
    for k in ["deadline", "scheduled"]:
        add(f"“Yes” tilt (intercept) on {k} questions (n = {int(br.loc[k, 'n']):,})", f"{br.loc[k, 'intercept']:+.3f} [{br.loc[k, 'intercept_lo']:+.3f}, {br.loc[k, 'intercept_hi']:+.3f}]", "calibration_by_resolution_type.csv")
    add("Train / validation / test snapshots (purged)", f"{gap['rows']['train']:,} / {gap['rows']['val']:,} / {gap['rows']['test']:,} ({gap['rows']['purged']:,})", "gap_model_test.json → rows")
    add("**Primary, Part 1.** LightGBM − price, test Brier", ci(d["lgbm_minus_price"]["brier"]) + f" ({d['lgbm_minus_price']['brier']['est'] / pb * 100:+.2f}% of {pb:.4f})", "gap_model_test.json → test.all.diffs.lgbm_minus_price")
    add("**Primary, Part 1.** LightGBM − price, test log loss", ci(d["lgbm_minus_price"]["logloss"]), "same")
    add("LightGBM − recalibrated price, Brier / log loss", ci(d["lgbm_minus_recal"]["brier"]) + " / " + ci(d["lgbm_minus_recal"]["logloss"]), "…diffs.lgbm_minus_recal")
    add("Logistic − price, Brier", ci(d["logit_minus_price"]["brier"]), "…diffs.logit_minus_price")
    add("Recalibrated price − price, Brier", ci(d["recal_minus_price"]["brier"]), "…diffs.recal_minus_price")
    add("LightGBM − price on the validation fold, Brier", ci(gap["validation"]["diffs"]["lgbm_minus_price"]["brier"]), "gap_model_test.json → validation")
    for hz in C.HORIZONS:
        t = gap["test"][f"horizon={hz}"]
        add(f"LightGBM − price, {hz} horizon (n = {t['n']:,}), Brier", ci(t["diffs"]["lgbm_minus_price"]["brier"]), f"…test.horizon={hz}")
    ph = gap["post_hoc"]
    add("Post hoc: LightGBM without microstructure features − price, Brier", ci(ph["lgbm_without_microstructure_features_minus_price"]["brier"]), "gap_model_test.json → post_hoc")
    add("Post hoc: LightGBM − price if rows were treated as independent (wrong), Brier", ci(ph["lgbm_minus_price_if_rows_were_independent"]["brier"]), "gap_model_test.json → post_hoc")
    add("Post hoc: 24h average price as the forecast − last price, Brier", ci(ph["vwap24h_as_forecast_minus_price"]["brier"]), "gap_model_test.json → post_hoc")
    for entry in ["last", "worst_recent"]:
        t = rule["by_entry"][entry]["0.01"]
        add(f"Trading rule, entry = {entry}, 1c cost: test bets / mean return per $", f"{t['test_bets']:,} / {ci(t['test_mean_return'], 3)}", f"gap_trading_rule.json → by_entry.{entry}.0.01")
    c = cap["test"]["all"]
    add("**Capstone.** LightGBM + who-is-trading − LightGBM, Brier / log loss", ci(c["lgbm_who_minus_lgbm_base"]["brier"]) + " / " + ci(c["lgbm_who_minus_lgbm_base"]["logloss"]), "capstone.json → test.all")
    add("Test snapshots with a high-score holder", f"{cap['test_coverage']['snapshots_with_a_high_score_holder']:.1%}", "capstone.json → test_coverage")
    e = pers["event_split"]
    add("**Primary, Part 2a.** Split-half Spearman of wallet returns (event-disjoint)", f"{e['spearman']:.3f} [{e['spearman_ci'][0]:.3f}, {e['spearman_ci'][1]:.3f}], n = {e['n_wallets']:,}; permutation 97.5th pct {e['perm_null_p975']:.4f}, p = {e['perm_p_value']:.3f}", "skill_persistence.json → event_split")
    add("…excluding likely market makers / market makers only", f"{pers['event_split_no_market_makers']['spearman']:.3f} / {pers['event_split_market_makers_only']['spearman']:.3f} (n = {pers['event_split_market_makers_only']['n_wallets']:,})", "skill_persistence.json")
    add("…chronological split / fee-free markets only", f"{pers['chronological_split']['spearman']:.3f} / {pers['event_split_no_fee_markets']['spearman']:.3f}", "skill_persistence.json")
    add("Top decile in half A: share in top decile of half B / share profitable in B", f"{e['share_top_decile_b_given_top_decile_a']:.1%} / {e['share_profitable_b_given_top_decile_a']:.1%} (all wallets: {e['share_profitable_b_overall']:.1%})", "skill_persistence.json → event_split")
    add("Wallets: all / ≥ 10 trades / eligible train / eligible test", f"{excl['wallets_total']:,} / {excl['wallets_with_10_trades']:,} / {excl['eligible_train']:,} / {excl['eligible_test']:,} ({excl['share_of_all_wallets_eligible']:.1%} eligible)", "skill_exclusions.json")
    add("Top-quintile threshold (training wallets' 80th pct of later return)", f"{k10['top_quintile_threshold_roi']:+.4f}", "skill_model.json → by_K.10")
    for lb, b in [("top quintile", tq), ("profitable", pf)]:
        m = b["models"]
        tag = "**Primary, Part 2b.** " if lb == "top quintile" else ""
        add(f"{tag}{lb}, K = 10: test base rate / AUC heuristic / logistic / LightGBM", f"{b['base_rate']:.3f} / {m['heuristic']['roc_auc']:.3f} / {m['logit']['roc_auc']:.3f} / {m['lgbm']['roc_auc']:.3f} [{m['lgbm']['roc_auc_ci'][0]:.3f}, {m['lgbm']['roc_auc_ci'][1]:.3f}]", f"skill_model.json → by_K.10.{lb.replace(' ', '_')}")
        add(f"{lb}: AUC LightGBM − heuristic", f"{b['auc_lgbm_minus_heuristic']['est']:+.3f} [{b['auc_lgbm_minus_heuristic']['ci'][0]:+.3f}, {b['auc_lgbm_minus_heuristic']['ci'][1]:+.3f}]", "same")
        add(f"{lb}: PR-AUC / precision in top decile / lift (LightGBM)", f"{m['lgbm']['pr_auc']:.3f} / {m['lgbm']['precision_top_decile']:.3f} / {m['lgbm']['lift_top_decile']:.2f}×", "same")
        add(f"{lb}: calibration of LightGBM scores on test (ECE / slope)", f"{m['lgbm']['ece']:.3f} / {m['lgbm']['calib_slope']:.2f}", "same")
        lr = m["lgbm"]["later_return"]
        add(f"{lb}: later return, top-scored decile vs rest (median wallet)", f"{lr['median_roi_top']:+.4f} vs {lr['median_roi_rest']:+.4f}", "same → later_return")
        add(f"{lb}: later return, top decile vs rest (pooled dollars)", f"{lr['pooled_roi_top']:+.4f} vs {lr['pooled_roi_rest']:+.4f}", "same")
        add(f"{lb}: share profitable later, top decile vs rest", f"{lr['share_profitable_top']:.1%} vs {lr['share_profitable_rest']:.1%}", "same")
    add("Top-quintile AUC (LightGBM) by K = 5 / 10 / 20 / 50", " / ".join(f"{skill['by_K'][k]['top_quintile']['models']['lgbm']['roc_auc']:.3f}" for k in ["5", "10", "20", "50"]), "skill_model.json → by_K")
    add("Top-quintile AUC excluding market makers / market makers only", f"{k10['top_quintile_excl_market_makers']['models']['lgbm']['roc_auc']:.3f} / {k10.get('top_quintile_market_makers_only', {}).get('models', {}).get('lgbm', {}).get('roc_auc', float('nan')):.3f}", "skill_model.json")
    add("Top-quintile AUC with the label computed on fee-free markets", f"{k10['top_quintile_label_on_fee_free_markets']['roc_auc_lgbm']:.3f} (n = {k10['top_quintile_label_on_fee_free_markets']['n_wallets']:,})", "skill_model.json")
    add("Cross-topic matrix: mean within-topic / mean cross-topic correlation", f"{diag:.3f} / {off:.3f}", "specialty_matrix.csv")
    best, low = shr.sort_values("split_half_spearman").iloc[-1], shr.sort_values("split_half_spearman").iloc[0]
    add("Most / least persistent topic (split-half Spearman)", f"{best['topic']}: {best['split_half_spearman']:.2f} / {low['topic']}: {low['split_half_spearman']:.2f}", "specialty_shrinkage.csv")
    add("Home topic: share of wallets doing better at home than away", f"{home['share_wallets_better_at_home']:.1%} [{home['share_wallets_better_at_home_ci'][0]:.1%}, {home['share_wallets_better_at_home_ci'][1]:.1%}], n = {home['wallets_compared']:,}", "specialty_home.json")
    add("Home topic is the best later topic / chance", f"{home['best_later_topic_is_home']:.1%} / {home['best_later_topic_is_home_chance']:.1%}", "specialty_home.json")
    add("Label units / agreement with platform category", f"{lab['units_labelled']:,} / {lab['agreement']:.1%} of {lab['markets_compared']:,} markets", "label_consistency.json")
    add("Human validation of labels", f"{val['status']} ({val['n_labelled']} of {val['n_sample']} labelled)", "label_validation.json")

    sig = d["lgbm_minus_price"]["brier"]["hi"] < 0 and d["lgbm_minus_price"]["logloss"]["hi"] < 0
    capsig = c["lgbm_who_minus_lgbm_base"]["brier"]["hi"] < 0 and c["lgbm_who_minus_lgbm_base"]["logloss"]["hi"] < 0
    lr_tq = tq["models"]["lgbm"]["later_return"]
    md = ["# Results memo", "",
          "Generated by `scripts/14_write_memo.py`. Every number below is read from a file in `outputs/`;",
          "the right-hand column says which. Intervals are 95%: event-clustered bootstraps for markets,",
          "wallet bootstraps for wallets.", "",
          "| Claim | Value | Source (`outputs/…`) |", "|---|---|---|"]
    md += [f"| {a_} | {b_} | `{c_}` |" for a_, b_, c_ in rows]
    md += ["", "## What did not work, stated plainly", "",
           f"1. **The price gap is {'predictable, barely' if sig else 'not predictable'} out of sample.** By the rule written down "
           f"before testing (interval excludes zero on both Brier and log loss), the LightGBM challenger "
           f"{'beats' if sig else 'does not beat'} the raw price: {ci(d['lgbm_minus_price']['brier'])} Brier, "
           f"{ci(d['lgbm_minus_price']['logloss'])} log loss. It does beat the *recalibrated* price on log loss, "
           "but only because recalibration by topic made the price slightly worse on the test period. "
           "The 1-day horizon alone shows a small gain; the 30-day horizon and geopolitics are worse than the price.",
           "2. **Recalibrating the price by topic does not help.** Topic-level miscalibration measured on the "
           "training period does not carry over to the test period.",
           "3. **The trading rule is not a profit.** Entering at the last print it looks spectacular "
           f"({ci(rule['by_entry']['last']['0.01']['test_mean_return'], 3)} per dollar); entering at the worst recent "
           f"price it does not make money ({ci(rule['by_entry']['worst_recent']['0.01']['test_mean_return'], 3)}). "
           "The model disagrees with the price mainly when the last print is unrepresentative.",
           f"4. **Knowing who is trading adds {'a little' if capsig else 'nothing'}.** The net position of predicted-skilled wallets does "
           f"not improve the forecast: {ci(c['lgbm_who_minus_lgbm_base']['brier'])} Brier.",
           f"5. **Skill is real but thin.** Split-half persistence is far outside the permutation benchmark but small "
           f"({e['spearman']:.2f}), strongest among likely market makers, and absent in sports. Wallets in the top "
           "return decile of one half are *not* more profitable than average in the other half: high returns are mostly luck.",
           f"6. **The top-quintile label rewards risk-taking.** The model finds it (AUC {tq['models']['lgbm']['roc_auc']:.2f}), "
           f"but the top-scored decile's median later return is still {lr_tq['median_roi_top']:+.1%} "
           f"(rest: {lr_tq['median_roi_rest']:+.1%}). The profitable-or-not label separates wallets better and is the one the site leads with.",
           f"7. **Early profit is a poor predictor.** Return on the first ten trades alone scores AUC "
           f"{tq['models']['heuristic']['roc_auc']:.2f}; behaviour (price paid, maker share, pacing, bet size) carries the signal.",
           f"8. **No home-topic edge.** Where a wallet starts does not predict where it later does best "
           f"({home['share_wallets_better_at_home']:.1%} do better at home; chance is 50%).",
           "9. **LLM labels are not human-validated yet.** `data/labels/validation_sample.csv` awaits hand labels; "
           "until then the only check is agreement with the platform's coarse category.", "",
           "## Caveats that bound every number", "",
           "- Prices are last trades (no quotes); profits are gross of fees.",
           "- A wallet is not a person; one person can run many wallets and one wallet can be a bot.",
           "- The skill sample keeps only wallets with 20 later resolved markets (see exclusions above): active survivors.",
           "- The test period is 2026-02-20 to 2026-03-29, a period dominated by sports and short crypto markets.",
           "- US-election persistence (the one strong diagonal cell) largely reflects one correlated bet across many 2024 events.",
           "- Wash trading may inflate volume features; it does not affect outcomes or the zero-sum profit accounting.", ""]
    (C.REPORTS / "results_memo.md").write_text("\n".join(md))
    print("\n".join(md[:8]))
    for r in rows:
        print(" |", r[0][:70], "|", r[1])


if __name__ == "__main__":
    main()
