"""Stage 11: is skill general, or specific to a topic?

1. Split-half reliability by topic and cross-topic correlation. Every
   wallet-market is assigned to half A or B by event. The diagonal of the
   matrix is corr(return in topic c, half A; return in topic c, half B); an
   off-diagonal cell is corr(topic c1 in one half; topic c2 in the other half).
   Both use disjoint events and the same minimum sample, so they compare like
   with like. Rank (Spearman) correlations.
2. Shrinkage. A wallet's topic return is pulled toward the topic mean with
   weight n / (n + k). k comes from the split-half reliability of that topic:
   it is the number of resolved markets at which a record is half signal.
3. Home topic. Does the topic a wallet starts in (the majority of its first 10
   trades) predict where it later does best?

Outputs: outputs/specialty_matrix.csv, specialty_shrinkage.csv, specialty_home.json;
         data/work/wallet_category.parquet
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmskill import config as C  # noqa: E402
from pmskill.labeling import CATEGORIES  # noqa: E402

MIN_CELL = 10            # resolved markets per wallet x topic x half
MIN_WALLETS = 300        # wallets needed to report a correlation
CATS = [c for c in CATEGORIES if c != "other"]


def main() -> None:
    con = C.duck()
    rng = np.random.default_rng(C.SEED)
    W = C.WORK
    cell = con.sql(f"""
        select wm.wallet_id, l.category, (hash(wm.event_id, {C.SEED}) % 2)::int as h,
               count(*) as n, sum(wm.pnl) as pnl, sum(wm.stake) as stake
        from '{W}/wallet_market.parquet' wm join '{W}/market_labels.parquet' l using (market_id)
        where wm.y is not null and wm.stake > 0 and l.category not in ('other', 'unlabelled')
        group by 1, 2, 3 having count(*) >= {MIN_CELL}
    """).df()
    cell = cell.sort_values(["wallet_id", "category", "h"]).reset_index(drop=True)
    cell["roi"] = (cell["pnl"] / cell["stake"]).round(10)
    piv = {(c, h): g.set_index("wallet_id")["roi"] for (c, h), g in cell.groupby(["category", "h"])}
    npiv = {(c, h): g.set_index("wallet_id")["n"] for (c, h), g in cell.groupby(["category", "h"])}

    def corr(c1, h1, c2, h2):
        if (c1, h1) not in piv or (c2, h2) not in piv:
            return np.nan, 0
        j = pd.concat([piv[(c1, h1)], piv[(c2, h2)]], axis=1, join="inner")
        if len(j) < MIN_WALLETS:
            return np.nan, len(j)
        return float(spearmanr(j.iloc[:, 0], j.iloc[:, 1]).statistic), len(j)

    rows = []
    for c1 in CATS:
        for c2 in CATS:
            if c1 == c2:
                r, n = corr(c1, 0, c1, 1)
            else:
                (r1, n1), (r2, n2) = corr(c1, 0, c2, 1), corr(c1, 1, c2, 0)
                ok = [(r, n) for r, n in [(r1, n1), (r2, n2)] if np.isfinite(r)]
                r = float(np.average([x for x, _ in ok], weights=[m for _, m in ok])) if ok else np.nan
                n = int(np.mean([m for _, m in ok])) if ok else max(n1, n2)
            rows.append({"topic_a": c1, "topic_b": c2, "spearman": r, "n_wallets": int(n)})
    mat = pd.DataFrame(rows)
    mat.to_csv(C.OUTPUTS / "specialty_matrix.csv", index=False)

    # shrinkage constant per topic from the split-half reliability
    shr = []
    for c in CATS:
        r, n = corr(c, 0, c, 1)
        if not np.isfinite(r):
            continue
        j = pd.concat([npiv[(c, 0)], npiv[(c, 1)]], axis=1, join="inner")
        n_half = float(np.median(j.to_numpy()))
        k = n_half * (1 - r) / r if r > 0 else np.inf
        shr.append({"topic": c, "n_wallets": n, "split_half_spearman": r, "median_markets_per_half": n_half,
                    "k_markets_for_half_signal": k})
    shr = pd.DataFrame(shr)
    wc = con.sql(f"""
        select wm.wallet_id, l.category, count(*) as n, sum(wm.pnl) as pnl, sum(wm.stake) as stake
        from '{W}/wallet_market.parquet' wm join '{W}/market_labels.parquet' l using (market_id)
        where wm.y is not null and wm.stake > 0 and l.category not in ('other', 'unlabelled')
        group by 1, 2 having count(*) >= 5
    """).df()
    wc["roi"] = wc["pnl"] / wc["stake"]
    mean_c = wc[wc["n"] >= 20].groupby("category")["roi"].median().rename("topic_median_roi")
    shr = shr.merge(mean_c, left_on="topic", right_index=True, how="left")
    wc = wc.merge(shr[["topic", "k_markets_for_half_signal", "topic_median_roi"]],
                  left_on="category", right_on="topic", how="inner").drop(columns="topic")
    w = wc["n"] / (wc["n"] + wc["k_markets_for_half_signal"])
    wc["roi_shrunk"] = w * wc["roi"] + (1 - w) * wc["topic_median_roi"]
    wc["shrink_weight"] = w
    wc.to_parquet(W / "wallet_category.parquet", index=False)
    shr["wallets_scored"] = shr["topic"].map(wc.groupby("category").size())
    shr.to_csv(C.OUTPUTS / "specialty_shrinkage.csv", index=False)

    # --- home topic: first-10-trade majority topic vs later performance by topic
    share_cols = ", ".join(f"share_{c}" for c in CATS)
    fr = con.sql(f"select wallet_id, cutoff, label_end, cohort, {share_cols} from '{W}/skill_frame_K{C.SKILL_K_MAIN}.parquet'").df()
    sh = fr[[f"share_{c}" for c in CATS]].to_numpy()
    fr["home"] = np.array(CATS)[sh.argmax(axis=1)]
    fr = fr[sh.max(axis=1) >= 0.5]
    con.register("fr", fr[["wallet_id", "cutoff", "label_end", "home"]])
    later = con.sql(f"""
        select f.wallet_id, f.home, l.category, count(*) as n, sum(wm.pnl) as pnl, sum(wm.stake) as stake
        from fr f join '{W}/wallet_market.parquet' wm using (wallet_id)
        join '{W}/market_labels.parquet' l using (market_id)
        where wm.first_ts > f.cutoff and wm.close_ts < f.label_end and wm.y is not null and wm.stake > 0
          and l.category not in ('other', 'unlabelled')
        group by 1, 2, 3 having count(*) >= {MIN_CELL}
    """).df()
    later = later.sort_values(["wallet_id", "category"]).reset_index(drop=True)
    later["roi"] = (later["pnl"] / later["stake"]).round(10)
    later["excess"] = later["roi"] - later.groupby("category")["roi"].transform("median")
    later["is_home"] = later["home"] == later["category"]
    g = later.groupby("wallet_id")
    multi = later[g["category"].transform("size") >= 2]
    multi = multi[multi.groupby("wallet_id")["is_home"].transform("any")]
    home = multi[multi["is_home"]].set_index("wallet_id")
    away = multi[~multi["is_home"]].groupby("wallet_id").agg(
        excess=("excess", "mean"), roi=("roi", "mean"), m=("category", "size"))
    j = home.join(away, rsuffix="_away", how="inner").sort_index()
    d_ex = (j["excess"] - j["excess_away"]).to_numpy()
    d_raw = (j["roi"] - j["roi_away"]).to_numpy()
    best = multi.loc[multi.groupby("wallet_id")["excess"].idxmax()].set_index("wallet_id")
    best_is_home = best["is_home"].reindex(j.index).to_numpy().astype(float)
    chance = (1 / (j["m"] + 1)).to_numpy()

    def ci(v, f=np.mean):
        b = [f(v[rng.integers(0, len(v), len(v))]) for _ in range(1000)]
        return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

    out = {"definition": "home topic = topic of at least half of the first 10 trades; later performance = "
                         "markets first entered after the cutoff; wallets with >= 10 later resolved markets "
                         "in the home topic and in at least one other topic",
           "wallets_with_home_topic": int(len(fr)), "wallets_compared": int(len(j)),
           "home_minus_away_excess_roi_mean": float(d_ex.mean()), "home_minus_away_excess_roi_mean_ci": ci(d_ex),
           "home_minus_away_excess_roi_median": float(np.median(d_ex)),
           "home_minus_away_excess_roi_median_ci": ci(d_ex, np.median),
           "home_minus_away_raw_roi_median": float(np.median(d_raw)),
           "share_wallets_better_at_home": float((d_ex > 0).mean()),
           "share_wallets_better_at_home_ci": ci((d_ex > 0).astype(float)),
           "best_later_topic_is_home": float(best_is_home.mean()),
           "best_later_topic_is_home_ci": ci(best_is_home),
           "best_later_topic_is_home_chance": float(chance.mean()),
           "by_home_topic": {c: {"n": int((j["home"] == c).sum()),
                                 "median_excess_home_minus_away": float(np.median(d_ex[(j["home"] == c).to_numpy()]))}
                             for c in CATS if (j["home"] == c).sum() >= 200}}
    (C.OUTPUTS / "specialty_home.json").write_text(json.dumps(out, indent=2))
    print(mat.pivot(index="topic_a", columns="topic_b", values="spearman").round(2).to_string())
    print(shr.round(3).to_string(index=False))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
