"""Stage 8: does trader skill exist at all, or is it luck?

Each wallet's resolved markets are split into two halves **by event** (every
market of an event lands in the same half, so one piece of news cannot sit on
both sides). If returns were luck, a wallet's return in one half would say
nothing about the other. The benchmark is a permutation test: shuffle half-B
returns across wallets and recompute the rank correlation.

A chronological split (first half of a wallet's markets against the second)
is reported as a robustness check, as are versions without likely market
makers and without fee-bearing markets.

Outputs: outputs/skill_persistence.json, outputs/skill_persistence_deciles.csv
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

MIN_PER_HALF = 20
MIN_EVENTS_PER_HALF = 5
N_PERM = 1000


def halves(con, how: str, where: str = "true") -> pd.DataFrame:
    wm = f"'{C.WORK}/wallet_market.parquet'"
    if how == "event":
        src = f"""select *, (hash(event_id, {C.SEED}) % 2) as h from {wm}
                  where y is not null and stake > 0 and {where}"""
    else:  # chronological: first half of the wallet's markets by entry time
        src = f"""select *, (row_number() over (partition by wallet_id order by first_ts, market_id) * 2
                             > count(*) over (partition by wallet_id) + 1)::int as h
                  from {wm} where y is not null and stake > 0 and {where}"""
    return con.sql(f"""
        with s as ({src})
        select s.wallet_id,
               sum(s.pnl) filter (h = 0) / sum(s.stake) filter (h = 0) as roi_a,
               sum(s.pnl) filter (h = 1) / sum(s.stake) filter (h = 1) as roi_b,
               count(*) filter (h = 0) as n_a, count(*) filter (h = 1) as n_b,
               sum(s.stake) filter (h = 1) as stake_b, sum(s.pnl) filter (h = 1) as pnl_b,
               any_value(w.mm_share) as mm_share
        from s join (select wallet_id, mm_share from '{C.WORK}/wallet_summary.parquet') w using (wallet_id)
        group by 1
        having count(*) filter (h = 0) >= {MIN_PER_HALF} and count(*) filter (h = 1) >= {MIN_PER_HALF}
           and count(distinct event_id) filter (h = 0) >= {MIN_EVENTS_PER_HALF}
           and count(distinct event_id) filter (h = 1) >= {MIN_EVENTS_PER_HALF}
    """).df().sort_values("wallet_id").reset_index(drop=True).round({"roi_a": 10, "roi_b": 10})


def test(d: pd.DataFrame, rng) -> dict:
    a, b = d["roi_a"].to_numpy(), d["roi_b"].to_numpy()
    rho = float(spearmanr(a, b).statistic)
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    ra, rb = (ra - ra.mean()) / ra.std(), (rb - rb.mean()) / rb.std()
    null = np.array([float(np.mean(ra * rng.permutation(rb))) for _ in range(N_PERM)])
    boot = np.array([float(np.mean(ra[i] * rb[i]))
                     for i in (rng.integers(0, len(a), len(a)) for _ in range(300))])
    top = a >= np.quantile(a, 0.9)
    return {"n_wallets": int(len(d)), "spearman": rho,
            "spearman_ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "perm_null_p975": float(np.percentile(null, 97.5)), "perm_null_max": float(null.max()),
            "perm_p_value": float((1 + (null >= rho).sum()) / (1 + N_PERM)),
            "share_profitable_b_given_top_decile_a": float((b[top] > 0).mean()),
            "share_profitable_b_overall": float((b > 0).mean()),
            "share_top_decile_b_given_top_decile_a": float((b[top] >= np.quantile(b, 0.9)).mean())}


def main() -> None:
    con = C.duck()
    rng = np.random.default_rng(C.SEED)
    total = con.sql(f"select count(*) from '{C.WORK}/wallet_summary.parquet'").fetchall()[0][0]
    ev = halves(con, "event")
    out = {"min_markets_per_half": MIN_PER_HALF, "wallets_total": int(total),
           "wallets_eligible": int(len(ev)), "share_eligible": len(ev) / total,
           "event_split": test(ev, rng),
           "event_split_no_market_makers": test(ev[ev["mm_share"].fillna(0) < 0.5], rng),
           "event_split_market_makers_only": test(ev[ev["mm_share"].fillna(0) >= 0.5], rng),
           "event_split_no_fee_markets": test(halves(con, "event", "not has_fee"), rng),
           "chronological_split": test(halves(con, "time"), rng)}
    ev["decile_a"] = pd.qcut(ev["roi_a"].rank(method="first"), 10, labels=False) + 1
    dec = ev.groupby("decile_a").agg(
        n=("wallet_id", "size"), roi_a_median=("roi_a", "median"), roi_b_median=("roi_b", "median"),
        roi_b_mean=("roi_b", "mean"), pnl_b=("pnl_b", "sum"), stake_b=("stake_b", "sum"),
        share_profitable_b=("roi_b", lambda s: float((s > 0).mean()))).reset_index()
    dec["roi_b_pooled"] = dec["pnl_b"] / dec["stake_b"]
    lo, hi = [], []
    for k in dec["decile_a"]:
        v = ev.loc[ev["decile_a"] == k, "roi_b"].to_numpy()
        m = [np.median(v[rng.integers(0, len(v), len(v))]) for _ in range(300)]
        lo.append(float(np.percentile(m, 2.5)))
        hi.append(float(np.percentile(m, 97.5)))
    dec["roi_b_median_lo"], dec["roi_b_median_hi"] = lo, hi
    dec.drop(columns=["stake_b", "pnl_b"]).to_csv(C.OUTPUTS / "skill_persistence_deciles.csv", index=False)
    (C.OUTPUTS / "skill_persistence.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))
    print(dec.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
