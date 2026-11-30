"""Stage 4: LLM topic labels with a disk cache.

Sub-commands
  prepare   build label units and write batches of units not yet in the cache
  api       label uncached units through the Anthropic API (needs ANTHROPIC_API_KEY)
  ingest    validate raw model output (JSON lines) and merge it into the cache
  apply     write data/work/market_labels.parquet (market -> label)
  check     agreement with the platform-derived category (consistency, not validation)
  sample    draw the 300-market human-validation sample (human_label left empty)
  score     score the cache against the human labels, once they are filled in

The cache (data/labels/topic_labels.csv) is committed, so reruns cost nothing.
Labels come from titles and questions only; the platform's tags are not shown
to the model.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmskill import config as C  # noqa: E402
from pmskill import labeling as L  # noqa: E402

BATCH_DIR = C.WORK / "label_batches"
RAW_DIR = C.WORK / "labels_raw"
UNITS = C.WORK / "label_units.parquet"
MIN_FILLS = 50          # stand-alone events below this and outside the price sample stay unlabelled
API_MODEL = "claude-haiku-5-5"
PROMPT_VERSION = "v1"


def read_cache() -> dict[str, dict]:
    if not L.CACHE_PATH.exists():
        return {}
    with L.CACHE_PATH.open() as f:
        return {r["unit_id"]: r for r in csv.DictReader(f)}


def write_cache(cache: dict[str, dict]) -> None:
    cols = ["unit_id", "category", "resolution_type", "numeric_threshold", "geo_scope",
            "model", "prompt_version", "labelled_on"]
    with L.CACHE_PATH.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for k in sorted(cache):
            w.writerow({c: cache[k].get(c, "") for c in cols})


def prepare(batch_size: int) -> None:
    con = C.duck()
    unit = L.unit_sql()
    con.sql(f"""
        create temp table mv as
        select market_id, count(*) as n_fills from read_parquet('{C.FILLS}/*.parquet') group by 1
    """)
    con.sql(f"""
        copy (
          with m as (
            select m.*, {unit} as unit_id, coalesce(mv.n_fills, 0) as n_fills,
                   (m.market_id in (select market_id from '{C.WORK}/snapshots.parquet')) as in_sample
            from '{C.WORK}/markets.parquet' m left join mv using (market_id)
          ),
          ev as (
            select unit_id, event_id, any_value(event_title) as title, sum(n_fills) as n_fills,
                   max(in_sample::int) as in_sample,
                   list(question order by n_fills desc)[1:3] as qs
            from m group by 1, 2
          ),
          u as (
            select unit_id, sum(n_fills) as n_fills, max(in_sample) as in_sample,
                   count(*) as n_events,
                   list(title order by n_fills desc) filter (title is not null)[1:5] as titles,
                   arg_max(qs, n_fills) as qs
            from ev group by 1
          )
          select unit_id, n_fills, in_sample, n_events,
                 left(case when unit_id like 'S:%'
                           then 'series ' || substr(unit_id, 3) || ': ' || array_to_string(titles, '; ')
                           else coalesce(titles[1], '') end, 260)
                 || ' || ' || left(coalesce(array_to_string(qs, ' | '), ''), 240) as text
          from u
          where n_fills > 0 and (unit_id like 'S:%' or in_sample = 1 or n_fills >= {MIN_FILLS})
          order by hash(unit_id)
        ) to '{UNITS}' (format parquet)""")
    rows = con.sql(f"select unit_id, text from '{UNITS}'").fetchall()
    cache = read_cache()
    todo = [(u, t.replace("\n", " ")) for u, t in rows if u not in cache]
    BATCH_DIR.mkdir(exist_ok=True)
    RAW_DIR.mkdir(exist_ok=True)
    for old in BATCH_DIR.glob("batch_*.txt"):
        old.unlink()
    for i in range(0, len(todo), batch_size):
        with (BATCH_DIR / f"batch_{i // batch_size:03d}.txt").open("w") as f:
            for u, t in todo[i : i + batch_size]:
                f.write(f"{u} => {t}\n")
    print(f"units: {len(rows):,}; cached: {len(rows) - len(todo):,}; to label: {len(todo):,} "
          f"in {-(-len(todo) // batch_size)} batches")


def ingest(model: str) -> None:
    cache = read_cache()
    units = {u for (u,) in C.duck().sql(f"select unit_id from '{UNITS}'").fetchall()}
    bad = new = unknown = 0
    today = dt.date.today().isoformat()
    for p in sorted(RAW_DIR.glob("*.jsonl")):
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            d = L.parse_line(line)
            if d is None:
                bad += 1
                continue
            if d["unit_id"] not in units:
                unknown += 1
                continue
            if d["unit_id"] not in cache:
                new += 1
                cache[d["unit_id"]] = {**d, "model": model, "prompt_version": PROMPT_VERSION,
                                       "labelled_on": today}
    write_cache(cache)
    print(f"cache: {len(cache):,} units (+{new}); rejected lines: {bad}; unknown ids: {unknown}; "
          f"still missing: {len(units - set(cache)):,}")


def api(batch_size: int) -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set; use the cached labels or label batches by hand.")
    import anthropic

    client = anthropic.Anthropic()
    system = L.PROMPT_PATH.read_text()
    RAW_DIR.mkdir(exist_ok=True)
    for p in sorted(BATCH_DIR.glob("batch_*.txt")):
        out = RAW_DIR / (p.stem + ".jsonl")
        if out.exists():
            continue
        msg = client.messages.create(
            model=API_MODEL, max_tokens=16000, temperature=0, system=system,
            messages=[{"role": "user", "content": p.read_text()}],
        )
        out.write_text("".join(b.text for b in msg.content if b.type == "text"))
        print(p.name, "done", flush=True)
    ingest(API_MODEL)


def apply() -> None:
    con = C.duck()
    con.sql(f"""
        copy (
          select m.market_id, m.event_id, {L.unit_sql()} as unit_id,
                 coalesce(l.category, 'unlabelled') as category,
                 l.resolution_type, l.numeric_threshold::boolean as numeric_threshold, l.geo_scope
          from '{C.WORK}/markets.parquet' m
          left join read_csv('{L.CACHE_PATH}', header = true, all_varchar = true) l
            on l.unit_id = {L.unit_sql()}
        ) to '{C.WORK}/market_labels.parquet' (format parquet)""")
    con.sql(f"""select category, count(*) as markets
                from '{C.WORK}/market_labels.parquet' group by 1 order by 2 desc""").show()


def check() -> None:
    """Consistency with the census's platform-derived category (not human validation)."""
    con = C.duck()
    m = " ".join(f"when '{k}' then '{v}'" for k, v in L.TO_CENSUS.items())
    base = f"""select l.category, case l.category {m} end as mapped, k.census_category
               from '{C.WORK}/market_labels.parquet' l join '{C.WORK}/markets.parquet' k using (market_id)
               where l.category not in ('unlabelled', 'other')
                 and l.market_id in (select market_id from '{C.WORK}/snapshots.parquet')"""
    tot = con.sql(f"select count(*), avg((mapped = census_category)::int) from ({base})").fetchall()[0]
    per = con.sql(f"""select category, count(*), avg((mapped = census_category)::int)
                      from ({base}) group by 1 order by 2 desc""").fetchall()
    cov = con.sql(f"""select count(*), sum((category = 'unlabelled')::int), sum((category = 'other')::int)
                      from '{C.WORK}/market_labels.parquet'
                      where market_id in (select market_id from '{C.WORK}/snapshots.parquet')""").fetchall()[0]
    cache = read_cache()
    out = {"what": "share of sample markets whose LLM topic maps onto the platform-derived coarse category "
                   "in the trade census (7 classes). The model never saw the platform's tags. This is a "
                   "consistency check, not human validation.",
           "units_labelled": len(cache), "models": sorted({v["model"] for v in cache.values()}),
           "sample_markets": int(cov[0]), "sample_markets_unlabelled": int(cov[1]),
           "sample_markets_other": int(cov[2]),
           "markets_compared": int(tot[0]), "agreement": float(tot[1]),
           "by_category": {c: {"n": int(n), "agreement": float(a)} for c, n, a in per},
           "human_validation": "pending human validation"}
    (C.OUTPUTS / "label_consistency.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "by_category"}, indent=2))


def sample(n: int) -> None:
    out = C.LABELS / "validation_sample.csv"
    if out.exists():
        sys.exit(f"{out} exists; not overwriting a file that may hold human labels.")
    con = C.duck()
    con.sql(f"select setseed({(C.SEED % 1000) / 1000})")
    rows = con.sql(f"""
        with s as (
          select distinct m.market_id, m.question, m.event_title, l.category
          from '{C.WORK}/snapshots.parquet' x
          join '{C.WORK}/markets.parquet' m using (market_id)
          join '{C.WORK}/market_labels.parquet' l using (market_id)
          where l.category <> 'unlabelled'
        ),
        r as (
          select *, row_number() over (partition by category order by hash(market_id, {C.SEED})) as k,
                 count(*) over (partition by category) as n_cat
          from s
        ),
        k as (select count(distinct category) as n_c from s)
        select market_id, question, event_title, category, n_cat
        from r, k where r.k <= ceil({n} * 1.0 / k.n_c)
        order by hash(market_id, {C.SEED} + 1) limit {n}
    """).fetchall()
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["market_id", "question", "event_title", "human_label", "notes"])
        for mid, q, t, _c, _n in rows:
            w.writerow([mid, q, t, "", ""])
    # the model's label is kept in a separate file so the reviewer labels blind
    with (C.LABELS / "validation_sample_model_labels.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["market_id", "model_label", "stratum_size"])
        for mid, _q, _t, c, ncat in rows:
            w.writerow([mid, c, ncat])
    print(f"wrote {len(rows)} markets to {out} (human_label empty)")


def score() -> None:
    import numpy as np

    h = {r["market_id"]: r["human_label"].strip() for r in csv.DictReader((C.LABELS / "validation_sample.csv").open())}
    m = list(csv.DictReader((C.LABELS / "validation_sample_model_labels.csv").open()))
    pairs = [(h[r["market_id"]], r["model_label"], float(r["stratum_size"])) for r in m if h.get(r["market_id"])]
    out = {"status": "pending human validation", "n_labelled": len(pairs), "n_sample": len(m)}
    if pairs:
        bad = sorted({a for a, _, _ in pairs} - set(L.CATEGORIES))
        if bad:
            sys.exit(f"human_label values not in the taxonomy: {bad}")
        hum = np.array([a for a, _, _ in pairs])
        mod = np.array([b for _, b, _ in pairs])
        acc = float((hum == mod).mean())
        cats = sorted(set(hum) | set(mod))
        pe = sum(float((hum == c).mean()) * float((mod == c).mean()) for c in cats)
        per = {}
        for c in cats:
            tp = int(((hum == c) & (mod == c)).sum())
            per[c] = {"precision": tp / max(int((mod == c).sum()), 1) if (mod == c).any() else None,
                      "recall": tp / max(int((hum == c).sum()), 1) if (hum == c).any() else None,
                      "n_human": int((hum == c).sum()), "n_model": int((mod == c).sum())}
        out.update({"status": "validated" if len(pairs) == len(m) else "partially validated",
                    "accuracy": acc, "cohens_kappa": (acc - pe) / (1 - pe) if pe < 1 else None,
                    "per_category": per,
                    "note": "sample is stratified by model label; accuracy is the unweighted sample accuracy"})
    (C.OUTPUTS / "label_validation.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "per_category"}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "api", "ingest", "apply", "check", "sample", "score"])
    ap.add_argument("--batch-size", type=int, default=300)
    ap.add_argument("--model", default="claude-haiku (in-session batches)")
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    {"prepare": lambda: prepare(a.batch_size), "api": lambda: api(a.batch_size),
     "ingest": lambda: ingest(a.model), "apply": apply, "check": check, "sample": lambda: sample(a.n),
     "score": score}[a.cmd]()
