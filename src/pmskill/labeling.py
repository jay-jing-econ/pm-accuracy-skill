"""Topic labels: units, prompt, cache.

The label unit is a recurring series where the platform groups events into one
(e.g. `nba-2026`, `btc-up-or-down-hourly`) and otherwise a single event. Every
market inherits its unit's label. The model sees titles and questions only -
not the platform's own tags - so the platform's coarse category stays an
independent consistency check.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import config as C

PROMPT_PATH = C.LABELS / "prompt.md"
CACHE_PATH = C.LABELS / "topic_labels.csv"
CATEGORIES = [
    "us_elections", "us_politics", "world_politics", "geopolitics",
    "economy_markets", "crypto_prices", "crypto_industry", "sports", "esports",
    "tech_science", "culture_media", "weather_climate", "other",
]
RES_TYPES = ["scheduled", "deadline", "other"]
GEO = ["us", "non_us", "global"]
# many-to-one map onto the census's platform-derived category, used only for
# the consistency check (never as an input to the labels)
TO_CENSUS = {
    "us_elections": "Politics", "us_politics": "Politics", "world_politics": "Politics",
    "geopolitics": "Politics", "economy_markets": "Finance", "crypto_prices": "Crypto",
    "crypto_industry": "Crypto", "sports": "Sports", "esports": "Sports",
    "tech_science": "Tech", "culture_media": "Culture", "weather_climate": "Weather",
}
PRETTY = {
    "us_elections": "US elections", "us_politics": "US politics & policy",
    "world_politics": "World politics", "geopolitics": "Geopolitics",
    "economy_markets": "Economy & markets", "crypto_prices": "Crypto prices",
    "crypto_industry": "Crypto industry", "sports": "Sports", "esports": "Esports",
    "tech_science": "Tech & science", "culture_media": "Culture & media",
    "weather_climate": "Weather & climate", "other": "Other",
}


def unit_sql() -> str:
    """SQL expression for a market's label unit id."""
    return "case when series_id is not null then 'S:' || series_id else 'E:' || event_id end"


def parse_line(line: str) -> dict | None:
    """Validate one model output line; return None if it is not usable."""
    try:
        d = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(d, dict) or "id" not in d:
        return None
    if d.get("c") not in CATEGORIES or d.get("r") not in RES_TYPES or d.get("g") not in GEO:
        return None
    if not isinstance(d.get("n"), bool):
        return None
    return {"unit_id": str(d["id"]), "category": d["c"], "resolution_type": d["r"],
            "numeric_threshold": d["n"], "geo_scope": d["g"]}
