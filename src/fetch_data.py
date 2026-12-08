"""Pull historical match results and closing odds from football-data.co.uk.

The site publishes one CSV per division per season, free and without a key. We take the
divisions with the deepest odds coverage and keep only the columns we actually model on,
so the cached file stays small enough to commit.
"""
from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import pandas as pd
import requests

BASE = "https://www.football-data.co.uk/mmz4281"
# five leagues, enough volume to say something without being a toy
DIVS = ["E0", "E1", "D1", "SP1", "I1", "F1"]
SEASONS = [f"{y%100:02d}{(y+1)%100:02d}" for y in range(2014, 2025)]

# B365 = Bet365 opening-ish, PS/PSC = Pinnacle. The C-suffixed columns are CLOSING prices,
# which is the only honest benchmark: it is the market's last word before kick-off.
KEEP = ["Div", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR",
        "HS", "AS", "HST", "AST", "HC", "AC",
        "B365H", "B365D", "B365A", "PSH", "PSD", "PSA",
        "B365CH", "B365CD", "B365CA", "PSCH", "PSCD", "PSCA"]

OUT = Path(__file__).resolve().parents[1] / "data" / "matches.csv"


def fetch_one(season: str, div: str) -> pd.DataFrame | None:
    url = f"{BASE}/{season}/{div}.csv"
    try:
        r = requests.get(url, timeout=30)
        if r.status_code != 200 or len(r.content) < 500:
            return None
        df = pd.read_csv(io.BytesIO(r.content), encoding="latin-1", on_bad_lines="skip")
    except Exception as exc:                       # noqa: BLE001 - one bad file is not fatal
        print(f"  {div} {season}: {exc}", file=sys.stderr)
        return None
    df = df[[c for c in KEEP if c in df.columns]].copy()
    df["Season"] = season
    return df


def main() -> None:
    frames = []
    for season in SEASONS:
        for div in DIVS:
            df = fetch_one(season, div)
            if df is not None and len(df):
                frames.append(df)
                print(f"  {div} {season}: {len(df):>4} matches")
            time.sleep(0.15)                       # be polite to a free host
    if not frames:
        raise SystemExit("no data fetched")
    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=["FTR", "HomeTeam", "AwayTeam"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"\n{len(out):,} matches -> {OUT}")


if __name__ == "__main__":
    main()
