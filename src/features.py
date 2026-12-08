"""Pre-match features.

Every rolling statistic is shifted before it is rolled. A rolling mean that includes the
current row has seen the result it is being asked to predict; the model looks excellent
in backtest and dies in production. This is the single most common way a football model
is quietly wrong, so it is done once, here, and nowhere else.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WINDOW = 8


def _long_form(df: pd.DataFrame) -> pd.DataFrame:
    """One row per team per match, so rolling form is computed per team."""
    home = df[["Date", "HomeTeam", "FTHG", "FTAG", "HS", "HST", "HC"]].copy()
    home.columns = ["Date", "Team", "GF", "GA", "Shots", "SoT", "Corners"]
    home["Home"] = 1
    away = df[["Date", "AwayTeam", "FTAG", "FTHG", "AS", "AST", "AC"]].copy()
    away.columns = ["Date", "Team", "GF", "GA", "Shots", "SoT", "Corners"]
    away["Home"] = 0
    out = pd.concat([home, away])
    out["idx"] = list(df.index) * 2
    return out.sort_values("Date")


def build(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    lf = _long_form(df)
    cols = ["GF", "GA", "Shots", "SoT", "Corners"]
    g = lf.groupby("Team", sort=False)
    for c in cols:
        # shift(1) FIRST: the window must end at the previous match, not include this one
        lf[f"r_{c}"] = g[c].transform(lambda s: s.shift(1).rolling(WINDOW, min_periods=3).mean())
    lf["played"] = g.cumcount()

    keep = ["idx", "Home", "played"] + [f"r_{c}" for c in cols]
    h = lf[lf.Home == 1][keep].set_index("idx").add_prefix("h_")
    a = lf[lf.Home == 0][keep].set_index("idx").add_prefix("a_")
    out = df.join(h).join(a)

    out["d_GF"] = out["h_r_GF"] - out["a_r_GF"]
    out["d_GA"] = out["h_r_GA"] - out["a_r_GA"]
    out["d_SoT"] = out["h_r_SoT"] - out["a_r_SoT"]
    out["d_Shots"] = out["h_r_Shots"] - out["a_r_Shots"]
    out["d_Corners"] = out["h_r_Corners"] - out["a_r_Corners"]
    out["y"] = out["FTR"].map({"H": 0, "D": 1, "A": 2})

    feats = ["d_GF", "d_GA", "d_SoT", "d_Shots", "d_Corners",
             "h_r_GF", "h_r_GA", "a_r_GF", "a_r_GA"]
    out = out.dropna(subset=feats + ["y"])
    out = out[(out["h_played"] >= 5) & (out["a_played"] >= 5)]   # need real form history
    return out.reset_index(drop=True), feats
