"""Walk-forward evaluation against the closing line.

Two rules decide whether a football backtest means anything:

1. Train only on the past. A random split leaks the future into the model and every
   number that follows is fiction.
2. Benchmark against the CLOSING price, not the opener and not your own profit. Short-run
   profit on a few thousand bets is mostly variance; beating the closing line is the only
   measure that survives a long enough sample.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F                                   # noqa: E402
import market as M                                     # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ODDS_CLOSE = ["PSCH", "PSCD", "PSCA"]
ODDS_OPEN = ["PSH", "PSD", "PSA"]


def walk_forward(d: pd.DataFrame, feats: list[str], folds: int = 10):
    """Expanding window: fit on everything before the fold, predict the fold."""
    n = len(d)
    edges = np.linspace(int(n * 0.35), n, folds + 1).astype(int)
    preds = np.full((n, 3), np.nan)
    for lo, hi in zip(edges[:-1], edges[1:]):
        tr, te = d.iloc[:lo], d.iloc[lo:hi]
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=2000, C=0.5, multi_class="multinomial"))
        model.fit(tr[feats], tr["y"])
        preds[lo:hi] = model.predict_proba(te[feats])
    mask = ~np.isnan(preds).any(axis=1)
    return preds, mask


def main() -> None:
    raw = pd.read_csv(ROOT / "data" / "matches.csv")
    d, feats = F.build(raw)
    d = d.dropna(subset=ODDS_CLOSE + ODDS_OPEN).reset_index(drop=True)
    y = d["y"].to_numpy()
    close = d[ODDS_CLOSE].to_numpy(float)
    open_ = d[ODDS_OPEN].to_numpy(float)

    results: dict = {"n_matches": int(len(d)),
                     "date_from": str(d.Date.min().date()),
                     "date_to": str(d.Date.max().date()),
                     "mean_overround_close": round(float(M.overround(close).mean()), 4)}

    # --- how much does the de-vig method matter? -----------------------------------
    devig_scores = {}
    for name, fn in M.DEVIG.items():
        p = fn(close)
        devig_scores[name] = {"brier": round(M.brier_multi(p, y), 5),
                              "log_loss": round(M.log_loss_multi(p, y), 5),
                              "ece": round(M.ece(p, y), 5)}
    results["devig_comparison"] = devig_scores
    best_devig = min(devig_scores, key=lambda k: devig_scores[k]["brier"])
    results["best_devig"] = best_devig

    p_market = M.DEVIG[best_devig](close)
    p_open = M.DEVIG[best_devig](open_)

    # --- the model ------------------------------------------------------------------
    preds, mask = walk_forward(d, feats)
    ym, pm, mk = y[mask], preds[mask], p_market[mask]

    results["model"] = {"brier": round(M.brier_multi(pm, ym), 5),
                        "log_loss": round(M.log_loss_multi(pm, ym), 5),
                        "ece": round(M.ece(pm, ym), 5),
                        "accuracy": round(float((pm.argmax(1) == ym).mean()), 4),
                        "n_eval": int(mask.sum())}
    results["market_close"] = {"brier": round(M.brier_multi(mk, ym), 5),
                               "log_loss": round(M.log_loss_multi(mk, ym), 5),
                               "ece": round(M.ece(mk, ym), 5),
                               "accuracy": round(float((mk.argmax(1) == ym).mean()), 4)}

    # --- does the opening price already know? (market efficiency) -------------------
    po = p_open[mask]
    results["market_open"] = {"brier": round(M.brier_multi(po, ym), 5),
                              "log_loss": round(M.log_loss_multi(po, ym), 5)}

    # --- closing line value: the only honest edge measure ---------------------------
    # For every selection the model prefers to the opening price, did the market move
    # toward us by the close? Beating the close is predictive of long-run profit.
    pick = pm.argmax(1)
    rows = np.arange(len(pm))
    took = open_[mask][rows, pick]
    got = close[mask][rows, pick]
    clv = took / got - 1.0                     # >0 means we beat the closing price
    results["clv"] = {"mean_pct": round(float(clv.mean() * 100), 4),
                      "median_pct": round(float(np.median(clv) * 100), 4),
                      "share_positive": round(float((clv > 0).mean()), 4),
                      "n_bets": int(len(clv))}

    # --- flat-stake return at the closing price -------------------------------------
    win = (pick == ym).astype(float)
    pnl = win * got - 1.0
    results["flat_stake"] = {"roi_pct": round(float(pnl.mean() * 100), 3),
                             "n": int(len(pnl)),
                             "std_err_pct": round(float(pnl.std(ddof=1) / np.sqrt(len(pnl)) * 100), 3)}

    # --- favourite-longshot bias ----------------------------------------------------
    imp = M.implied(close)[mask]
    bands = [(0.0, .1), (.1, .2), (.2, .35), (.35, .5), (.5, .7), (.7, 1.0)]
    fl = []
    oh = np.zeros_like(mk); oh[np.arange(len(ym)), ym] = 1.0
    for lo, hi in bands:
        m = (imp.ravel() > lo) & (imp.ravel() <= hi)
        if m.sum() < 50:
            continue
        fl.append({"band": f"{lo:.2f}-{hi:.2f}",
                   "implied_mean": round(float(imp.ravel()[m].mean()), 4),
                   "actual_rate": round(float(oh.ravel()[m].mean()), 4),
                   "n": int(m.sum())})
    results["favourite_longshot"] = fl

    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
