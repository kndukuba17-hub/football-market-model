"""Charts for the report. Dark, high-contrast, readable at a glance."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F                                   # noqa: E402
import market as M                                     # noqa: E402
import backtest as B                                   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "images"; IMG.mkdir(exist_ok=True)
PINK, DIM, INK, BG = "#FF2E88", "#8B8B96", "#F3F3F6", "#0B0B11"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": DIM, "ytick.color": DIM,
    "axes.edgecolor": "#2A2A33", "grid.color": "#1C1C24", "font.size": 11,
})


def main() -> None:
    raw = pd.read_csv(ROOT / "data" / "matches.csv")
    d, feats = F.build(raw)
    d = d.dropna(subset=B.ODDS_CLOSE + B.ODDS_OPEN).reset_index(drop=True)
    y = d["y"].to_numpy(); close = d[B.ODDS_CLOSE].to_numpy(float)
    res = json.loads((ROOT / "docs" / "results.json").read_text())
    p_mkt = M.DEVIG[res["best_devig"]](close)
    preds, mask = B.walk_forward(d, feats)
    ym, pm, mk = y[mask], preds[mask], p_mkt[mask]

    # 1 ── reliability -----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "--", color="#3A3A45", lw=1.2, label="perfect calibration")
    for p, lab, col in ((mk, "market (closing)", PINK), (pm, "model", "#5BC8F5")):
        x, yy, w = M.reliability(p, ym, bins=12)
        ax.plot(x, yy, "o-", color=col, lw=2, ms=6, label=lab)
    ax.set_xlabel("predicted probability"); ax.set_ylabel("observed frequency")
    ax.set_title("Does a stated probability happen that often?", color=INK, pad=14)
    ax.legend(facecolor=BG, edgecolor="#2A2A33", labelcolor=INK)
    ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(IMG / "calibration.png", dpi=150); plt.close(fig)

    # 2 ── favourite–longshot ----------------------------------------------------
    fl = res["favourite_longshot"]
    fig, ax = plt.subplots(figsize=(8, 5))
    xs = [r["implied_mean"] for r in fl]; ys = [r["actual_rate"] for r in fl]
    ns = [r["n"] for r in fl]
    ax.plot([0, .85], [0, .85], "--", color="#3A3A45", lw=1.2, label="fair (actual = implied)")
    ax.scatter(xs, ys, s=[max(40, n / 60) for n in ns], color=PINK, zorder=3,
               label="price band (size = sample)")
    for r in fl:
        ax.annotate(f'n={r["n"]:,}', (r["implied_mean"], r["actual_rate"]),
                    textcoords="offset points", xytext=(8, -12), color=DIM, fontsize=8)
    ax.set_xlabel("implied probability from the closing price (margin included)")
    ax.set_ylabel("how often it actually happened")
    ax.set_title("Favourite–longshot bias: almost gone at a sharp book", color=INK, pad=14)
    ax.legend(facecolor=BG, edgecolor="#2A2A33", labelcolor=INK, loc="upper left")
    ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(IMG / "favourite_longshot.png", dpi=150); plt.close(fig)

    # 3 ── scoreboard ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.6))
    names = ["market\n(closing)", "market\n(opening)", "model"]
    vals = [res["market_close"]["brier"], res["market_open"]["brier"], res["model"]["brier"]]
    cols = [PINK, "#B3206A", "#5BC8F5"]
    bars = ax.bar(names, vals, color=cols, width=.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + .003, f"{v:.4f}", ha="center", color=INK, fontsize=11)
    ax.set_ylim(min(vals) - .02, max(vals) + .02)
    ax.set_ylabel("Brier score  (lower is better)")
    ax.set_title("The closing line is the thing to beat — and it wasn't beaten", color=INK, pad=14)
    ax.grid(alpha=.25, axis="y"); fig.tight_layout(); fig.savefig(IMG / "scoreboard.png", dpi=150); plt.close(fig)

    # 4 ── CLV distribution -------------------------------------------------------
    pick = pm.argmax(1); rows = np.arange(len(pm))
    took = d[B.ODDS_OPEN].to_numpy(float)[mask][rows, pick]
    got = close[mask][rows, pick]
    clv = (took / got - 1.0) * 100
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.hist(np.clip(clv, -12, 12), bins=60, color=PINK, alpha=.85)
    ax.axvline(0, color="#F3F3F6", lw=1.2, ls="--")
    ax.axvline(clv.mean(), color="#5BC8F5", lw=2, label=f"mean {clv.mean():+.2f}%")
    ax.set_xlabel("closing line value  (%)  — positive means we beat the closing price")
    ax.set_ylabel("bets")
    ax.set_title("Closing line value: centred on zero, not above it", color=INK, pad=14)
    ax.legend(facecolor=BG, edgecolor="#2A2A33", labelcolor=INK)
    ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(IMG / "clv.png", dpi=150); plt.close(fig)

    print("wrote", *(p.name for p in sorted(IMG.glob("*.png"))))


if __name__ == "__main__":
    main()
