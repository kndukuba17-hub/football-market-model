# Football Market Model & Calibration Toolkit

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-walk--forward-orange)
![Data](https://img.shields.io/badge/Matches-25%2C261%20real-green)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

Pricing, de-vigging and **honestly benchmarking** football match probabilities against the
closing line, on **25,261 real matches** across six European leagues and eleven seasons.

> **The question this answers:** not "can I find a winning bet", but "is my price honest,
> and how would I know?" That is the question a trading desk actually has to answer every day.

---

## Headline result — the market won, and that is the finding

| | Brier ↓ | Log loss ↓ | ECE ↓ | Accuracy |
|---|---:|---:|---:|---:|
| **Market — closing price** | **0.5860** | **0.9837** | 0.0026 | **52.2%** |
| Market — opening price | 0.5877 | 0.9863 | — | — |
| My model (walk-forward) | 0.6119 | 1.0213 | 0.0060 | 49.0% |

- The **closing line beats the opening line** (0.5860 vs 0.5877). The market genuinely
  learns between the two, which is why the close — not the open — is the benchmark.
- My model does **not** beat it. Closing line value came out at **−0.21%** mean, with only
  **47.3%** of selections beating the closing price. Flat-stake return was
  **−3.82% ± 0.85%**, consistent with paying the margin.
- **This is reported as the result, not buried.** A football model that claims to beat a
  sharp closing line over 16,000 bets is almost always leaking data or under-sampling.

![scoreboard](images/scoreboard.png)

---

## The findings that are actually useful

### 1. How you remove the margin changes the answer

A price list sums to more than 1. That excess is the bookmaker's margin, and the method
used to strip it is usually picked by habit. Measured over 25,261 matches:

| De-vig method | Brier ↓ | Log loss ↓ | **ECE ↓** |
|---|---:|---:|---:|
| Multiplicative (the default everyone uses) | 0.58335 | 0.97947 | 0.00507 |
| **Additive** | **0.58326** | **0.97933** | **0.00198** |
| Shin (insider-trading model) | 0.58328 | 0.97934 | 0.00268 |

Discrimination barely moves. **Calibration error moves by 2.5×.** If the number feeds a
threshold, a stake size or an expected-value calculation, multiplicative de-vigging is
quietly the worst of the three — and it is the one in most tutorials.

### 2. The favourite–longshot bias has essentially gone

The textbook result is that longshots are systematically overbet. Against Pinnacle's
closing prices that is no longer visible:

| Implied band | Implied mean | Actually happened | n |
|---|---:|---:|---:|
| 0.00–0.10 | 0.0743 | **0.0751** | 1,358 |
| 0.10–0.20 | 0.1579 | 0.1476 | 6,441 |
| 0.20–0.35 | 0.2780 | 0.2684 | 24,281 |
| 0.35–0.50 | 0.4206 | 0.4110 | 8,935 |
| 0.50–0.70 | 0.5875 | 0.5806 | 6,170 |
| 0.70–1.00 | 0.7823 | 0.7696 | 2,075 |

Every band under-delivers against the *margin-inclusive* implied probability — that gap
**is** the margin. But the longest shots under-deliver *least*, the reverse of the classic
bias. A strategy built on the textbook version would be trading on an effect that a sharp
book has already priced out.

![favourite longshot](images/favourite_longshot.png)

### 3. Mean closing overround: 2.53%

Thin, and it is why beating this market is hard. The same analysis on a recreational book
with a 7% margin would look very different — the toolkit takes any price source.

---

## Why this is built the way it is

**Walk-forward, never random split.** Ten expanding folds: train on everything before the
fold, predict the fold, never the reverse. A random split lets a June match inform a
September prediction and inflates every number downstream.

**Every rolling feature is shifted before it is rolled.** `shift(1)` then `.rolling()`, in
one place ([`src/features.py`](src/features.py)), so a form average cannot include the
result it is predicting. This is the most common silent failure in football modelling.

**Benchmarked on closing line value, not profit.** Short-run profit over a few thousand
bets is mostly variance. CLV is the measure that survives.

**Calibration reported alongside accuracy.** Accuracy says how often you were right. ECE
says whether "30%" means 30%. Only the second one prices a market.

![calibration](images/calibration.png)
![clv](images/clv.png)

---

## Reproduce it

```bash
pip install -r requirements.txt
python src/fetch_data.py     # ~26k matches from football-data.co.uk (free, no key)
python src/backtest.py       # writes docs/results.json
python src/figures.py        # writes images/*.png
```

Every number in this README is read from `docs/results.json`, which the backtest writes.
Nothing here is typed by hand.

## Tech Stack
Python · pandas · NumPy · scikit-learn (walk-forward `LogisticRegression`, `StandardScaler`) · Matplotlib · requests

## Repository Structure
```
├── README.md
├── requirements.txt
├── data/matches.csv              # cached results + opening and closing odds
├── src/
│   ├── fetch_data.py             # multi-league, multi-season download
│   ├── market.py                 # de-vigging (3 methods), Brier, log loss, ECE, reliability
│   ├── features.py               # leakage-safe rolling form
│   ├── backtest.py               # walk-forward evaluation -> docs/results.json
│   └── figures.py                # charts
├── docs/
│   ├── results.json              # every measured number
│   └── report.md                 # full write-up
└── images/                       # calibration, scoreboard, bias, CLV
```

## Data
[football-data.co.uk](https://www.football-data.co.uk/) — free historical results and
bookmaker odds. Premier League, Championship, Bundesliga, La Liga, Serie A, Ligue 1;
2014/15 → 2024/25. Closing prices are Pinnacle (`PSC*`), opening are Pinnacle (`PS*`).
