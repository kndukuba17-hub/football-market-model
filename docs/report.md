# Pricing a football market honestly

**Kaycee Ndukuba** · 25,261 matches · six leagues · 2014/15 → 2024/25

---

## For the non-technical reader, in four sentences

A bookmaker's prices do not add up to 100% — the extra is their fee. Before you can ask
whether a price is *right*, you have to take that fee out, and there are three common ways
to do it that nobody usually compares. I compared them on eleven seasons of real matches
and found that the method almost everyone uses is **two and a half times worse** at the
one thing that matters for pricing: whether "30%" really happens 30% of the time. I also
built a model, measured it properly against the market, and it lost — which is reported
here as the result rather than hidden.

---

## 1. The problem

Three outcomes, three prices. Convert each to a probability and they sum to more than one:

```
Man United 1.60   Draw 4.20   Fulham 5.25
  → 0.625         0.238        0.190      = 1.053
```

That 5.3% is the **overround**. Across this dataset the mean closing overround is **2.53%**
— thin, because the closing prices come from Pinnacle, who run a low-margin model.

Removing it is not cosmetic. The probabilities you get out drive every downstream decision:
what to quote, when to move, how much to accept, whether a bet is worth taking.

## 2. Three ways to remove the margin

| Method | Assumption | Effect |
|---|---|---|
| **Multiplicative** | margin loads *proportionally* | the default in most tutorials |
| **Additive** | margin loads *equally in absolute terms* | lengthens favourites, shortens longshots |
| **Shin (1992)** | margin compensates for informed money | more margin on longshots |

Measured over the full sample:

| | Brier ↓ | Log loss ↓ | **ECE ↓** |
|---|---:|---:|---:|
| Multiplicative | 0.58335 | 0.97947 | 0.00507 |
| **Additive** | **0.58326** | **0.97933** | **0.00198** |
| Shin | 0.58328 | 0.97934 | 0.00268 |

**Read this carefully.** Brier and log loss barely separate them — if you only reported
those, you would conclude the choice does not matter. Expected calibration error separates
them by **2.5×**. Brier mixes discrimination and calibration together; ECE isolates the
part that prices a market. The headline metric hid the finding.

**What it means commercially:** if your probabilities feed a staking rule, an
expected-value filter or an automated price move, multiplicative de-vigging introduces a
systematic bias you will never see in an accuracy report.

## 3. Benchmarking without fooling yourself

Two rules, both of which are routinely broken:

**Train only on the past.** Ten expanding folds — fit on everything before the fold,
predict the fold. A random split lets a May result inform a September prediction.

**Shift before you roll.** A rolling form average that includes the current match has seen
the answer. In this codebase `shift(1)` happens before `.rolling()` in exactly one place,
[`src/features.py`](../src/features.py), so it cannot be forgotten.

**Benchmark against the closing price.** Not the opening price, and not your own profit.
The evidence that this matters is in the data: the closing line scores **0.5860** and the
opening line **0.5877**. The market measurably sharpens in the hours before kick-off, so
beating the open proves nothing.

## 4. The model lost

| | Brier ↓ | Log loss ↓ | ECE ↓ | Accuracy |
|---|---:|---:|---:|---:|
| Market (closing) | **0.5860** | **0.9837** | 0.0026 | **52.2%** |
| Model | 0.6119 | 1.0213 | 0.0060 | 49.0% |

- **Closing line value: −0.21% mean**, 47.3% of selections beating the close, over 16,420
  bets. A genuine edge shows as consistently positive CLV. This is consistently zero.
- **Flat-stake return: −3.82% ± 0.85%** — within touching distance of simply paying margin.

The model is *well calibrated* (ECE 0.0060) and it is not broken. It is just not better
informed than a market with thousands of participants and team-news access.

**This is the honest outcome and it is the point.** Anyone can produce a backtest that
beats a closing line; it almost always means a leak or too few bets. A trading desk is
better served by someone who can prove an edge is absent than by someone who believes in
one that isn't there.

## 5. The bias everyone still quotes has gone

| Implied band | Implied mean | Actual | n |
|---|---:|---:|---:|
| 0.00–0.10 | 0.0743 | **0.0751** | 1,358 |
| 0.10–0.20 | 0.1579 | 0.1476 | 6,441 |
| 0.20–0.35 | 0.2780 | 0.2684 | 24,281 |
| 0.35–0.50 | 0.4206 | 0.4110 | 8,935 |
| 0.50–0.70 | 0.5875 | 0.5806 | 6,170 |
| 0.70–1.00 | 0.7823 | 0.7696 | 2,075 |

Classic favourite–longshot bias says longshots are overbet and should *under*-deliver most.
Here they under-deliver **least** — the 0–10% band actually comes in slightly above its
margin-inclusive implied probability. Against a sharp book the effect has been priced out.

**Commercially:** a product built on the textbook bias would be trading on something that
is no longer there. Re-measuring an assumption on current data is cheap; discovering it in
production is not.

## 6. What I would do next

1. **Per-book and per-league margin curves.** 2.53% is a Pinnacle number. A recreational
   book at 7% will show a very different, probably exploitable, shape.
2. **Price moves as a feature.** The open→close drift is informative and this model ignores it.
3. **Correlated multiples.** Same-match legs are not independent; pricing them by
   multiplying is wrong in a direction that costs the book money.
4. **Calibration monitoring in production.** Reliability drifts. Alert on ECE by segment,
   not on accuracy.

---

### Limitations, stated plainly

- Closing odds are Pinnacle only; conclusions about "the market" are conclusions about a
  sharp book.
- Features are team form and shot volume. No team news, no injuries, no lineups, no xG.
- Six European leagues. Thinner markets will behave differently.
- 16,420 evaluated selections is a reasonable sample for CLV but will not detect an edge
  smaller than roughly 1%.
