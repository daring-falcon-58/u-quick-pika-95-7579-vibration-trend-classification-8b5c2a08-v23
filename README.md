# u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/daring-falcon-58/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08-v23/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/daring-falcon-58/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08-v23/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

**Vibration Trend Classification and Onset Estimation** — read an irregularly
sampled vibration series, identify its underlying trend
(`sustained_rise` / `step_stable` / `spike_recovery` / `no_change` /
`insufficient_data`) and estimate the start of any change. Python 3 stdlib
only, deterministic. One file: `main.py`.

## Methodology

**Formula.** Everything works in log10 amplitude, because every effect in
the brief is multiplicative.

1. **Clean.** *Glitches:* a reading deviating >0.8 dex from both neighbours
   while the neighbours agree (<0.2 dex), confirmed only if its level does
   NOT recur within 10 d — that separates a true glitch from a 1–2 reading
   operating-level dwell. *Floor stretches:* the lowest dense cluster
   (0.2-dex histogram, lowest-5% fallback); low runs merged across single
   near-floor readings; a run is floor when it is ≥0.7 dex deep and (≥6 d,
   or ≤3 low runs total and ≥1 d / ≥3 readings) and ≤35 d, with a
   pre-change-baseline guard (starts at index 0, >14 d, never recurs).
   *Restart transients:* readings ≤3 d after a floor-run end that exceed
   the 5–15 d-after median by >0.08 dex. *Second operating level:*
   run-based — low runs (≥0.4 dex below the local high level) spanning
   ≤8 d with sustained non-low readings within 10 d on either side;
   excluded from fits, still active.
2. **Rules A / B** on the active set (glitches count as active, floor
   does not): <15 active readings or active span <14 d →
   `insufficient_data`.
3. **Model comparison on the cleaned fit series via prefix sums:**
   null (constant) vs step (constant→constant) vs rise
   (constant→linear) vs spike (three means; elevated span measured on
   elevated readings) vs **step+rise** (step, then a quadratic rise in
   τ-scaled time τ∈[0,1] to avoid t³/t⁴ cancellation). Selection by BIC
   (p: step 3, rise 3, spike 5, step+rise 5) with gates: SSE < 0.92×
   null (0.85× for step — magnitude alone cannot separate a true 0.076
   dex step from a false 0.086 dex drift step, but the SSE ratio can)
   and shift > max(0.06 dex, 3.5·SE), where SE uses a local noise scale
   from successive differences, ×1.5 for AR-correlated noise.
4. **Shape verification with segment medians:** step↔rise switches only
   when the alternative is within 6 BIC; a spike needs elevation >0.10
   dex and recovery ≤0.6× elevation, else it demotes to a step (only if
   the resulting step is itself upward and significant). A step+rise
   whose [step, rise) segment climbs is spurious — it falls back to
   whichever simpler model fits best (a step case's post-step drift
   must not become a rise label).
5. **Rise onset by a global constant→quadratic kink fit** (coarse pass
   on a ≤800-point subsample, fine pass ±12 d on full data), with a
   4-day visibility constraint (the fitted curve must rise ≥0.035 dex
   within 4 d of the kink) and a confirmation-range restriction on
   coarse candidates (≥10 d pre, ≥14 d post). The kink SSE is evaluated
   in O(1) from prefix power sums (binomial expansion in τ-scaled
   time), so a dense 30,000-reading case finishes in ~0.5 s.
6. **Confirmation on the active set** (≥6 pre-onset readings spanning
   ≥10 d, ≥7 post-onset spanning ≥14 d). A fitted change that fails
   confirmation goes to the rule-C check; otherwise a *strong*
   unconfirmed change (SSE ratio <0.75 and magnitude >0.25 dex) is
   `insufficient_data` and a *weak* one is `no_change` — a genuine
   change always satisfies the confirmation margins, so a weak
   unconfirmed fit is a wander, not a change. **Rule C:** the trailing
   run of 2–5 elevated active readings at the very end, threshold
   max(0.15, 2·σ_diff) capped at 0.30, midpoint-to-end <7 d, with
   restart-transient and return-to-earlier-high-regime guards.

## Measured results

Blind test (kit's own house checker on the 8 public examples): **8/8**.
Frozen synthetic backtest (600 cases, two seeds, same harness as
`BACKTEST.md`): **TEST 209/300, TUNE 214/300** — vs the live entry
v22-rev's TEST 206/300, TUNE 214/300. Per-label TEST (/60): rise 31,
step 45, spike 34, no_change 47, insufficient 52. Timing on a dense
30,000-reading case: 0.27–0.50 s (cap 1.2 s/case).

## Usage

```
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Reads every `*.in` file (`{"timestamps": [...], "values": [...]}`) and
writes the matching `*.out` file (`{"label": ..., "onset_time": ...}`).
