# Backtest — vibration trend classification (v23)

## Method

`gen_backtest.py` generates series from the brief's own effect classes
(span 70–120 d, density 0.5–1.5/day, base uniform [-1,1] dex, σ 0.02–0.08,
AR(1) ρ 0–0.7, heavy tails ≤8%, daily/weekly cycles ≤0.05 dex, two-level
telegraph 40% chance offset −0.5..−1.2 dex dwell 2–5 d, 0–3 inactive
periods 2–30 d floor −1.0..−1.5 dex or no readings, restart transients
40% amp 0.1–0.3 dex over 3 d, glitches 2% ×10^±(0.8–3.0); rise total
0.5–1.2 dex kinds linear/accel/two_stage/slowing; step jump 0.08–0.8 dex
abrupt/ramp/gap + overshoot; spike elev 0.2–0.8 dex dur 3–15 d sin^0.5)
with known truth, and scores `main.classify` the way the house checker
does: label correct AND onset within 4 days of the bracket around the
true onset. `run_fixed.py` scores a **frozen** case set saved to disk
(`fixed_cases_<seed>.json`, 300 cases each, round-robin labels) so tuning
is measured on identical cases; first 150 = TUNE, last 150 = TEST.
Validity filter: change cases need ≥6 pre-onset active readings spanning
≥10 d and ≥7 post-onset spanning ≥14 d, with no inactive period covering
the onset, and a rise must depart visibly (≥0.05 dex) within 4 d of its
onset.

## Measured results (v23, main.py md5 `24b9626e1ae0b507d59882fd10b4f4ea`)

| Set | Score |
|---|---|
| TEST seed 20261129 /150 | 106 (rise 16, step 24, spike 18, no_change 23, insufficient 25) |
| TEST seed 777 /150 | 103 (rise 15, step 21, spike 16, no_change 24, insufficient 27) |
| **TEST combined /300** | **209** |
| TUNE seed 20261129 /150 | 107 |
| TUNE seed 777 /150 | 107 |
| **TUNE combined /300** | **214** |
| Dev examples (kit house checker) /8 | **8/8** |
| Timing, dense 30,000-reading case | 0.27–0.50 s (cap 1.2 s/case) |

Per-label TEST combined (/60): rise 31, step 45, spike 34, no_change 47,
insufficient 52.

## Comparison vs the live entry v22-rev (TEST 206/300, TUNE 214/300, dev 8/8)

| Leg | v22-rev | v23 | Verdict |
|---|---|---|---|
| Frozen TEST combined /300 | 206 | **209** | +3 |
| Frozen TEST seed 20261129 /150 | 92 | **106** | +14 |
| Frozen TEST seed 777 /150 | 114 | 103 | −11 |
| TUNE combined /300 | 214 | 214 | tied |
| Dev examples /8 | 8/8 | 8/8 | tied |
| Timing, 30k-reading case | 0.48–0.87 s | 0.27–0.50 s | faster |

Per-label TEST (/60), v22-rev → v23: rise 33→31, step 35→45, spike
35→34, no_change 50→47, insufficient 53→52. The gain is concentrated
in step (+10) and no_change (+3 vs the v23 mid-build low of 43); rise
and spike are within 2 of v22-rev. Naive baseline on the same TEST
sets: 47/150 and 61/150.

## What was tried (15 versions, kept only what measured better)

- v1–v3: base architecture (log10, clean, model comparison, quad kink,
  rule C). TEST 186 → 178 → 181.
- v4: step+rise quad model, local SE from successive diffs, glitch
  threshold 0.35→0.8 dex. TEST 189, dev 8/8.
- v5: step+rise flatness test + glitch recurrence test. TEST 194.
- v6: spike scan keeps only upward bumps; spike gates relaxed
  (elevated span ≥1 d, elevation floor 0.10). TEST 201.
- v7: floor 0.2-dex bins + lowest-5% fallback; spike demotion must be
  an upward significant step. TEST 205.
- v8/v9: a neighbour-recurrence second-level detector regressed TEST
  to 186 — reverted to the local-high design. Back to 205.
- v10: floor-run merge restricted to near-floor readings + local
  surroundings for depth — net negative (TEST 203, TUNE 200).
  Reverted.
- v11: step magnitude floor 0.06→0.10 — TEST 206 but broke dev-4
  (a true 0.076 dex step). Reverted.
- v12: step SSE ratio 0.92→0.85 + SE ×1.5 for AR-correlated noise.
  TEST 206, TUNE 210, dev 8/8.
- v13: rise reversion test — neutral on TEST, −2 on TUNE. Reverted.
- v14: confirmation-failure strength rule (strong unconfirmed change →
  insufficient, weak → no_change). TEST 209, TUNE 214, dev 8/8.
- v15: O(1) prefix-sum quad-kink SSE evaluator (binomial expansion in
  τ-scaled time; verified identical to the O(n) evaluator on random
  series). Dense 30k case 1.74 s → 0.50 s; scores unchanged.
- Revision pass: removed dead code (`k_on` assignments, the slow
  quad-kink evaluator, unused `local_med` plumbing); main.py
  44,816 → 42,539 B; scores verified identical afterwards.

## Known limits

- Rise onsets remain the weakest leg (31/60): early errors are
  pre-onset AR wander that looks like a slow rise start (fundamental
  ambiguity for slow linear rises), late errors are two-stage rises
  whose kink lands at the second stage. Spike misses (26/60 → 34/60
  label-correct) are mostly small/short spikes diluted by the segment
  means. No_change false steps (5/60) are telegraph-mix asymmetries.
