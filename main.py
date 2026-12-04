#!/usr/bin/env python3
"""Vibration trend classification — v23 fresh implementation.

Reads an irregularly sampled vibration series, identifies the underlying
trend (sustained_rise / step_stable / spike_recovery / no_change /
insufficient_data) and estimates the onset of any change.

Method (from the brief, first principles):
  * Work in log10 amplitude: every effect in the brief is multiplicative.
  * Clean: isolated 1-2 reading glitches (local block-median test),
    floor stretches (long low runs at the lowest dense cluster with an
    abrupt exit — inactive readings), second operating levels (short low
    runs sandwiched by sustained higher readings — active but excluded
    from fits), restart transients (brief elevation right after a floor
    stretch that decays within 3 d — excluded from fits).
  * Rules A/B on the active set (<15 active readings, or active span
    <14 d -> insufficient_data).
  * Model comparison on the cleaned fit series with prefix sums:
    null (constant) vs step (constant->constant) vs rise (constant->
    linear, slope >= 0) vs spike (constant->elevated->constant).
    Coarse grid + local fine refinement. Selection by BIC with a
    magnitude / significance gate, then shape verification with robust
    segment medians (a step that keeps climbing is a rise; a rise that
    flattens is a step; a spike must recover).
  * Rise onset refined by a local constant->quadratic kink fit.
  * Confirmation criteria (>=6 pre-onset active readings spanning
    >=10 d, >=7 post-onset spanning >=14 d); unconfirmed tail
    departures go through the rule-C check -> insufficient_data.
  * Rule C tail check before falling back to no_change.

Stdlib only, deterministic, O(n) scans with O(1) per candidate.
"""

import json
import math
import os
import statistics
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")

# debug hook: set main._DBG = True and classify() records internals here
_DBG = False
LAST_DBG = {}


# ---------------------------------------------------------------- helpers

def _median(xs):
    return statistics.median(xs)


def _prefix(ts, ys):
    """Prefix sums of 1, t, t^2, y, t*y (t already centred)."""
    n = len(ts)
    c = [0.0] * (n + 1)
    s1 = [0.0] * (n + 1)
    s2 = [0.0] * (n + 1)
    sy = [0.0] * (n + 1)
    sty = [0.0] * (n + 1)
    for i in range(n):
        t = ts[i]
        y = ys[i]
        c[i + 1] = c[i] + 1.0
        s1[i + 1] = s1[i] + t
        s2[i + 1] = s2[i] + t * t
        sy[i + 1] = sy[i] + y
        sty[i + 1] = sty[i] + t * y
    return c, s1, s2, sy, sty


def _seg_mean(sy, a, b):
    n = b - a
    if n <= 0:
        return 0.0
    return (sy[b] - sy[a]) / n


def _seg_sse(sy, s2y, a, b):
    """SSE of a constant fit on [a, b). Needs prefix sums of y and y^2."""
    n = b - a
    if n <= 0:
        return 0.0
    s = sy[b] - sy[a]
    q = s2y[b] - s2y[a]
    v = q - s * s / n
    return v if v > 0.0 else 0.0




# ---------------------------------------------------------------- classify

def classify(ts_in, vs_in):
    n_in = len(ts_in)
    if n_in == 0:
        return "insufficient_data", None
    pairs = sorted(zip(ts_in, vs_in))
    t = [p[0] for p in pairs]
    y = [math.log10(p[1]) if p[1] > 0 else -6.0 for p in pairs]
    n = len(t)
    if n < 15:
        return "insufficient_data", None

    # ---- block 75th percentiles (local HIGH level, O(n)) ----
    # The high level is what a second operating level drops below: in
    # a telegraph region the block median flips between the two levels,
    # but the 75th percentile of a block with any high readings tracks
    # the high level. Taking the max over +-2 blocks covers the series
    # edges. A monotone rise is protected by the run-span guard below
    # (its "low run" is the whole rising segment, far longer than 6 d).
    nb = min(32, max(6, n // 12))
    nblk = (n + nb - 1) // nb

    def _p75(xs):
        s = sorted(xs)
        return s[min(len(s) - 1, int(0.75 * len(s)))]

    bhi = []
    for b in range(nblk):
        seg = y[b * nb:min(n, (b + 1) * nb)]
        bhi.append(_p75(seg))

    def local_high(i):
        b = i // nb
        lo = max(0, b - 2)
        hi = min(nblk, b + 3)
        return max(bhi[lo:hi])

    # ---- glitch flag: a reading that deviates from BOTH neighbours ----
    # A glitch is an isolated 1-2 reading excursion: it disagrees with
    # the readings on both sides while those sides agree with each
    # other. A level switch or a step agrees with the readings on one
    # side (the new level persists), so it is never flagged. A 1-2
    # reading operating-level dwell looks identical locally, so a
    # candidate is confirmed as a glitch only if its level does NOT
    # recur within 10 d: a dwell's level comes back at the next dwell,
    # a glitch's level does not.
    glitch = [False] * n

    def _recurs(i, js):
        for j in js:
            if j < 0 or j >= n or j == i:
                continue
            if abs(t[j] - t[i]) <= 10.0 and abs(y[j] - y[i]) <= 0.15:
                return True
        return False

    for i in range(n):
        if i == 0:
            if (n >= 3 and abs(y[0] - y[1]) > 0.8
                    and abs(y[0] - y[2]) > 0.8
                    and abs(y[1] - y[2]) < 0.2
                    and not _recurs(0, range(1, min(n, 41)))):
                glitch[0] = True
        elif i == n - 1:
            if (n >= 3 and abs(y[-1] - y[-2]) > 0.8
                    and abs(y[-1] - y[-3]) > 0.8
                    and abs(y[-2] - y[-3]) < 0.2
                    and not _recurs(n - 1, range(max(0, n - 41), n - 1))):
                glitch[-1] = True
        else:
            if (abs(y[i] - y[i - 1]) > 0.8 and abs(y[i] - y[i + 1]) > 0.8
                    and abs(y[i - 1] - y[i + 1]) < 0.2
                    and not _recurs(i, range(max(0, i - 40),
                                            min(n, i + 41)))):
                glitch[i] = True
    for i in range(1, n - 2):
        # a 2-reading glitch: the pair agrees with each other but both
        # outer neighbours agree with each other at a different level
        if (not glitch[i] and not glitch[i + 1]
                and abs(y[i] - y[i - 1]) > 0.8
                and abs(y[i + 1] - y[i]) < 0.2
                and abs(y[i + 1] - y[i + 2]) > 0.8
                and abs(y[i - 1] - y[i + 2]) < 0.2
                and not _recurs(i, [j for j in range(max(0, i - 40),
                                                    min(n, i + 41))
                                     if j not in (i, i + 1)])):
            glitch[i] = True
            glitch[i + 1] = True

    # ---- floor stretches: lowest dense cluster, long low run, abrupt exit ----
    lo_y, hi_y = min(y), max(y)
    nbins = max(10, int((hi_y - lo_y) / 0.2) + 1)
    hist = [0] * nbins
    for v in y:
        hist[min(nbins - 1, int((v - lo_y) / 0.2))] += 1
    floor_level = None
    need = max(4, int(0.04 * n))
    for b in range(nbins):
        if hist[b] >= need:
            floor_level = lo_y + (b + 0.5) * 0.2
            break
    if floor_level is None:
        # short floor stretch: too few readings for a dense bin, but the
        # lowest readings still sit far below the overall median
        ys_sorted = sorted(y)
        k05 = max(3, int(0.05 * n))
        low05 = _median(ys_sorted[:k05])
        if _median(y) - low05 >= 0.7:
            floor_level = low05
    inactive = [False] * n
    if floor_level is not None:
        low = [v < floor_level + 0.35 for v in y]
        # merge runs split by a single non-low reading (floor noise)
        for _ in range(2):
            i = 1
            while i < n - 1:
                if low[i - 1] and low[i + 1] and not low[i]:
                    low[i] = True
                i += 1
        # collect maximal low runs first: a telegraph operating level
        # recurs many times with 2-5 d dwells, a floor stretch is one
        # of at most a few long low runs. Only long runs (>=6 d) count
        # as floor when low runs are numerous.
        runs = []
        i = 0
        while i < n:
            if not low[i]:
                i += 1
                continue
            j = i
            while j < n and low[j]:
                j += 1
            runs.append((i, j))
            i = j
        for (i, j) in runs:
            run_n = j - i
            run_span = t[j - 1] - t[i]
            surr = []
            for k in range(max(0, i - 40), i):
                if not low[k]:
                    surr.append(y[k])
            for k in range(j, min(n, j + 40)):
                if not low[k]:
                    surr.append(y[k])
            surr_med = _median(surr) if surr else floor_level + 1.0
            depth = surr_med - _median(y[i:j])
            is_floor = False
            if depth >= 0.7 and run_span <= 35.0:
                if run_span >= 6.0:
                    is_floor = True
                elif len(runs) <= 3 and (run_span >= 1.0 or run_n >= 3):
                    is_floor = True
            if is_floor:
                # a pre-change baseline is not a floor: it starts at the
                # very first reading, lasts > 14 d, and never recurs
                starts_at_zero = (i == 0)
                recurs = any(a >= j for (a, b) in runs)
                if starts_at_zero and run_span > 14.0 and not recurs:
                    is_floor = False
            if is_floor:
                for k in range(i, j):
                    inactive[k] = True

    # ---- active set; rules A / B ----
    act_idx = [i for i in range(n) if not inactive[i]]
    n_act = len(act_idx)
    if n_act < 15:
        return "insufficient_data", None
    span_act = t[act_idx[-1]] - t[act_idx[0]]
    if span_act < 14.0:
        return "insufficient_data", None

    # ---- restart transients: elevation decaying within 3 d after a floor end ----
    transient = [False] * n
    i = 0
    while i < n:
        if not inactive[i]:
            i += 1
            continue
        j = i
        while j < n and inactive[j]:
            j += 1
        # floor run [i, j); readings in the 3 d after its end
        end_t = t[j - 1]
        later = [y[k] for k in range(j, n)
                 if 5.0 <= t[k] - end_t <= 15.0 and not inactive[k]]
        if later:
            base_after = _median(later)
            for k in range(j, n):
                if t[k] - end_t > 3.0:
                    break
                if not inactive[k] and y[k] > base_after + 0.08:
                    transient[k] = True
        i = j

    # ---- second operating level: short low runs with sustained highs ----
    # Run-based (not per-reading): a per-reading sandwiched test is
    # inconsistent at the series edges, which manufactures a fake step
    # (dev-7: early low readings kept, later ones dropped). A low run
    # is a second operating level when it is short (<=8 d; telegraph
    # dwells are 2-5 d) and sustained non-low readings sit within 10 d
    # on either side. A pre-change baseline is a long low run and is
    # never flagged.
    second_level = [False] * n
    low2 = [y[i] < local_high(i) - 0.4 for i in range(n)]
    i = 0
    while i < n:
        if not low2[i] or inactive[i]:
            i += 1
            continue
        j = i
        while j < n and low2[j] and not inactive[j]:
            j += 1
        run_span = t[j - 1] - t[i]
        before = any((not low2[k]) and (not inactive[k])
                     and (t[i] - t[k] <= 10.0)
                     for k in range(max(0, i - 40), i))
        after = any((not low2[k]) and (not inactive[k])
                    and (t[k] - t[j - 1] <= 10.0)
                    for k in range(j, min(n, j + 40)))
        if run_span <= 8.0 and (before or after):
            for k in range(i, j):
                second_level[k] = True
        i = j

    # ---- fit series ----
    fit = [i for i in act_idx
           if not glitch[i] and not transient[i] and not second_level[i]]
    if len(fit) < 15:
        fit = [i for i in act_idx if not glitch[i] and not transient[i]]
    if len(fit) < 15:
        fit = list(act_idx)
    T0 = t[fit[0]]
    T = [t[i] - T0 for i in fit]
    Y = [y[i] for i in fit]
    m = len(T)
    t_end = T[-1]

    # prefix sums (also y^2 for SSE)
    c, s1, s2, sy, sty = _prefix(T, Y)
    s2y = [0.0] * (m + 1)
    for i in range(m):
        s2y[i + 1] = s2y[i] + Y[i] * Y[i]
    # scaled-time prefix sums (tau in [0,1]) for quadratic fits
    span_T = (T[-1] - T[0]) or 1.0
    tau = [x / span_T for x in T]
    q1 = [0.0] * (m + 1)
    q2 = [0.0] * (m + 1)
    q3 = [0.0] * (m + 1)
    q4 = [0.0] * (m + 1)
    qty = [0.0] * (m + 1)
    qt2y = [0.0] * (m + 1)
    for i in range(m):
        u = tau[i]
        u2 = u * u
        q1[i + 1] = q1[i] + u
        q2[i + 1] = q2[i] + u2
        q3[i + 1] = q3[i] + u2 * u
        q4[i + 1] = q4[i] + u2 * u2
        qty[i + 1] = qty[i] + u * Y[i]
        qt2y[i + 1] = qt2y[i] + u2 * Y[i]
    sse_null = _seg_sse(sy, s2y, 0, m)
    if sse_null <= 0.0:
        return "no_change", None
    sigma = math.sqrt(sse_null / max(1, m - 1))
    # local noise scale from successive differences (robust to trends and
    # level switches: the median difference is ordinary noise). The
    # global null sigma is inflated by the trend itself and would make
    # the significance gates reject real small jumps.
    _diffs = [abs(Y[i + 1] - Y[i]) for i in range(m - 1)]
    sig_diff = (_median(_diffs) / 0.6745) if _diffs else sigma
    if sig_diff <= 0.0:
        sig_diff = sigma

    # candidate split points: >=4 pre / >=5 post fit readings
    cands = list(range(4, m - 4))
    if m > 400:
        step = max(1, m // 200)
        cands = cands[::step]
        if cands[-1] != m - 5:
            cands.append(m - 5)

    def step_fit(k):
        pre_n = k
        post_n = m - k
        pre_mu = _seg_mean(sy, 0, k)
        post_mu = _seg_mean(sy, k, m)
        sse = _seg_sse(sy, s2y, 0, k) + _seg_sse(sy, s2y, k, m)
        return sse, pre_mu, post_mu

    def rise_fit(k):
        # constant before k (own mean), then a line through (T[k], pre_mu)
        # with slope >= 0: y = pre_mu + slope*(t - T[k]). Continuity at
        # the kink is enforced, so this is a genuine kink model, not a
        # step plus a ramp.
        tk = T[k]
        pre_sse = _seg_sse(sy, s2y, 0, k)
        pre_mu = _seg_mean(sy, 0, k)
        n_post = m - k
        su = (s1[m] - s1[k]) - n_post * tk
        suu = (s2[m] - s2[k]) - 2.0 * tk * (s1[m] - s1[k]) + n_post * tk * tk
        suy = ((sty[m] - sty[k]) - tk * (sy[m] - sy[k])
               - pre_mu * su)
        if suu <= 1e-12:
            return None
        slope = suy / suu
        if slope < 0:
            return None
        syy_c = ((s2y[m] - s2y[k]) - 2.0 * pre_mu * (sy[m] - sy[k])
                 + n_post * pre_mu * pre_mu)
        sse_post = syy_c - slope * suy
        if sse_post < 0.0:
            sse_post = 0.0
        return pre_sse + sse_post, pre_mu, slope

    best_step = (float("inf"), None, 0.0, 0.0)
    best_rise = (float("inf"), None, 0.0, 0.0)
    for k in cands:
        sse, pre_mu, post_mu = step_fit(k)
        if sse < best_step[0]:
            best_step = (sse, k, pre_mu, post_mu)
        r = rise_fit(k)
        if r is not None and r[0] < best_rise[0]:
            best_rise = (r[0], k, r[1], r[2])

    # step+rise: a small step (or a slow correlated-noise wandering, or
    # a level shift) before the real rise. A single kink chases the
    # early wandering and lands the onset days too early (dev-1: a
    # +0.1 dex creep at ~30 d before the true rise at 42 d). Splitting
    # the wandering off as a step lets the rise kink sit at the true
    # departure. The step part must clear its own magnitude gate, and
    # the rise part its own; BIC (5 params) keeps it from winning on
    # a pure rise or a pure step.
    def step_rise_fit(k1, k2):
        """Step at k1, then a QUADRATIC rise from k2 (continuous at k2,
        value c1). A linear rise part cannot represent a convex
        (accelerating) rise, so it compensates by starting early -- the
        exact onset error this model exists to fix. The quadratic is
        fitted in scaled time tau in [0,1] with u = (tau-tau_k2) /
        (1-tau_k2) in [0,1], so the 2x2 normal equations stay well
        conditioned. Returns (sse, c0, c1, a, b) with the fitted rise
        at the series end equal to a + b."""
        c0 = _seg_mean(sy, 0, k1)
        c1 = _seg_mean(sy, k1, k2)
        sse = _seg_sse(sy, s2y, 0, k1) + _seg_sse(sy, s2y, k1, k2)
        n_post = m - k2
        tk2 = tau[k2]
        dk = 1.0 - tk2
        if dk <= 1e-9 or n_post < 7:
            return None
        # sums of u^j and u^j*(y-c1) over [k2, m) via binomial expansion
        # of (tau - tk2)^j, scaled by dk^-j
        S = [0.0] * 5  # S[j] = sum u^j
        V = [0.0] * 3  # V[j] = sum u^j * (y - c1), j = 0,1,2
        # raw tau-power sums over [k2, m)
        P = [0.0] * 5
        Q = [0.0] * 3
        P[0] = float(n_post)
        P[1] = q1[m] - q1[k2]
        P[2] = q2[m] - q2[k2]
        P[3] = q3[m] - q3[k2]
        P[4] = q4[m] - q4[k2]
        Q[0] = (sy[m] - sy[k2]) - n_post * c1
        Q[1] = (qty[m] - qty[k2]) - c1 * P[1]
        Q[2] = (qt2y[m] - qt2y[k2]) - c1 * P[2]
        from math import comb
        for j in range(5):
            acc = 0.0
            for r in range(j + 1):
                acc += comb(j, r) * ((-tk2) ** (j - r)) * P[r]
            S[j] = acc / (dk ** j)
        for j in range(3):
            acc = 0.0
            for r in range(j + 1):
                acc += comb(j, r) * ((-tk2) ** (j - r)) * Q[r]
            V[j] = acc / (dk ** j)
        # 2x2 solve [S2 S3; S3 S4] [a;b] = [V1; V2]
        det = S[2] * S[4] - S[3] * S[3]
        if det <= 1e-12:
            return None
        a = (V[1] * S[4] - V[2] * S[3]) / det
        b = (S[2] * V[2] - S[3] * V[1]) / det
        # the fitted curve must rise overall and depart visibly within
        # 4 d of k2 (same identifiability argument as the kink fit)
        if a + b < 0.03:
            return None
        u4 = 4.0 / max(1.0, t_end - T[k2])
        if a * u4 + b * u4 * u4 < 0.03:
            return None
        syy_c = ((s2y[m] - s2y[k2]) - 2.0 * c1 * (sy[m] - sy[k2])
                 + n_post * c1 * c1)
        sse_post = syy_c - a * V[1] - b * V[2]
        if sse_post < 0.0:
            sse_post = 0.0
        return sse + sse_post, c0, c1, a, b

    # pair scan on a subsampled candidate grid (pairs are O(n^2))
    srcands = cands if len(cands) <= 80 else cands[:: max(1, len(cands) // 80)]
    best_steprise = (float("inf"), None, None, 0.0, 0.0, 0.0, 0.0)
    for k1 in srcands:
        for k2 in srcands:
            if k2 - k1 < 4 or (T[k2] - T[k1]) < 4.0:
                continue
            if m - k2 < 7:
                continue
            r = step_rise_fit(k1, k2)
            if r is not None and r[0] < best_steprise[0]:
                best_steprise = (r[0], k1, k2, r[1], r[2], r[3], r[4])

    # spike: three means, coarse pairs. Only UPWARD bumps are kept:
    # a downward dip can have a lower SSE than the true upward spike,
    # and keeping it would leave no spike model at all after the gate.
    best_spike = (float("inf"), None, None, 0.0, 0.0, 0.0)
    sk1 = cands
    for a, k1 in enumerate(sk1):
        for k2 in sk1:
            if k2 <= k1 + 2:
                continue
            if T[k2 - 1] - T[k1] > 30.0:
                break
            if m - k2 < 3:
                continue
            mu0 = _seg_mean(sy, 0, k1)
            mu1 = _seg_mean(sy, k1, k2)
            mu2 = _seg_mean(sy, k2, m)
            if mu1 <= mu0 + 0.05 or mu1 <= mu2 + 0.05:
                continue
            sse = (_seg_sse(sy, s2y, 0, k1)
                   + _seg_sse(sy, s2y, k1, k2)
                   + _seg_sse(sy, s2y, k2, m))
            if sse < best_spike[0]:
                best_spike = (sse, k1, k2, mu0, mu1, mu2)

    logm = math.log(max(m, 2))

    def bic(sse, p):
        if sse <= 0.0:
            return -1e18
        return m * math.log(sse / m) + p * logm

    # gates: real improvement over null + magnitude
    def se_of(k):
        # sig_diff (successive differences) understates the segment-mean
        # SE when the noise is positively correlated (AR rho ~ 0.6 in
        # the generator): the effective sample size shrinks by
        # (1+rho)/(1-rho) ~ 4x, i.e. SE grows ~2x. A 1.5x inflation
        # keeps true small steps (dev-4: 0.076 dex) while rejecting
        # drift steps whose segment means differ by a correlated-noise
        # sampling fluctuation (no_change[158]: 0.086 dex, 3.5*SE 0.063).
        return 1.5 * sig_diff / math.sqrt(max(1, min(k, m - k)))

    models = []  # (bic, name, k, extra)
    sse_s, k_s, pre_s, post_s = best_step
    if (k_s is not None and sse_s < 0.85 * sse_null
            # ratio 0.85 (not 0.92): magnitude alone cannot separate a
            # true 0.076 dex step (dev-4) from a false 0.086 dex drift
            # step (no_change[158]) -- but the SSE ratio can: the true
            # step explains most of the variance on a flat series
            # (dev-4: 0.55), the false one explains almost nothing
            # ([158]: ~0.88). The 0.06 floor stays: the generator's
            # smallest true step is 0.08 dex.
            and post_s - pre_s > max(0.06, 3.5 * se_of(k_s))):
        models.append((bic(sse_s, 3), "step", k_s, (pre_s, post_s)))
    sse_r, k_r, c0_r, slope_r = best_rise
    if k_r is not None and sse_r < 0.92 * sse_null:
        total_rise = slope_r * (t_end - T[k_r])
        if total_rise > max(0.06, 3.5 * se_of(k_r)):
            models.append((bic(sse_r, 3), "rise", k_r, (c0_r, slope_r)))
    sse_p, k1_p, k2_p, mu0_p, mu1_p, mu2_p = best_spike
    if (k1_p is not None and sse_p < 0.92 * sse_null
            and mu1_p - max(mu0_p, mu2_p) > max(0.10, 3.5 * se_of(k1_p))
            and (T[k2_p - 1] - T[k1_p]) >= 1.0 and (k2_p - k1_p) >= 3):
        models.append((bic(sse_p, 5), "spike", (k1_p, k2_p),
                       (mu0_p, mu1_p, mu2_p)))
    sse_sr, k1_sr, k2_sr, c0_sr, c1_sr, a_sr, b_sr = best_steprise
    if k1_sr is not None and sse_sr < 0.92 * sse_null:
        jump_sr = c1_sr - c0_sr
        total_sr = a_sr + b_sr
        if (jump_sr > max(0.05, 2.5 * se_of(k1_sr))
                and total_sr > max(0.06, 3.5 * se_of(k2_sr))):
            models.append((bic(sse_sr, 5), "steprise", (k1_sr, k2_sr),
                           (c0_sr, c1_sr, a_sr, b_sr)))

    if _DBG:
        LAST_DBG.update({
            "n": n, "n_act": n_act, "span_act": round(span_act, 1),
            "n_glitch": sum(glitch), "n_inactive": sum(inactive),
            "n_transient": sum(transient), "n_second": sum(second_level),
            "n_fit": len(fit), "sigma": round(sigma, 4),
            "fit_T": [round(x, 1) for x in T],
            "fit_Y": [round(x, 2) for x in Y],
            "sse_null": round(sse_null, 3),
            "best_step": (round(best_step[0], 3), best_step[1],
                          round(best_step[2], 3), round(best_step[3], 3)),
            "best_rise": (round(best_rise[0], 3), best_rise[1],
                          round(best_rise[2], 3), round(best_rise[3], 4)),
            "best_spike": (round(best_spike[0], 3), best_spike[1],
                           best_spike[2], round(best_spike[3], 3),
                           round(best_spike[4], 3), round(best_spike[5], 3)),
            "best_steprise": (round(best_steprise[0], 3), best_steprise[1],
                              best_steprise[2], round(best_steprise[3], 3),
                              round(best_steprise[4], 3),
                              round(best_steprise[5], 4),
                              round(best_steprise[6], 4)),
            "models": [(round(b, 1), nm) for (b, nm, _, _) in models],
            "fit_idx": list(fit),
        })

    if not models:
        return _tail_or_none(t, y, act_idx, glitch, inactive,
                             fit)

    models.sort(key=lambda z: z[0])
    best_bic, name, k, extra = models[0]
    alt_bic = {z[1]: z[0] for z in models[1:]}

    # ---- fine refinement of the winning split ----
    def refine_step(k0):
        lo = max(4, k0 - 3 * max(1, m // 200) if m > 400 else 4)
        hi = min(m - 5, k0 + 3 * max(1, m // 200) if m > 400 else m - 5)
        best = (float("inf"), k0)
        for kk in range(lo, hi + 1):
            sse, _, _ = step_fit(kk)
            if sse < best[0]:
                best = (sse, kk)
        return best[1]

    def refine_rise(k0):
        span = 3 * max(1, m // 200) if m > 400 else m
        lo = max(4, k0 - span)
        hi = min(m - 5, k0 + span)
        best = (float("inf"), k0)
        for kk in range(lo, hi + 1):
            r = rise_fit(kk)
            if r is not None and r[0] < best[0]:
                best = (r[0], kk)
        return best[1]

    def refine_spike(k1_0, k2_0):
        span = 3 * max(1, m // 200) if m > 400 else m
        best = (float("inf"), k1_0, k2_0)
        for k1 in range(max(4, k1_0 - span), min(m - 5, k1_0 + span) + 1):
            for k2 in range(k1 + 3, min(m - 2, k2_0 + span) + 1):
                if T[k2 - 1] - T[k1] > 30.0:
                    break
                mu0 = _seg_mean(sy, 0, k1)
                mu1 = _seg_mean(sy, k1, k2)
                mu2 = _seg_mean(sy, k2, m)
                if mu1 <= mu0 + 0.05 or mu1 <= mu2 + 0.05:
                    continue
                sse = (_seg_sse(sy, s2y, 0, k1)
                       + _seg_sse(sy, s2y, k1, k2)
                       + _seg_sse(sy, s2y, k2, m))
                if sse < best[0]:
                    best = (sse, k1, k2)
        return best[1], best[2]

    def refine_steprise(k1_0, k2_0):
        # coordinate descent: refine k2 holding k1, then k1 holding k2
        span = 3 * max(1, m // 200) if m > 400 else m
        k1, k2 = k1_0, k2_0
        best = (float("inf"), k1, k2)
        for _ in range(2):
            for kk2 in range(max(k1 + 4, k2 - span),
                             min(m - 7, k2 + span) + 1):
                if (T[kk2] - T[k1]) < 4.0:
                    continue
                r = step_rise_fit(k1, kk2)
                if r is not None and r[0] < best[0]:
                    best = (r[0], k1, kk2)
            k2 = best[2]
            for kk1 in range(max(4, k1 - span),
                             min(k2 - 4, k1 + span) + 1):
                if (T[k2] - T[kk1]) < 4.0:
                    continue
                r = step_rise_fit(kk1, k2)
                if r is not None and r[0] < best[0]:
                    best = (r[0], kk1, k2)
            k1 = best[1]
        return best[1], best[2]

    # ---- shape verification with segment medians ----
    def seg_med(a, b):
        if b <= a:
            return Y[a] if a < m else Y[-1]
        return _median(Y[a:b])

    if name == "step":
        k = refine_step(k)
        pre_mu, post_mu = _seg_mean(sy, 0, k), _seg_mean(sy, k, m)
        # a step that keeps climbing through the end is a rise — but
        # only switch when the rise model is a near-tie on BIC, so the
        # shape check cannot override a clear SSE verdict
        post_n = m - k
        early = seg_med(k, k + max(1, post_n // 3))
        late = seg_med(m - max(1, post_n // 3), m)
        if (late - early > 0.12 and (t_end - T[k]) >= 15.0
                and post_mu - pre_mu > 0.06
                and "rise" in alt_bic
                and alt_bic["rise"] - best_bic < 6.0):
            name = "rise"
            k = refine_rise(k)
    elif name == "rise":
        k = refine_rise(k)
        post_n = m - k
        early = seg_med(k, k + max(1, post_n // 3))
        late = seg_med(m - max(1, post_n // 3), m)
        if (late - early < 0.05 and (t_end - T[k]) >= 10.0
                and "step" in alt_bic
                and alt_bic["step"] - best_bic < 6.0):
            # flat post segment: it is a step, not a rise
            name = "step"
            k = refine_step(k)
    elif name == "steprise":
        k1, k2 = refine_steprise(k[0], k[1])
        # the [k1, k2) segment must be FLAT: if it climbs, the "step"
        # absorbed the first stage of the rise and k2 is late -- fall
        # back to the plain rise model and its own kink
        seg_t = T[k1:k2]
        seg_y = Y[k1:k2]
        sl = 0.0
        if len(seg_t) >= 3:
            mt = sum(seg_t) / len(seg_t)
            my = sum(seg_y) / len(seg_y)
            den = sum((x - mt) ** 2 for x in seg_t)
            if den > 0:
                sl = (sum((x - mt) * (yy - my)
                          for x, yy in zip(seg_t, seg_y)) / den)
        if abs(sl) * (T[k2] - T[k1]) > 0.06:
            # the "step" absorbed the first stage of the rise (or the
            # post-step drift of a step): the steprise decomposition is
            # spurious. Fall back to whichever simpler model fits best
            # (a step case's drift must not become a rise label).
            if alt_bic:
                alt_name = min(alt_bic, key=lambda z: alt_bic[z])
                if alt_name == "step":
                    name = "step"
                    k = refine_step(best_step[1])
                elif alt_name == "rise":
                    name = "rise"
                    k = refine_rise(best_rise[1])
                elif alt_name == "spike":
                    name = "spike"
                    k = refine_spike(best_spike[1], best_spike[2])
                else:
                    k = (k1, k2)
            else:
                k = (k1, k2)
        else:
            # if the post-k2 segment is flat, the "rise" was noise: the
            # change is the step at k1
            post_n = m - k2
            early = seg_med(k2, k2 + max(1, post_n // 3))
            late = seg_med(m - max(1, post_n // 3), m)
            if late - early < 0.05 and (t_end - T[k2]) >= 10.0:
                name = "step"
                k = refine_step(k1)
            else:
                k = (k1, k2)
    elif name == "spike":
        k1, k2 = refine_spike(k[0], k[1])
        # recovery judged on robust segment medians, not means
        mu0 = seg_med(0, k1)
        mu1 = seg_med(k1, k2)
        mu2 = seg_med(k2, m)
        elev = mu1 - max(mu0, mu2)
        recov = mu2 - mu0
        if elev <= 0.10 or recov > 0.6 * elev:
            # no real recovery: treat as a step at k1 if the jump holds
            # (and the resulting step is itself upward and significant;
            # a demotion must never manufacture a downward step)
            if mu1 - mu0 > max(0.06, 3.5 * se_of(k1)) and mu2 - mu0 > 0.06:
                k_tmp = refine_step(k1)
                pre_tmp = _seg_mean(sy, 0, k_tmp)
                post_tmp = _seg_mean(sy, k_tmp, m)
                if post_tmp - pre_tmp > max(0.06, 3.5 * se_of(k_tmp)):
                    name = "step"
                    k = k_tmp
                else:
                    return _tail_or_none(t, y, act_idx, glitch, inactive,
                                         fit)
            else:
                return _tail_or_none(t, y, act_idx, glitch, inactive,
                                     fit)
        else:
            k = (k1, k2)

    if _DBG:
        LAST_DBG["chosen"] = (name, k)

    # ---- onset + confirmation ----
    if name == "rise":
        onset_t, k = _rise_onset(T, Y, k)
    elif name == "steprise":
        # onset from the rise kink on the post-step segment: the step
        # has already absorbed the early wandering, so the kink search
        # sees a flat pre-segment and lands at the true departure
        k1, k2 = k
        onset_t, ki_seg = _rise_onset(T[k1:], Y[k1:], k2 - k1)
    elif name == "step":
        onset_t = T[k] + T0
        # onset at the transition start: midpoint of the gap before k
        if k > 0:
            onset_t = 0.5 * (T[k - 1] + T[k]) + T0
    else:  # spike
        onset_t = T[k[0]] + T0
        if k[0] > 0:
            onset_t = 0.5 * (T[k[0] - 1] + T[k[0]]) + T0

    # strength of the chosen change (for the confirmation-failure
    # branch below): a strong fitted change that fails confirmation is
    # a real but unconfirmed change -> insufficient; a weak one is a
    # wander -> no_change. (dev-3: step SSE ratio 0.055, jump 1.44 dex
    # -> insufficient; no_change[253]/[258]: ratios 0.88-0.91 -> no
    # change; 777[253]: ratio 0.50 but jump 0.11 dex -> no change.)
    if name == "step":
        chosen_sse, chosen_mag = best_step[0], best_step[3] - best_step[2]
    elif name == "rise":
        chosen_sse = best_rise[0]
        chosen_mag = best_rise[3] * (t_end - T[best_rise[1]])
    elif name == "steprise":
        chosen_sse = best_steprise[0]
        chosen_mag = ((best_steprise[4] - best_steprise[3])
                      + best_steprise[5] + best_steprise[6])
    else:
        chosen_sse = best_spike[0]
        chosen_mag = best_spike[4] - max(best_spike[3], best_spike[5])

    # confirmation on the ACTIVE set (glitches count, floor does not)
    onset_abs = onset_t
    pre_act = [i for i in act_idx if t[i] < onset_abs]
    post_act = [i for i in act_idx if t[i] >= onset_abs]
    ok_pre = (len(pre_act) >= 6
              and (t[pre_act[-1]] - t[pre_act[0]] >= 10.0
                   if len(pre_act) >= 2 else False))
    ok_post = (len(post_act) >= 7
               and (t[post_act[-1]] - t[post_act[0]] >= 14.0
                    if len(post_act) >= 2 else False))
    if not (ok_pre and ok_post):
        # unconfirmed tail departure -> rule C check -> insufficient;
        # a strong fitted change that fails confirmation is a real
        # but unconfirmed change -> insufficient as well; a weak one
        # is a wander -> no_change.
        if _rule_c(t, y, act_idx, glitch, inactive, fit):
            return "insufficient_data", None
        if chosen_sse < 0.75 * sse_null and chosen_mag > 0.25:
            return "insufficient_data", None
        return "no_change", None

    if name in ("rise", "steprise"):
        return "sustained_rise", onset_t
    if name == "step":
        return "step_stable", onset_t
    return "spike_recovery", onset_t


def _quad_prefix(tau, y):
    """Prefix sums of tau^q (q=0..4), tau^q*y (q=0..2), y and y^2,
    for O(1) quad-kink SSE evaluation. tau is time scaled by the
    series span, so tau in [0, 1] and all power sums stay O(n) --
    no cancellation blow-up."""
    m = len(tau)
    P = [[0.0] * (m + 1) for _ in range(5)]
    Q = [[0.0] * (m + 1) for _ in range(3)]
    Ys = [0.0] * (m + 1)
    Y2 = [0.0] * (m + 1)
    for i in range(m):
        tv = tau[i]
        yv = y[i]
        p0, p1, p2, p3, p4 = 1.0, tv, tv * tv, 0.0, 0.0
        p3 = p2 * tv
        p4 = p3 * tv
        P[0][i + 1] = P[0][i] + p0
        P[1][i + 1] = P[1][i] + p1
        P[2][i + 1] = P[2][i] + p2
        P[3][i + 1] = P[3][i] + p3
        P[4][i + 1] = P[4][i] + p4
        Q[0][i + 1] = Q[0][i] + yv
        Q[1][i + 1] = Q[1][i] + p1 * yv
        Q[2][i + 1] = Q[2][i] + p2 * yv
        Ys[i + 1] = Ys[i] + yv
        Y2[i + 1] = Y2[i] + yv * yv
    return (P, Q, Ys, Y2, m)


def _quad_kink_sse_fast(pf, ki, D):
    """Exact same fit as _quad_kink_sse (constant before the kink,
    quadratic after, continuous at the kink), evaluated in O(1) from
    the prefix sums: u = tau - tau_k, and sum u^p expands by the
    binomial theorem in the prefix power sums. The 3x3 solve, the
    rise-at-end gate and the 4-day visibility gate are identical."""
    P, Q, Ys, Y2, m = pf
    tk = P[1][ki + 1] - P[1][ki]  # tau_k = tau[ki]
    tau_last = P[1][m] - P[1][m - 1]  # tau[m-1]
    C = ((1,), (1, 1), (1, 2, 1), (1, 3, 3, 1), (1, 4, 6, 4, 1))
    S = [0.0] * 5
    W = [0.0] * 3
    for p in range(5):
        s = 0.0
        for q in range(p + 1):
            s += C[p][q] * ((-tk) ** (p - q)) * (P[q][m] - P[q][ki])
        S[p] = s
    for p in range(3):
        s = 0.0
        for q in range(p + 1):
            s += C[p][q] * ((-tk) ** (p - q)) * (Q[q][m] - Q[q][ki])
        W[p] = s
    A = [[float(m), S[1], S[2]],
         [S[1], S[2], S[3]],
         [S[2], S[3], S[4]]]
    v = [Ys[m], W[1], W[2]]
    M = [A[r] + [v[r]] for r in range(3)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            return None
        M[col], M[piv] = M[piv], M[col]
        for r in range(col + 1, 3):
            f = M[r][col] / M[col][col]
            for cc in range(col, 4):
                M[r][cc] -= f * M[col][cc]
    coef = [0.0] * 3
    for r in (2, 1, 0):
        s = M[r][3] - sum(M[r][cc] * coef[cc] for cc in range(r + 1, 3))
        coef[r] = s / M[r][r]
    a, b = coef[1], coef[2]
    u_end = tau_last - tk
    rise_end = a * u_end + b * u_end * u_end
    if rise_end < 0.03:
        return None
    u4 = 4.0 / D
    if a * u4 + b * u4 * u4 < 0.035:
        return None
    c0, c1, c2 = coef
    sse = (Y2[m]
           - 2.0 * (c0 * v[0] + c1 * v[1] + c2 * v[2])
           + c0 * c0 * A[0][0] + 2.0 * c0 * c1 * A[0][1]
           + 2.0 * c0 * c2 * A[0][2] + c1 * c1 * A[1][1]
           + 2.0 * c1 * c2 * A[1][2] + c2 * c2 * A[2][2])
    return sse, rise_end


def _rise_onset(T, Y, k):
    """Rise onset by a GLOBAL constant->quadratic kink fit.

    A linear-scan kink lands late on accelerating / two-stage rises
    (the early rise is nearly flat), so the kink is searched over the
    whole series: a coarse pass on a subsample (<=800 points), then a
    fine pass on full data around the coarse winner. The quadratic
    absorbs linear / accelerating / two-stage / slowing shapes, so the
    kink location is the departure point, not the steepest point.
    Returns (onset_time_centred, k_index)."""
    m = len(T)
    tk0 = T[k]
    # coarse pass on a subsample
    stride = max(1, m // 800)
    idx = list(range(0, m, stride))
    if idx[-1] != m - 1:
        idx.append(m - 1)
    ct = [T[i] for i in idx]
    cy = [Y[i] for i in idx]
    mc = len(ct)
    D = max(1.0, ct[-1] - ct[0])
    ct2 = [x / D for x in ct]
    pf = _quad_prefix(ct2, cy)
    best = (float("inf"), tk0)
    for ki in range(6, mc - 9):
        # a confirmable onset needs >=10 d of pre data and >=14 d post
        if ct[ki] - ct[0] < 10.0 or ct[-1] - ct[ki] < 14.0:
            continue
        r = _quad_kink_sse_fast(pf, ki, D)
        if r is not None and r[0] < best[0]:
            best = (r[0], ct[ki])
    # fine pass on full data around the coarse winner (+-12 d)
    tkc = best[1]
    widx = [i for i in range(m) if T[i] >= tkc - 40.0]
    if len(widx) < 12:
        return tk0, k
    wt = [T[i] for i in widx]
    wy = [Y[i] for i in widx]
    D2 = max(1.0, wt[-1] - wt[0])
    wt2 = [x / D2 for x in wt]
    pf2 = _quad_prefix(wt2, wy)
    best2 = (float("inf"), tkc)
    for j, i in enumerate(widx):
        if abs(T[i] - tkc) > 12.0:
            continue
        if j < 6 or j > len(widx) - 10:
            continue
        r = _quad_kink_sse_fast(pf2, j, D2)
        if r is not None and r[0] < best2[0]:
            best2 = (r[0], T[i])
    onset = best2[1]
    # nearest fit index to the refined kink time
    ki = min(range(m), key=lambda i: abs(T[i] - onset))
    return onset, ki


def _rule_c(t, y, act_idx, glitch, inactive, fit):
    """Rule C: a clear upward departure only at the very end with 2-5
    elevated active readings, midpoint-to-end < 7 d. The departure must
    be the TRAILING run of elevated readings (a departure that starts
    at the very end and never comes back), not scattered noise in the
    last week. Returns True if C triggers (=> insufficient_data)."""
    if len(act_idx) < 15:
        return False
    base = _median([y[i] for i in act_idx if not glitch[i]])
    # robust noise scale from successive differences of active readings
    diffs = []
    for a, b in zip(act_idx, act_idx[1:]):
        if not glitch[a] and not glitch[b]:
            diffs.append(abs(y[b] - y[a]))
    sig = (_median(diffs) / 0.9539) if diffs else 0.05
    thresh = max(0.15, 2.0 * sig)
    if thresh > 0.30:
        thresh = 0.30
    t_last = t[act_idx[-1]]
    # trailing run of elevated active readings (from the end backwards)
    run = []
    for i in reversed(act_idx):
        if glitch[i]:
            continue
        if y[i] > base + thresh:
            run.append(i)
        else:
            break
    if not (2 <= len(run) <= 5):
        return False
    run = list(reversed(run))
    first_tail = run[0]
    # the departure must sit inside the last 7 d
    if t_last - t[first_tail] > 7.0:
        return False
    # last pre-departure active reading before the first elevated tail one
    pre = [i for i in act_idx if i < first_tail and not glitch[i]]
    if not pre:
        return False
    mid = 0.5 * (t[pre[-1]] + t[first_tail])
    if t_last - mid >= 7.0:
        return False
    # not a restart transient: elevation right after a floor stretch that
    # decays within 3 d does not trigger C
    for k in range(first_tail):
        if inactive[k] and t[first_tail] - t[k] <= 3.0:
            later = [y[i] for i in run if t[i] - t[first_tail] >= 2.0]
            if later and max(later) < y[first_tail] - 0.05:
                return False
            break
    # not a return to an earlier high regime
    tail_level = _median([y[i] for i in run])
    early = [y[i] for i in act_idx
             if t[i] < t[first_tail] - 14.0 and not glitch[i]]
    if len(early) >= 7:
        for s in range(0, len(early) - 6):
            if abs(_median(early[s:s + 7]) - tail_level) < 0.10:
                return False
    return True


def _tail_or_none(t, y, act_idx, glitch, inactive, fit):
    """No change model won: rule C check, else no_change."""
    if _rule_c(t, y, act_idx, glitch, inactive, fit):
        return "insufficient_data", None
    return "no_change", None


# ---------------------------------------------------------------- IO driver

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name)) as f:
            obj = json.load(f)
        label, onset = classify(obj["timestamps"], obj["values"])
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
