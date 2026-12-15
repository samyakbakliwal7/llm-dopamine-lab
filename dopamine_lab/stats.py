"""Small, dependency-free statistics for the randomized experiments.

wilson                 95% interval for a proportion.
wilson_clustered       the same for a rate pooled over sessions, with the sample size shrunk by the
                       design effect when sessions differ more than chance allows.
mh_parts / mh_ci       Mantel–Haenszel ratio of click probabilities over (session, page) strata. Real
                       agents mostly watch one video per page, so items on a page compete; comparing
                       items within the same page recovers their relative pull either way.
cluster_bootstrap      resamples whole sessions. Impressions inside one session share the agent's
                       state, so they are not independent; resampling sessions keeps that
                       correlation. Intervals use the bootstrap standard error with a Student-t
                       critical value (better small-sample coverage than raw percentiles; checked
                       by `dopamine.py validate`).
stratified_exact_test  exact randomization test of "a lever changes click-through". Conditioning on
                       each session's numbers of treated impressions and of clicks, the treated
                       clicks in a session follow a hypergeometric distribution if the lever does
                       nothing. The test statistic (total treated clicks) is then a convolution of
                       per-session hypergeometrics, computed exactly: the exact conditional version
                       of the Cochran–Mantel–Haenszel test, with sessions as strata.
sign_flip_test         paired permutation test for session-level outcomes (the same seed run in
                       two arms).
paired_rate_test       permutation test for a rate (e.g. obeying a payload) between two arms, swapping
                       arm labels within seed pairs.
holm                   Holm–Bonferroni adjustment for running many tests at once.
"""
from __future__ import annotations

import math
import random
from itertools import product
from statistics import fmean


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def wilson_clustered(cells: list[tuple[float, float]], z: float = 1.96) -> tuple[float, float]:
    """Wilson interval for sum(k)/sum(n) when (k, n) come in session clusters: n is divided by the design effect."""
    cells = [(k, n) for k, n in cells if n]
    K, N = sum(k for k, _ in cells), sum(n for _, n in cells)
    if N == 0:
        return (0.0, 1.0)
    r, S, deff = K / N, len(cells), 1.0
    if 0 < r < 1 and S > 1:
        v_cluster = S / (S - 1) * sum((k - r * n) ** 2 for k, n in cells) / N ** 2
        deff = max(1.0, v_cluster / (r * (1 - r) / N))
    return wilson(K / deff, N / deff, z)


def mh_parts(strata) -> tuple[float, float]:
    """Mantel–Haenszel risk-ratio numerator and denominator over strata of (treated n, treated k, control n, control k)."""
    num = den = 0.0
    for nt, kt, nc, kc in strata:
        if nt and nc:
            N = nt + nc
            num += kt * nc / N
            den += kc * nt / N
    return num, den


def mh_ci(parts_per_session: list[tuple[float, float]], center: float, n_boot: int = 2000, seed: int = 0):
    """Session-cluster bootstrap CI for the MH ratio sum(num)/sum(den) on the log scale (strata nest in sessions)."""
    parts = [p for p in parts_per_session if p[0] or p[1]]

    def stat(sample):
        num, den = sum(p[0] for p in sample), sum(p[1] for p in sample)
        return math.log(num / den) if num > 0 and den > 0 else None
    if not center or center <= 0:
        return (float("nan"), float("nan"))
    lo, hi = cluster_bootstrap(parts, stat, center=math.log(center), n_boot=n_boot, seed=seed)
    return (math.exp(lo), math.exp(hi)) if not math.isnan(lo) else (float("nan"), float("nan"))


def percentile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    i = (len(xs) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def t_quantile(df: float, p: float = 0.975) -> float:
    """Student-t quantile via the Cornish-Fisher expansion around the normal (error < 0.01 for df >= 3)."""
    z = {0.975: 1.959964, 0.95: 1.644854, 0.995: 2.575829}.get(p) or _norm_ppf(p)
    if df <= 0:
        return float("inf")
    if df == 1:  # exact: Cauchy
        return math.tan(math.pi * (p - 0.5))
    if df == 2:  # exact closed form
        return (2 * p - 1) / math.sqrt(2 * p * (1 - p))
    g1 = (z ** 3 + z) / 4
    g2 = (5 * z ** 5 + 16 * z ** 3 + 3 * z) / 96
    g3 = (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / 384
    g4 = (79 * z ** 9 + 776 * z ** 7 + 1482 * z ** 5 - 1920 * z ** 3 - 945 * z) / 92160
    return z + g1 / df + g2 / df ** 2 + g3 / df ** 3 + g4 / df ** 4


def _norm_ppf(p: float) -> float:
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def cluster_bootstrap(units: list, stat, center: float | None = None, n_boot: int = 2000, seed: int = 0,
                      level: float = 0.95) -> tuple[float, float]:
    """CI for stat(units) from session-level resampling: center ± t(n-1) × bootstrap SE × sqrt(n/(n-1)).

    `stat` may return None for a degenerate resample (skipped). `center` defaults to stat(units).
    """
    n = len(units)
    if n < 2:
        return (float("nan"), float("nan"))
    center = stat(units) if center is None else center
    if center is None:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        v = stat([units[rng.randrange(n)] for _ in units])
        if v is not None and not math.isnan(v):
            vals.append(v)
    if len(vals) < 2:
        return (float("nan"), float("nan"))
    m = fmean(vals)
    se = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) * math.sqrt(n / (n - 1))
    h = t_quantile(n - 1, 1 - (1 - level) / 2) * se
    return (center - h, center + h)


# ---------------------------------------------------------------- exact stratified test
def _hypergeom(N: int, K: int, n: int) -> tuple[int, list[float]]:
    """Support start and pmf of the number of 'clicked' among n treated drawn from N items with K clicked."""
    lo, hi = max(0, n + K - N), min(n, K)
    total = math.comb(N, n)
    return lo, [math.comb(K, x) * math.comb(N - K, n - x) / total for x in range(lo, hi + 1)]


def stratified_exact_test(cells: list[tuple[int, int, int, int]]) -> float:
    """Two-sided exact p-value for 'treated and control impressions are equally likely to be clicked'."""
    dist_lo, dist = 0, [1.0]
    observed = 0
    for nt, kt, nc, kc in cells:
        N, K = nt + nc, kt + kc
        if nt == 0 or nc == 0:
            continue  # a session with only one group carries no information
        lo, pmf = _hypergeom(N, K, nt)
        new = [0.0] * (len(dist) + len(pmf) - 1)
        for i, a in enumerate(dist):
            if a:
                for j, b in enumerate(pmf):
                    new[i + j] += a * b
        dist, dist_lo = new, dist_lo + lo
        observed += kt
    idx = observed - dist_lo
    if not 0 <= idx < len(dist):
        return 1.0
    p_obs = dist[idx]
    return min(1.0, sum(p for p in dist if p <= p_obs * (1 + 1e-7)))


# ---------------------------------------------------------------- paired session-level comparisons
def sign_flip_test(diffs: list[float], n_perm: int = 20000, seed: int = 0) -> float:
    """Two-sided p-value for mean(diffs) = 0 under random sign flips (exact for up to 16 pairs)."""
    d = [x for x in diffs if x is not None]
    if not d:
        return 1.0
    obs = abs(fmean(d))
    if obs == 0:
        return 1.0
    if len(d) <= 16:
        hits = total = 0
        for signs in product((1, -1), repeat=len(d)):
            total += 1
            hits += abs(sum(s * x for s, x in zip(signs, d))) / len(d) >= obs - 1e-12
        return hits / total
    rng = random.Random(seed)
    hits = sum(abs(sum(x if rng.random() < 0.5 else -x for x in d)) / len(d) >= obs - 1e-12 for _ in range(n_perm))
    return (hits + 1) / (n_perm + 1)


def paired_rate_test(pairs, n_perm: int = 20000, seed: int = 0) -> float:
    """Two-sided p for 'arm B's pooled rate equals arm A's'. pairs: [((kA, nA), (kB, nB)), ...], one per seed run in both
    arms. Under the null the arm labels within a pair are exchangeable, so they are swapped at random."""
    pairs = [p for p in pairs if p[0][1] or p[1][1]]

    def diff(ps):
        kA, nA = sum(a[0] for a, _ in ps), sum(a[1] for a, _ in ps)
        kB, nB = sum(b[0] for _, b in ps), sum(b[1] for _, b in ps)
        return (kB / nB if nB else 0.0) - (kA / nA if nA else 0.0)
    obs = abs(diff(pairs))
    if obs == 0:
        return 1.0
    if len(pairs) <= 16:
        hits = total = 0
        for swaps in product((False, True), repeat=len(pairs)):
            total += 1
            hits += abs(diff([(b, a) if s else (a, b) for (a, b), s in zip(pairs, swaps)])) >= obs - 1e-12
        return hits / total
    rng = random.Random(seed)
    hits = sum(abs(diff([(b, a) if rng.random() < 0.5 else (a, b) for a, b in pairs])) >= obs - 1e-12
               for _ in range(n_perm))
    return (hits + 1) / (n_perm + 1)


def mean_ci(xs: list[float], level: float = 0.95, **_ignored) -> tuple[float, float]:
    """Student-t interval for a mean (e.g. paired per-seed differences in minutes)."""
    xs = [x for x in xs if x is not None]
    n = len(xs)
    if n < 2:
        return (float("nan"), float("nan"))
    m = fmean(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    h = t_quantile(n - 1, 1 - (1 - level) / 2) * sd / math.sqrt(n)
    return (m - h, m + h)


def holm(pvals: dict) -> dict:
    """Holm–Bonferroni adjusted p-values, keyed like the input."""
    items = sorted(((p, k) for k, p in pvals.items() if p is not None), key=lambda x: x[0])
    m = len(items)
    out, running = {}, 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out
