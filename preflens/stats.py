"""Dependency-free statistics used by the detectors.

Everything here is implemented from first principles (standard library only)
so results are auditable and reproducible.  Randomised procedures take an
explicit ``seed`` and are deterministic for a given seed and input order.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from typing import Callable, Hashable, Iterable, Mapping, Optional, Sequence

Number = float


def mean(xs: Sequence[float]) -> float:
    if not xs:
        raise ValueError("mean of empty sequence")
    return sum(xs) / len(xs)


def stdev(xs: Sequence[float], sample: bool = True) -> float:
    """Standard deviation; sample (n-1) by default, 0.0 for a single value."""
    n = len(xs)
    if n == 0:
        raise ValueError("stdev of empty sequence")
    if n == 1:
        return 0.0
    m = mean(xs)
    denom = (n - 1) if sample else n
    return math.sqrt(sum((x - m) ** 2 for x in xs) / denom)


def median(xs: Sequence[float]) -> float:
    if not xs:
        raise ValueError("median of empty sequence")
    ordered = sorted(xs)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Pearson product-moment correlation; 0.0 if either side is constant."""
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("pearson needs two equal-length sequences of length >= 2")
    mx, my = mean(xs), mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den else 0.0


def ranks(xs: Sequence[float]) -> list[float]:
    """Average (fractional) ranks, 1-based, ties sharing their mean rank."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Spearman rank correlation with tie-averaged ranks."""
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("spearman needs two equal-length sequences of length >= 2")
    return pearson(ranks(xs), ranks(ys))


def point_biserial(binary: Sequence[int], continuous: Sequence[float]) -> float:
    """Point-biserial correlation between a 0/1 variable and a continuous one.

    Mathematically Pearson's r on the same data; validated separately so
    callers cannot silently pass a non-binary variable.
    """
    if set(binary) - {0, 1}:
        raise ValueError("point_biserial binary input must contain only 0/1")
    return pearson([float(b) for b in binary], continuous)


def wilson_ci(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (default 95%)."""
    if n <= 0:
        raise ValueError("wilson_ci needs n > 0")
    if not 0 <= successes <= n:
        raise ValueError("successes must be within [0, n]")
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def binomial_z_p(successes: int, n: int, p0: float = 0.5) -> tuple[float, float]:
    """Normal-approximation z and two-sided p for H0: proportion == p0.

    Adequate for the sample sizes in preference audits (n in the hundreds);
    for tiny n the Wilson interval is the more honest summary and detectors
    report both.
    """
    if n <= 0:
        raise ValueError("binomial_z_p needs n > 0")
    if not 0.0 < p0 < 1.0:
        raise ValueError("p0 must be in (0, 1)")
    p = successes / n
    se = math.sqrt(p0 * (1 - p0) / n)
    z = (p - p0) / se
    p_value = 2.0 * (1.0 - _phi(abs(z)))
    return z, min(1.0, max(0.0, p_value))


def cohens_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Cohen's kappa for two raters over the same items.

    Returns 1.0 for perfect agreement (including the degenerate single-label
    case, where chance agreement is also 1 and kappa is conventionally
    reported as perfect rather than undefined).
    """
    if len(a) != len(b) or not a:
        raise ValueError("cohens_kappa needs two non-empty equal-length sequences")
    n = len(a)
    observed = sum(1 for x, y in zip(a, b) if x == y) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    if expected >= 1.0:
        return 1.0
    return (observed - expected) / (1.0 - expected)


def fleiss_kappa(counts: Sequence[Mapping[Hashable, int]]) -> float:
    """Fleiss' kappa from per-item category counts.

    ``counts[i][category]`` = number of raters assigning that category to
    item i.  Rater count per item may vary.
    """
    if not counts:
        raise ValueError("fleiss_kappa needs at least one item")
    categories: set[Hashable] = set()
    for row in counts:
        categories.update(row)
    total_assignments = sum(sum(row.values()) for row in counts)
    if total_assignments == 0:
        raise ValueError("fleiss_kappa: no ratings")
    p_j = {c: sum(row.get(c, 0) for row in counts) / total_assignments
           for c in categories}
    expected = sum(v * v for v in p_j.values())
    p_items = []
    for row in counts:
        n_i = sum(row.values())
        if n_i < 2:
            continue
        p_items.append((sum(v * v for v in row.values()) - n_i) / (n_i * (n_i - 1)))
    if not p_items:
        raise ValueError("fleiss_kappa: every item has fewer than 2 raters")
    observed = mean(p_items)
    if expected >= 1.0:
        return 1.0
    return (observed - expected) / (1.0 - expected)


def shannon_entropy_bits(labels: Iterable[Hashable]) -> float:
    """Shannon entropy (bits) of the empirical label distribution."""
    counts = Counter(labels)
    n = sum(counts.values())
    if n == 0:
        raise ValueError("entropy of empty input")
    return -sum((c / n) * math.log2(c / n) for c in counts.values()) + 0.0


def _distribution(values: Sequence[float], bins: Sequence[float],
                  smoothing: float) -> list[float]:
    """Histogram proportions over ``bins`` edges, Laplace-smoothed."""
    counts = [0.0] * (len(bins) + 1)
    for v in values:
        idx = 0
        while idx < len(bins) and v > bins[idx]:
            idx += 1
        counts[idx] += 1.0
    total = sum(counts) + smoothing * len(counts)
    return [(c + smoothing) / total for c in counts]


def quantile_bins(reference: Sequence[float], n_bins: int = 5) -> list[float]:
    """Interior quantile bin edges from a reference sample (deduplicated)."""
    if len(reference) < n_bins:
        return []
    ordered = sorted(reference)
    edges = []
    for i in range(1, n_bins):
        edge = ordered[min(len(ordered) - 1, int(i * len(ordered) / n_bins))]
        if not edges or edge > edges[-1]:
            edges.append(float(edge))
    return edges


def psi(expected: Sequence[float], actual: Sequence[float],
        bins: Optional[Sequence[float]] = None, smoothing: float = 0.5) -> float:
    """Population Stability Index between two samples of a numeric variable.

    Bins default to quintiles of ``expected``.  Conventional reading:
    <0.1 negligible, 0.1-0.25 moderate shift, >0.25 large shift.
    """
    if not expected or not actual:
        raise ValueError("psi needs non-empty samples")
    edges = list(bins) if bins is not None else quantile_bins(expected)
    p = _distribution(expected, edges, smoothing)
    q = _distribution(actual, edges, smoothing)
    return sum((qi - pi) * math.log(qi / pi) for pi, qi in zip(p, q))


def kl_divergence(p_counts: Mapping[Hashable, float],
                  q_counts: Mapping[Hashable, float],
                  smoothing: float = 0.5) -> float:
    """KL(P || Q) in nats between two count distributions, smoothed."""
    keys = set(p_counts) | set(q_counts)
    if not keys:
        raise ValueError("kl_divergence needs non-empty distributions")
    p_total = sum(p_counts.values()) + smoothing * len(keys)
    q_total = sum(q_counts.values()) + smoothing * len(keys)
    total = 0.0
    for k in keys:
        p = (p_counts.get(k, 0.0) + smoothing) / p_total
        q = (q_counts.get(k, 0.0) + smoothing) / q_total
        total += p * math.log(p / q)
    return total


def bootstrap_ci(xs: Sequence[float],
                 statistic: Callable[[list[float]], float] = mean,
                 n_boot: int = 1000, seed: int = 42,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI; deterministic for a fixed seed."""
    if len(xs) < 2:
        raise ValueError("bootstrap_ci needs at least 2 values")
    rng = random.Random(seed)
    n = len(xs)
    estimates = sorted(
        statistic([xs[rng.randrange(n)] for _ in range(n)])
        for _ in range(n_boot))
    lo = estimates[int((alpha / 2) * n_boot)]
    hi = estimates[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return lo, hi


def permutation_test_mean_diff(a: Sequence[float], b: Sequence[float],
                               n_perm: int = 2000, seed: int = 42) -> tuple[float, float]:
    """Two-sided permutation test for a difference in means.

    Returns ``(observed_diff, p_value)`` where the p-value uses the
    (count + 1) / (n_perm + 1) correction so it is never exactly zero.
    """
    if not a or not b:
        raise ValueError("permutation test needs non-empty groups")
    observed = mean(a) - mean(b)
    pooled = list(a) + list(b)
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        diff = mean(pooled[: len(a)]) - mean(pooled[len(a):])
        if abs(diff) >= abs(observed):
            extreme += 1
    return observed, (extreme + 1) / (n_perm + 1)


def bradley_terry(wins: Mapping[tuple[str, str], float],
                  iterations: int = 500, tolerance: float = 1e-10) -> dict[str, float]:
    """Bradley-Terry strengths from pairwise win counts.

    ``wins[(i, j)]`` = number of times i beat j.  Fitted with Hunter's MM
    algorithm; strengths are normalised to geometric mean 1, so a strength
    of 2.0 vs 1.0 implies P(win) = 2/3 head-to-head.  A small prior
    (0.5 pseudo-win and pseudo-loss against every opponent faced) keeps
    undefeated/winless models finite instead of diverging.
    """
    models = sorted({m for pair in wins for m in pair})
    if len(models) < 2:
        raise ValueError("bradley_terry needs at least two models")
    w: dict[tuple[str, str], float] = {}
    opponents: dict[str, set[str]] = {m: set() for m in models}
    for (i, j), count in wins.items():
        if count < 0:
            raise ValueError("win counts must be non-negative")
        w[(i, j)] = w.get((i, j), 0.0) + float(count)
        opponents[i].add(j)
        opponents[j].add(i)
    total_wins = {m: sum(w.get((m, o), 0.0) + 0.5 for o in opponents[m])
                  for m in models}
    games = {(i, j): w.get((i, j), 0.0) + w.get((j, i), 0.0) + 1.0
             for i in models for j in opponents[i]}
    strength = {m: 1.0 for m in models}
    for _ in range(iterations):
        updated = {}
        for m in models:
            denom = sum(games[(m, o)] / (strength[m] + strength[o])
                        for o in opponents[m])
            updated[m] = total_wins[m] / denom if denom else strength[m]
        # Normalise to geometric mean 1 each sweep for identifiability.
        geo = math.exp(mean([math.log(max(v, 1e-300)) for v in updated.values()]))
        updated = {m: v / geo for m, v in updated.items()}
        delta = max(abs(updated[m] - strength[m]) for m in models)
        strength = updated
        if delta < tolerance:
            break
    return strength
