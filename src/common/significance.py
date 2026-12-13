"""
Paired significance tests for comparing two runs on the same queries.

Two tests, both two-sided:
  * randomization (permutation) test on the *micro* metric COLIEE reports:
    for each query, the two systems' counts (true positives, predicted,
    relevant) are swapped with probability 1/2, and we count how often the
    shuffled difference in micro F1 (or micro recall) is at least as large as
    the observed one;
  * paired t-test on per-query F1 (or recall).

numpy only (no scipy): the t distribution's tail is computed from the
regularized incomplete beta function.
"""
import math

import numpy as np


def per_query_counts(run, labels, qids, k):
    """Array of shape (queries, 3): true positives, predicted, relevant at cutoff k."""
    rows = []
    for qid in qids:
        gold = set(labels.get(qid, [])) - {qid}
        top = run.get(qid, [])[:k]
        rows.append((len(gold.intersection(top)), len(top), len(gold)))
    return np.array(rows, dtype=float)


def micro_f1(counts):
    tp, pred, rel = counts.sum(axis=-2).T if counts.ndim == 3 else counts.sum(axis=0)
    p = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    r = np.divide(tp, rel, out=np.zeros_like(tp), where=rel > 0)
    return np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)


def micro_recall(counts):
    tp, _, rel = counts.sum(axis=-2).T if counts.ndim == 3 else counts.sum(axis=0)
    return np.divide(tp, rel, out=np.zeros_like(tp), where=rel > 0)


def per_query_f1(counts):
    tp, pred, rel = counts.T
    p = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    r = np.divide(tp, rel, out=np.zeros_like(tp), where=rel > 0)
    return np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)


def per_query_recall(counts):
    tp, _, rel = counts.T
    return np.divide(tp, rel, out=np.zeros_like(tp), where=rel > 0)


def randomization_test(counts_a, counts_b, metric, trials=10000, seed=0):
    """Two-sided p-value for metric(a) - metric(b), swapping each query's counts at random."""
    rng = np.random.default_rng(seed)
    observed = abs(float(metric(counts_a) - metric(counts_b)))
    hits = 0
    batch = 1000
    for start in range(0, trials, batch):
        n = min(batch, trials - start)
        swap = rng.random((n, len(counts_a), 1)) < 0.5
        a = np.where(swap, counts_b, counts_a)  # (n, queries, 3)
        b = np.where(swap, counts_a, counts_b)
        diffs = np.abs(metric(a) - metric(b))
        hits += int(np.sum(diffs >= observed - 1e-12))
    return (hits + 1) / (trials + 1)


def _betacf(a, b, x, iters=300, eps=1e-14):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / d if abs(d) > 1e-300 else 1e300
    h = d
    for m in range(1, iters + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1 / d if abs(d) > 1e-300 else 1e300
        c = 1 + aa / c if abs(c) > 1e-300 else 1e300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1 / d if abs(d) > 1e-300 else 1e300
        c = 1 + aa / c if abs(c) > 1e-300 else 1e300
        delta = d * c
        h *= delta
        if abs(delta - 1) < eps:
            break
    return h


def _betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                     + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    return 1 - front * _betacf(b, a, 1 - x) / b


def paired_t_test(x, y):
    """(t statistic, two-sided p-value) for paired samples x and y."""
    diff = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    n = len(diff)
    sd = diff.std(ddof=1)
    if n < 2 or sd == 0:
        return 0.0, 1.0
    t = diff.mean() / (sd / math.sqrt(n))
    df = n - 1
    p = _betainc(df / 2, 0.5, df / (df + t * t))
    return float(t), float(p)
