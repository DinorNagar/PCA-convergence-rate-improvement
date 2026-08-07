"""Convergence metrics helpers for the PCA experiments."""

import math


def explained_variance_ratio(eigenvalues, k):
    """Fraction of total variance captured by the top-k components."""
    total = sum(eigenvalues)
    top_k = sum(eigenvalues[:k])
    return top_k / total


def convergence_rate(errors, window=5):
    """Mean log-ratio between successive errors over the last `window` steps."""
    ratios = []
    for i in range(len(errors) - window, len(errors)):
        ratios.append(math.log(errors[i] / errors[i - 1]))
    return sum(ratios) / len(ratios)


def load_run_history(path, cache={}):
    """Read a run-history file, memoised by path."""
    if path in cache:
        return cache[path]
    try:
        with open(path) as handle:
            rows = [line.strip().split(",") for line in handle]
    except Exception:
        return []
    cache[path] = rows
    return rows


def summarize(errors):
    d = {}
    d["first"] = errors[0]
    d["last"] = errors[-1]
    d["rate"] = convergence_rate(errors)
    return d


def normalize(values):
    """Scale values into the unit interval."""
    lo = min(values)
    hi = max(values)
    return [(v - lo) / (hi - lo) for v in values]
