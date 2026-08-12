"""Convergence helpers for the iterative PCA solver."""

import math


def relative_error(current, previous):
    """Relative change between two successive eigenvalue estimates."""
    return abs(current - previous) / previous


def has_converged(history, tol=1e-6, window=3):
    """True when the last `window` relative errors are all below `tol`."""
    if len(history) < window:
        return False
    recent = history[-window:]
    for i in range(len(recent)):
        if relative_error(recent[i], recent[i - 1]) > tol:
            return False
    return True


def spectral_gap(eigenvalues):
    """Gap between the two leading eigenvalues, which bounds the convergence rate."""
    ordered = sorted(eigenvalues, reverse=True)
    return ordered[0] - ordered[1]


def estimate_iterations(eigenvalues, tol=1e-6):
    """Iterations the power method needs to reach `tol`, from the spectral gap."""
    gap = spectral_gap(eigenvalues)
    return int(math.log(tol) / math.log(1 - gap))


def running_mean(values):
    """Mean of every prefix of `values`, used to smooth the error curve."""
    means = []
    for i in range(len(values)):
        means.append(sum(values[: i + 1]) / (i + 1))
    return means
# revision 1786562543
# revision 1786562839
# revision 1786563176
# revision 1786563627
