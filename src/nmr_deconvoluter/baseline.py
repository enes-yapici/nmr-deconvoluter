"""Baseline estimation."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def baseline_als(
    y: np.ndarray,
    lam: float = 1e7,
    p: float = 1e-5,
    n_iter: int = 20,
    tol: float = 1e-6,
) -> np.ndarray:
    """Asymmetric least squares baseline (Eilers & Boelens, 2005).

    Parameters
    ----------
    y : array
        Signal.
    lam : float
        Smoothness penalty. Larger values give a stiffer baseline (typically 1e4–1e9).
    p : float
        Asymmetry. Points above the baseline get weight ``p``, points below get
        ``1 - p``. Small values (1e-5–1e-2) keep the baseline under the peaks.
    n_iter : int
        Maximum number of reweighting iterations.
    tol : float
        Stop early once the relative change of the baseline falls below this value.
    """
    y = np.asarray(y, dtype=float)
    n = y.size
    D = sparse.diags([1.0, -2.0, 1.0], [0, -1, -2], shape=(n, n - 2))
    penalty = lam * (D @ D.T)
    w = np.ones(n)
    z = y
    for _ in range(n_iter):
        W = sparse.spdiags(w, 0, n, n)
        z_new = spsolve((W + penalty).tocsc(), w * y)
        converged = np.linalg.norm(z_new - z) <= tol * max(np.linalg.norm(z), 1e-12)
        z = z_new
        w = np.where(y > z, p, 1.0 - p)
        if converged:
            break
    return z
