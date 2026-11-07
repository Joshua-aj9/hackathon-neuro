"""Per-participant alignment for cross-subject EEG (Task 2, Josh).

People differ a lot in overall signal size and spatial covariance (skull,
electrode contact, head shape), which is the main source of cross-subject error.
Alignment puts every participant on a common footing using ONLY that
participant's own unlabelled epochs, so it uses no labels and nothing from other
people. In the live demo it needs ~30 s of flashes from the new person, which
the demo records anyway.

Methods
-------
scale  Divide each channel by that participant's SD for the channel (pooled over
       all their epochs and samples). No centering, so the ERP itself is untouched.
ea     Euclidean alignment (He & Wu 2019, IEEE TBME): whiten each participant with
       the inverse square root of their mean epoch covariance, X <- R^-1/2 X.

Neither subtracts a mean, so the statistics are dominated by background EEG and
noise rather than by which blur conditions the recording contains.
"""
from __future__ import annotations

import numpy as np

METHODS = ("scale", "ea")


def _ea_matrix(X, eps=1e-6):
    C = np.einsum("nct,ndt->cd", X, X, dtype=np.float64) / (X.shape[0] * X.shape[2])
    C += eps * np.trace(C) / len(C) * np.eye(len(C))  # tiny ridge for stability
    w, V = np.linalg.eigh(C)
    return (V / np.sqrt(w)) @ V.T


def align(X, subject, method: str) -> np.ndarray:
    """Return a per-participant aligned copy of X (epochs x channels x time)."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    subject = np.asarray(subject)
    out = np.empty_like(X, dtype=np.float32)
    for s in np.unique(subject):
        m = subject == s
        Xs = X[m].astype(np.float64)
        if method == "scale":
            sd = Xs.std(axis=(0, 2), keepdims=True) + 1e-12
            out[m] = Xs / sd
        else:
            out[m] = np.einsum("cd,ndt->nct", _ea_matrix(Xs), Xs)
    return out
