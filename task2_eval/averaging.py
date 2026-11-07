"""Flash averaging for 20/20 Hz (Task 2, Josh).

Averages k single-flash epochs into one, which raises the ERP signal-to-noise
ratio (noise falls ~1/sqrt(k)). We report accuracy vs k = 1, 3, 5, 10.

Leakage rules (enforced by grouping, but the SPLIT order is on you):
  * Call this AFTER splitting, separately on train and on test.
    Never average the full dataset and then split.
  * Flashes are only averaged within the same participant, run and class.
    (Each run is a single condition, so class is implied by run, but it is in
    the key anyway as a safety net.)
  * Optional `group` adds another key, e.g. stim channel (1 = green-left/red-right,
    2 = red-left/green-right), so averages don't mix the two flash layouts.

Groups are non-overlapping. Leftover flashes that don't fill a group of k are
dropped and counted in `n_dropped`. With 120 flashes per run:
k=3 -> 40 averages, k=5 -> 24, k=10 -> 12, all with nothing dropped.

Usage
-----
    from averaging import average_flashes
    tr = average_flashes(X[m_tr], y[m_tr], subj[m_tr], run[m_tr], k=5,
                         extra={"eog": eog[m_tr]}, seed=0)
    te = average_flashes(X[m_te], y[m_te], subj[m_te], run[m_te], k=5,
                         extra={"eog": eog[m_te]}, seed=0)
    tr["X"], tr["y"], tr["eog"], ...
"""
from __future__ import annotations

import numpy as np

K_VALUES = (1, 3, 5, 10)


def average_flashes(X, y, subject, run, k: int, *, group=None, extra=None,
                    shuffle: bool = True, seed: int = 0) -> dict:
    """Average k flashes within each (subject, run, class[, group]).

    X       : epochs x channels x time
    y, subject, run, group : per-epoch labels (length = n_epochs)
    extra   : optional dict name -> array (epochs x ...), averaged with the exact
              same flash groups (use this for EOG so it stays aligned with EEG)
    shuffle : randomly assign flashes to groups (seeded) instead of in time order
    Returns dict with X, y, subject, run, (group), each extra key, n_dropped.
    """
    X = np.asarray(X)
    y, subject, run = np.asarray(y), np.asarray(subject), np.asarray(run)
    n = len(X)
    extra = {name: np.asarray(a) for name, a in (extra or {}).items()}
    arrays = [y, subject, run] + ([np.asarray(group)] if group is not None else [])
    for name, a in [("y", y), ("subject", subject), ("run", run)] + list(extra.items()):
        if len(a) != n:
            raise ValueError(f"{name} has length {len(a)}, X has {n} epochs")
    if k < 1:
        raise ValueError("k must be >= 1")

    if k == 1:  # identity: keep order, copy nothing extra
        out = {"X": X, "y": y, "subject": subject, "run": run, "n_dropped": 0}
        if group is not None:
            out["group"] = np.asarray(group)
        out.update(extra)
        return out

    # Collect epoch indices per key; sort keys so output order is deterministic.
    buckets: dict[tuple, list[int]] = {}
    for i, key in enumerate(zip(*(a.tolist() for a in arrays))):
        buckets.setdefault(key, []).append(i)

    rng = np.random.default_rng(seed)
    chunks, keys, n_dropped = [], [], 0
    for key in sorted(buckets):
        idx = np.asarray(buckets[key])
        if shuffle:
            idx = rng.permutation(idx)
        n_full = len(idx) // k
        n_dropped += len(idx) - n_full * k
        if n_full:
            chunks.append(idx[: n_full * k].reshape(n_full, k))
            keys += [key] * n_full

    if not chunks:
        raise ValueError(f"no group has >= {k} flashes")
    chunks = np.concatenate(chunks)  # n_avg x k epoch indices

    def avg(a):
        return a[chunks].mean(axis=1, dtype=np.float64).astype(a.dtype if a.dtype.kind == "f" else np.float32)

    out = {
        "X": avg(X),
        "y": y[chunks[:, 0]],
        "subject": subject[chunks[:, 0]],
        "run": run[chunks[:, 0]],
        "n_dropped": n_dropped,
    }
    if group is not None:
        out["group"] = np.asarray(group)[chunks[:, 0]]
    for name, a in extra.items():
        out[name] = avg(a)
    return out
