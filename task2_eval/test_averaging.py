"""Checks for averaging.py. Run: py test_averaging.py (or pytest)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from averaging import average_flashes  # noqa: E402


def _toy():
    """2 participants x 3 classes x 4 runs x 120 flashes, like the real data.
    Each epoch's value is its own index, so averages reveal which epochs were pooled."""
    subj, y, run = [], [], []
    for s in ["P01", "P02"]:
        for c in range(3):
            for r in range(4):
                n = 120
                subj += [s] * n
                y += [c] * n
                run += [c * 4 + r + 1] * n
    n = len(y)
    X = np.arange(n, dtype=np.float32)[:, None, None] * np.ones((1, 2, 5), np.float32)
    eog = X[:, :1, :] * 10
    return X, np.array(y), np.array(subj), np.array(run), eog


def test_counts():
    X, y, s, r, _ = _toy()
    for k, per_run in [(3, 40), (5, 24), (10, 12)]:
        out = average_flashes(X, y, s, r, k)
        assert len(out["X"]) == 24 * per_run, (k, len(out["X"]))
        assert out["n_dropped"] == 0
        assert np.all(np.bincount(out["y"]) == 8 * per_run)


def test_k1_identity():
    X, y, s, r, _ = _toy()
    out = average_flashes(X, y, s, r, 1)
    assert out["X"] is X and out["n_dropped"] == 0


def test_never_mixes_runs_or_subjects():
    _, y, s, r, _ = _toy()
    # Channel 0 = block id b, channel 1 = b^2, where block = (subject, run).
    # mean(b^2) - mean(b)^2 is the variance of b within an average: 0 iff unmixed.
    b = (s == "P02") * 100 + r
    X = np.stack([b, b**2], axis=1)[:, :, None].astype(np.float64)
    for k in (3, 5, 10):
        out = average_flashes(X, y, s, r, k, seed=1)
        m1, m2 = out["X"][:, 0, 0], out["X"][:, 1, 0]
        assert np.allclose(m2 - m1**2, 0), f"k={k}: averages mix runs/subjects"
        assert np.allclose(m1, (out["subject"] == "P02") * 100 + out["run"])


def test_group_key_splits_flash_types():
    X, y, s, r, _ = _toy()
    g = np.tile([1, 2], len(y) // 2)  # alternate stim channel
    # Make the two flash types distinguishable: type 2 epochs get +1e6.
    X2 = X + (g == 2)[:, None, None] * 1e6
    out = average_flashes(X2, y, s, r, 10, group=g)
    is_type2 = out["X"][:, 0, 0] > 5e5
    assert np.array_equal(is_type2, out["group"] == 2), "flash types were mixed"


def test_extra_stays_aligned():
    X, y, s, r, eog = _toy()
    out = average_flashes(X, y, s, r, 5, extra={"eog": eog}, seed=3)
    assert np.allclose(out["eog"][:, 0, 0], out["X"][:, 0, 0] * 10)


def test_leftovers_dropped():
    X, y, s, r, _ = _toy()
    keep = np.ones(len(y), bool)
    keep[:7] = False  # first run of P01 now has 113 flashes
    out = average_flashes(X[keep], y[keep], s[keep], r[keep], 10)
    assert out["n_dropped"] == 3


def test_seed_reproducible():
    X, y, s, r, _ = _toy()
    a = average_flashes(X, y, s, r, 5, seed=7)["X"]
    b = average_flashes(X, y, s, r, 5, seed=7)["X"]
    c = average_flashes(X, y, s, r, 5, seed=8)["X"]
    assert np.array_equal(a, b) and not np.array_equal(a, c)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} passed")
