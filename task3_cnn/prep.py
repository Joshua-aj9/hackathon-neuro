"""Load a team *_blur.npz file and optionally pick channels / downsample."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

UNICORN = ["Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8"]


def _pick(d, names, what):
    for n in names:
        if n in d.files:
            return d[n]
    raise KeyError(f"no {what} key in file; keys are {d.files}")


def load_blur_npz(path):
    """Return dict with X (epochs, ch, time), y, run, ch_names, sfreq. Prints keys so mismatches are obvious."""
    with np.load(path, allow_pickle=False) as d:
        out = dict(
            X=_pick(d, ["X", "epochs", "data"], "epochs").astype(np.float32),
            y=_pick(d, ["y", "labels", "cond"], "label").astype(int),
            run=_pick(d, ["run", "runID", "runs"], "run"),
            ch_names=[str(c) for c in _pick(d, ["ch_names", "channels", "labels_ch"], "channel names")],
            sfreq=float(_pick(d, ["sfreq", "srate", "fs"], "sampling rate")),
            keys=list(d.files),
        )
    return out


def select_channels(X, ch_names, wanted):
    missing = [c for c in wanted if c not in ch_names]
    if missing:
        raise ValueError(f"channels not in data: {missing}")
    return X[:, [ch_names.index(c) for c in wanted], :]


def downsample(X, sfreq, target):
    if sfreq == target:
        return X
    up, down = int(target), int(sfreq)
    g = np.gcd(up, down)
    return resample_poly(X, up // g, down // g, axis=-1).astype(np.float32)


def find_files(folder):
    return sorted(Path(folder).glob("*_blur.npz"))
