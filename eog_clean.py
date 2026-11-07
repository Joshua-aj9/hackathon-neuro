#!/usr/bin/env python3
"""Make an EOG-cleaned copy of the preprocessed epochs (regression method).

For each participant, estimate how much of HEOG and VEOG leaks into every EEG
channel and subtract it:

    EEG_ch(t) = b_h * HEOG(t) + b_v * VEOG(t) + brain(t)
    cleaned   = EEG - B @ EOG,   B = (channels x 2), least squares

B is fitted per participant on all of that participant's epochs (all samples,
all conditions pooled). It uses EEG and EOG only, never the blur labels, so it is
a fixed preprocessing step like re-referencing and does not leak labels.
Input epochs are already 0.5-30 Hz filtered and baseline-corrected, so no
intercept is needed.

Caveat for the pitch: regression also removes any brain signal that happens to
be correlated with the EOG channels, so it is slightly conservative.

Usage
-----
  py eog_clean.py data/preprocessed data/preprocessed_eogclean
  py task2_eval/run_eval.py --data data/preprocessed_eogclean --model binned --eeg eog-clean

Output: same *_blur.npz layout (X replaced, everything else copied) plus
`eog_beta` (channels x 2) and a note added to preprocessing_json.
Method: Gratton-style EOG regression (Gratton, Coles & Donchin 1983), NumPy only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def fit_beta(X, eog):
    """Least-squares propagation weights B (channels x 2) from EOG to EEG."""
    eeg = np.moveaxis(X, 1, 0).reshape(X.shape[1], -1).astype(np.float64)   # ch x (epochs*time)
    e = np.moveaxis(eog, 1, 0).reshape(eog.shape[1], -1).astype(np.float64)  # 2 x (epochs*time)
    return np.linalg.solve(e @ e.T, e @ eeg.T).T


def clean(X, eog, beta):
    return (X - np.einsum("ce,net->nct", beta, eog)).astype(np.float32)


def max_abs_corr(X, eog, picks):
    """Max |r| between each picked EEG channel and either EOG channel (pooled samples)."""
    e = np.moveaxis(eog, 1, 0).reshape(eog.shape[1], -1)
    out = []
    for c in picks:
        x = X[:, c].reshape(-1)
        out.append(max(abs(np.corrcoef(x, e[j])[0, 1]) for j in range(e.shape[0])))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input_dir", type=Path)
    ap.add_argument("output_dir", type=Path)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_ch = ["Fp1", "Fp2", "F7", "F8", "Fz", "Oz", "PO7", "PO8"]
    print(f"{'subj':5} " + " ".join(f"{c:>11}" for c in report_ch) + "   (max |r| with EOG: before -> after)")
    for p in sorted(args.input_dir.glob("*_blur.npz")):
        with np.load(p, allow_pickle=False) as d:
            data = {k: d[k] for k in d.files}
        X, eog = data["X"], data["eog"]
        names = data["ch_names"].tolist()
        beta = fit_beta(X, eog)
        Xc = clean(X, eog, beta)
        picks = [names.index(c) for c in report_ch if c in names]
        before, after = max_abs_corr(X, eog, picks), max_abs_corr(Xc, eog, picks)
        print(f"{str(data['subject']):5} " + " ".join(f"{b:.2f}->{a:.2f}".rjust(11) for b, a in zip(before, after)))
        data["X"] = Xc
        data["eog_beta"] = beta.astype(np.float32)
        qc = json.loads(str(data["preprocessing_json"]))
        qc["eog_cleaning"] = ("Gratton-style regression: EEG minus B @ [HEOG, VEOG], B fitted by least "
                              "squares per participant on all epochs (labels not used).")
        data["preprocessing_json"] = np.asarray(json.dumps(qc))
        np.savez_compressed(args.output_dir / p.name, **data)
    print(f"\nwrote cleaned copies to {args.output_dir}")


if __name__ == "__main__":
    main()
