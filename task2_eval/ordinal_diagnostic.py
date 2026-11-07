"""Is blur level an ordered continuum in the EEG? (diagnostic before trying ordinal models)

Same LOSO folds and flash averaging as the harness, binned logistic regression:
  1. pairwise 2-class accuracy: NV vs MDV, MDV vs HDV, NV vs HDV
  2. "extreme" model trained only on NV vs HDV, then used to score the held-out
     person's MDV data too. If MDV is intermediate, its score should sit between
     NV and HDV, both on average and within each person.

  py task2_eval/ordinal_diagnostic.py --data data/preprocessed --k 5 10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from averaging import average_flashes  # noqa: E402
from harness import _folds, load_npz  # noqa: E402
from models import BinnedLR  # noqa: E402
from splits import load_splits  # noqa: E402

PAIRS = [(0, 1), (1, 2), (0, 2)]
NAMES = {0: "NV", 1: "MDV", 2: "HDV"}


def run(data, k, seed=0):
    X, y, subject, run_, group = data["X"], data["y"], data["subject"], data["run"], data["stim_channel"]
    info = {"ch_names": list(data["ch_names"]), "times": np.asarray(data["times"]), "sfreq": data["sfreq"]}
    pair_acc = {p: [] for p in PAIRS}
    per_person = []
    for fi, (label, m) in enumerate(_folds(load_splits(), "loso", subject, y, run_, use_val=False)):
        base = seed * 100_000 + fi * 10
        tr = average_flashes(X[m["train"]], y[m["train"]], subject[m["train"]], run_[m["train"]], k,
                             group=group[m["train"]], seed=base)
        te = average_flashes(X[m["test"]], y[m["test"]], subject[m["test"]], run_[m["test"]], k,
                             group=group[m["test"]], seed=base + 1)
        for a, b in PAIRS:
            st, se = np.isin(tr["y"], [a, b]), np.isin(te["y"], [a, b])
            clf = BinnedLR(info).fit(tr["X"][st], tr["y"][st])
            pair_acc[(a, b)].append(balanced_accuracy_score(te["y"][se], clf.predict(te["X"][se])))
            if (a, b) == (0, 2):
                score = clf.predict_proba(te["X"])[:, 1]  # P(HDV) for ALL test classes, incl. MDV
                means = [score[te["y"] == c].mean() for c in (0, 1, 2)]
                yt = te["y"]
                per_person.append({
                    "label": label, "means": means,
                    "auc_nv_mdv": roc_auc_score(yt[yt != 2] == 1, score[yt != 2]),
                    "auc_mdv_hdv": roc_auc_score(yt[yt != 0] == 2, score[yt != 0]),
                    "mdv_called_hdv": float((score[yt == 1] > 0.5).mean()),
                })
    return pair_acc, per_person


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--k", type=int, nargs="+", default=[5, 10])
    args = ap.parse_args()
    data = load_npz(args.data)
    for k in args.k:
        pair_acc, pp = run(data, k)
        print(f"\nPUBLIC DATASET | binned LR | LOSO 18 folds | k={k}")
        print("1) pairwise balanced accuracy (chance 0.5):")
        for (a, b), v in pair_acc.items():
            v = np.array(v)
            print(f"   {NAMES[a]:>3} vs {NAMES[b]:<3}  {v.mean():.3f} +/- {v.std(ddof=1):.3f}   "
                  f"p={stats.ttest_1samp(v, 0.5, alternative='greater').pvalue:.1e}")
        M = np.array([p["means"] for p in pp])
        between = ((M[:, 0] < M[:, 1]) & (M[:, 1] < M[:, 2])).sum()
        pos = (M[:, 1] - M[:, 0]) / (M[:, 2] - M[:, 0])  # 0 = at NV, 1 = at HDV (per person)
        print("2) NV-vs-HDV model scoring all three (score = P(HDV)):")
        print(f"   mean score  NV={M[:, 0].mean():.3f}  MDV={M[:, 1].mean():.3f}  HDV={M[:, 2].mean():.3f}")
        print(f"   people with NV < MDV < HDV: {between}/18")
        print(f"   where MDV sits on the NV->HDV line (0=NV, 1=HDV): median {np.median(pos):.2f}, "
              f"IQR {np.percentile(pos, 25):.2f}..{np.percentile(pos, 75):.2f}")
        print(f"   AUC NV vs MDV {np.mean([p['auc_nv_mdv'] for p in pp]):.3f} | "
              f"MDV vs HDV {np.mean([p['auc_mdv_hdv'] for p in pp]):.3f}   (0.5 = indistinguishable)")
        print(f"   MDV averages scored as HDV (>0.5): {np.mean([p['mdv_called_hdv'] for p in pp]):.2f}")


if __name__ == "__main__":
    main()
