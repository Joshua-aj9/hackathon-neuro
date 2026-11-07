r"""Stand-alone EEGNet check on ONE participant (no harness needed).

Split: within each blur condition, the LAST run is held out for testing (run-wise split, no leakage
between flashes of the same run). This is only a smoke test; real results come from LOSO in task2_eval.

    python task3_cnn\smoke_test.py preprocessed_visual_eeg\P01_blur.npz
    python task3_cnn\smoke_test.py preprocessed_visual_eeg\P01_blur.npz --unicorn --sfreq 250
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eegnet import EEGNetClassifier  # noqa: E402
from prep import UNICORN, downsample, load_blur_npz, select_channels  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("npz")
ap.add_argument("--unicorn", action="store_true", help="use only the 8 Unicorn channels")
ap.add_argument("--sfreq", type=float, default=250.0, help="downsample to this rate (default 250)")
ap.add_argument("--epochs", type=int, default=30)
args = ap.parse_args()

d = load_blur_npz(args.npz)
print("keys in file:", d["keys"])
X, y, run, ch = d["X"], d["y"], np.asarray(d["run"]), d["ch_names"]
print(f"loaded X {X.shape} at {d['sfreq']:.0f} Hz, classes {np.bincount(y)}")
if args.unicorn:
    X = select_channels(X, ch, UNICORN)
X = downsample(X, d["sfreq"], args.sfreq)
print(f"model input X {X.shape} at {args.sfreq:.0f} Hz")

test = np.zeros(len(y), bool)
for c in np.unique(y):
    test |= (y == c) & (run == run[y == c].max())
print(f"train {np.sum(~test)} epochs | test {np.sum(test)} epochs (last run of each condition)")

t0 = time.time()
clf = EEGNetClassifier(sfreq=args.sfreq, epochs=args.epochs).fit(X[~test], y[~test])
pred = clf.predict(X[test])
print(f"trained in {time.time() - t0:.0f} s")
print(f"balanced accuracy: {balanced_accuracy_score(y[test], pred):.3f}  (chance 0.333)  [PUBLIC DATASET, single subject, run-wise split]")
print("confusion matrix (rows = true normal/moderate/heavy):")
print(confusion_matrix(y[test], pred))
