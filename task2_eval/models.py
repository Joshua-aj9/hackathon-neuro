"""Classic (non-deep) models for 20/20 Hz (Task 2, Josh).

All follow the harness interface: Model(info).fit(X, y) / .predict(X), with X as
epochs x channels x time in uV. Everything data-dependent (peak windows, scalers)
is learned inside fit(), i.e. from the training fold only. Hyperparameters are
fixed up front and NOT tuned on test folds.

P1N1Baseline   The "classic approach to beat". The P1 and N1 latencies come from the
               training fold's grand-average occipital ERP (all classes pooled, so no
               label information is used). Each epoch then gets its peak amplitude and
               peak latency in a +/-30 ms window around those latencies, per occipital
               channel. Features -> StandardScaler -> logistic regression.
               It does NOT assume blur makes peaks smaller/later; the classifier
               learns the direction.
BinnedLR       Mean amplitude in 50 ms bins (0-600 ms) on every channel -> scaler ->
               logistic regression. A stronger linear baseline, and the model used for
               the EOG-only control so that EEG and EOG get the same classifier.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# No O1/O2 in this dataset; these are the occipital/parieto-occipital channels present.
OCCIPITAL = ["Oz", "PO7", "PO8", "PO3", "PO4", "IZ", "O1", "O2"]


def _logreg(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))


class P1N1Baseline:
    name = "p1n1_logreg"
    P1_SEARCH = (0.06, 0.16)  # s, where to look for the grand-average P1
    N1_SEARCH = (0.12, 0.26)  # s, N1 searched after the P1
    HALF = 0.03               # s, per-epoch peak window half-width

    def __init__(self, info, C=1.0):
        names = [n.upper() for n in info["ch_names"]]
        self.picks = [names.index(c.upper()) for c in OCCIPITAL if c.upper() in names]
        if not self.picks:
            raise ValueError(f"no occipital channels among {info['ch_names']}")
        self.pick_names = [info["ch_names"][i] for i in self.picks]
        self.t = np.asarray(info["times"])
        self.C = C

    def _peak(self, ga, lo, hi, sign):
        w = (self.t >= lo) & (self.t <= hi)
        return self.t[w][np.argmax(sign * ga[w])]

    def _features(self, X):
        Xo = X[:, self.picks]
        feats = []
        for lat, sign in [(self.p1_lat, 1), (self.n1_lat, -1)]:
            w = (self.t >= lat - self.HALF) & (self.t <= lat + self.HALF)
            seg = sign * Xo[:, :, w]
            i = seg.argmax(axis=-1)
            feats.append(sign * np.take_along_axis(seg, i[..., None], -1)[..., 0])  # amplitude
            feats.append(self.t[w][i])                                              # latency
        return np.concatenate(feats, axis=1)

    def fit(self, X, y, **_):
        ga = X[:, self.picks].mean(axis=(0, 1))  # training data only, classes pooled
        self.p1_lat = self._peak(ga, *self.P1_SEARCH, +1)
        self.n1_lat = self._peak(ga, max(self.N1_SEARCH[0], self.p1_lat + 0.02), self.N1_SEARCH[1], -1)
        self.clf = _logreg(self.C).fit(self._features(X), y)
        return self

    def predict(self, X):
        return self.clf.predict(self._features(X))

    def predict_proba(self, X):
        return self.clf.predict_proba(self._features(X))


class BinnedLR:
    name = "binned_logreg"

    def __init__(self, info, bin_s=0.05, tmin=0.0, tmax=0.6, C=0.1):
        t = np.asarray(info["times"])
        edges = np.arange(tmin, tmax + 1e-9, bin_s)
        self.bins = [(t >= a) & (t < b) for a, b in zip(edges[:-1], edges[1:])]
        self.C = C

    def _features(self, X):
        return np.concatenate([X[:, :, b].mean(-1) for b in self.bins], axis=1)

    def fit(self, X, y, **_):
        self.clf = _logreg(self.C).fit(self._features(X), y)
        return self

    def predict(self, X):
        return self.clf.predict(self._features(X))

    def predict_proba(self, X):
        return self.clf.predict_proba(self._features(X))


class EEGNetAdapter:
    """Kojo's EEGNetClassifier (task3_cnn/eegnet.py) under the harness interface.

    Downsamples to 250 Hz (Unicorn rate) inside fit/predict; resampling is a fixed
    per-epoch operation, so it cannot leak. Per-channel scaling is done by the
    wrapper from training data only. Fixed 30 epochs, no early stopping, so it
    trains on train+val like the other models (use_val=False).
    """
    name = "eegnet"

    def __init__(self, info, sfreq_out=250.0, epochs=30, seed=0):
        repo = __import__("pathlib").Path(__file__).resolve().parents[1]
        import sys
        sys.path.insert(0, str(repo / "task3_cnn"))
        from eegnet import EEGNetClassifier
        from prep import downsample
        self._down = lambda X: downsample(np.asarray(X, np.float32), info["sfreq"], sfreq_out)
        self.clf = EEGNetClassifier(sfreq=sfreq_out, epochs=epochs, seed=seed, verbose=False)

    def fit(self, X, y, **_):
        self.clf.fit(self._down(X), y)
        return self

    def predict(self, X):
        return self.clf.predict(self._down(X))

    def predict_proba(self, X):
        return self.clf.predict_proba(self._down(X))


MODELS = {"p1n1": P1N1Baseline, "binned": BinnedLR, "eegnet": EEGNetAdapter}
