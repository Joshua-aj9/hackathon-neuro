"""EEGNet (Lawhern et al., 2018, J. Neural Eng. 15:056013) in plain PyTorch, with a scikit-learn style wrapper.

    clf = EEGNetClassifier(sfreq=250)
    clf.fit(X_train, y_train)          # X: (epochs, channels, time), y: 0/1/2
    proba = clf.predict_proba(X_test)  # (epochs, 3)

The wrapper has fit / predict / predict_proba, so it can be dropped into task2_eval's harness
the same way as the baseline models once that is ready.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class EEGNet(nn.Module):
    def __init__(self, n_chans: int, n_times: int, n_classes: int = 3, F1: int = 8, D: int = 2,
                 F2: int = 16, kern_length: int = 64, dropout: float = 0.25):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, kern_length), padding="same", bias=False),     # temporal filters
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_chans, 1), groups=F1, bias=False),          # spatial (depthwise) filters
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 15), padding="same", groups=F1 * D, bias=False),  # separable conv
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            n_feat = self.block2(self.block1(torch.zeros(1, 1, n_chans, n_times))).numel()
        self.classify = nn.Linear(n_feat, n_classes)

    def forward(self, x):                      # x: (batch, chans, times)
        x = self.block2(self.block1(x.unsqueeze(1)))
        return self.classify(x.flatten(1))


class EEGNetClassifier:
    """fit / predict / predict_proba wrapper. Standardises each channel with TRAINING statistics only."""

    def __init__(self, sfreq: float = 250.0, n_classes: int = 3, epochs: int = 30, batch_size: int = 64,
                 lr: float = 1e-3, dropout: float = 0.25, seed: int = 0, device: str | None = None,
                 verbose: bool = True):
        self.sfreq, self.n_classes, self.epochs, self.batch_size = sfreq, n_classes, epochs, batch_size
        self.lr, self.dropout, self.seed, self.verbose = lr, dropout, seed, verbose
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _scale(self, X):
        return ((X - self.mean_) / self.std_).astype(np.float32)

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        self.mean_ = X.mean(axis=(0, 2), keepdims=True)
        self.std_ = X.std(axis=(0, 2), keepdims=True) + 1e-6
        Xs = self._scale(X)
        self.n_chans_, self.n_times_ = X.shape[1], X.shape[2]
        kern = int(self.sfreq // 4) | 1                 # ~250 ms temporal kernel, odd length
        self.model_ = EEGNet(X.shape[1], X.shape[2], self.n_classes, kern_length=kern,
                             dropout=self.dropout).to(self.device)
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss()
        for ep in range(self.epochs):
            self.model_.train()
            order = rng.permutation(len(Xs))
            total = 0.0
            for i in range(0, len(order), self.batch_size):
                idx = order[i:i + self.batch_size]
                xb = torch.from_numpy(Xs[idx]).to(self.device)
                yb = torch.from_numpy(y[idx]).to(self.device)
                opt.zero_grad()
                loss = loss_fn(self.model_(xb), yb)
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            if self.verbose and (ep == 0 or (ep + 1) % 5 == 0):
                print(f"  epoch {ep + 1}/{self.epochs}  train loss {total / len(Xs):.3f}", flush=True)
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        self.model_.eval()
        Xs = self._scale(np.asarray(X, dtype=np.float32))
        out = [torch.softmax(self.model_(torch.from_numpy(Xs[i:i + 512]).to(self.device)), dim=1).cpu().numpy()
               for i in range(0, len(Xs), 512)]
        return np.concatenate(out)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def save(self, path):
        """Save everything needed to rebuild the model for the live demo."""
        torch.save({"state": self.model_.state_dict(), "mean": self.mean_, "std": self.std_,
                    "n_chans": self.n_chans_, "n_times": self.n_times_, "sfreq": self.sfreq,
                    "n_classes": self.n_classes, "dropout": self.dropout}, path)

    @classmethod
    def load(cls, path, device=None):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        clf = cls(sfreq=ck["sfreq"], n_classes=ck["n_classes"], dropout=ck["dropout"], device=device, verbose=False)
        clf.mean_, clf.std_ = ck["mean"], ck["std"]
        clf.n_chans_, clf.n_times_ = ck["n_chans"], ck["n_times"]
        clf.model_ = EEGNet(clf.n_chans_, clf.n_times_, clf.n_classes, kern_length=int(clf.sfreq // 4) | 1,
                            dropout=clf.dropout).to(clf.device)
        clf.model_.load_state_dict(ck["state"])
        clf.model_.eval()
        return clf
