"""Shared train/test splits for 20/20 Hz (Task 2, Josh).

Splits are defined by participant ID and run, never by epoch index, so they stay
valid whatever epoching produces. Every model should load `splits.json` and call
`fold_masks()` to get boolean masks over its own epoch arrays.

Schemes
-------
loso     Leave-one-subject-out over P01-P18 (18 folds). Each fold also names 2
         validation participants drawn from the training pool, for models that need
         early stopping or tuning (EEGNet). Models that don't tune (the baseline)
         train on train+val: call fold_masks(..., use_val=False).
runwise  Within-subject only, for developing on P01 before more files exist.
         Fold i tests on the i-th run of *each* condition (runs ranked by runID,
         which is chronological) and trains on the other three. Pass ONE
         participant's arrays at a time. Caveat: within a participant, condition is
         tied to recording time, so run-wise accuracy can be inflated by drift.
         LOSO is the headline result.

Usage
-----
    py task2_eval/splits.py                         # write task2_eval/splits.json
    py task2_eval/splits.py --check P01.mat P02.mat # sanity-check masks on real metadata

    from splits import load_splits, fold_masks
    s = load_splits()
    for fold in available_folds(s, "loso", subject):
        m = fold_masks(s, "loso", fold, subject, y, run, use_val=True)
        X[m["train"]], X[m["val"]], X[m["test"]]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SUBJECTS = [f"P{i:02d}" for i in range(1, 19)]
CLASSES = [0, 1, 2]  # NV, MDV, HDV (blur experiment, bciexp{1}). Monocular cond 3-5 is out of scope.
SEED = 2020
N_VAL = 2
N_RUNS_PER_COND = 4
SPLITS_PATH = Path(__file__).with_name("splits.json")


def make_splits(subjects=SUBJECTS, seed=SEED, n_val=N_VAL) -> dict:
    rng = np.random.default_rng(seed)
    loso = []
    for i, test in enumerate(subjects):
        rest = [s for s in subjects if s != test]
        val = sorted(rng.choice(rest, size=n_val, replace=False).tolist())
        loso.append({
            "fold": i,
            "test": [test],
            "val": val,
            "train": [s for s in rest if s not in val],
        })
    runwise = [
        {
            "fold": i,
            "test_run_in_cond": [i + 1],
            "train_run_in_cond": [r for r in range(1, N_RUNS_PER_COND + 1) if r != i + 1],
        }
        for i in range(N_RUNS_PER_COND)
    ]
    return {
        "description": "20/20 Hz shared splits. Do not regenerate per model; everyone uses this file.",
        "seed": seed,
        "classes": {"0": "NV normal", "1": "MDV moderate (6/18)", "2": "HDV high (6/60)"},
        "subjects": list(subjects),
        "loso": loso,
        "runwise": runwise,
    }


def save_splits(splits: dict, path: Path = SPLITS_PATH) -> None:
    path.write_text(json.dumps(splits, indent=2))


def load_splits(path: Path = SPLITS_PATH) -> dict:
    return json.loads(Path(path).read_text())


def run_in_cond(subject, y, run) -> np.ndarray:
    """Rank (1..4) of each epoch's run among the runs of its condition, per participant."""
    subject, y, run = (np.asarray(a) for a in (subject, y, run))
    out = np.zeros(len(run), dtype=int)
    for s in np.unique(subject):
        for c in np.unique(y[subject == s]):
            m = (subject == s) & (y == c)
            runs = np.unique(run[m])  # sorted, runID is chronological
            out[m] = np.searchsorted(runs, run[m]) + 1
    return out


def available_folds(splits: dict, scheme: str, subject) -> list[int]:
    """Folds that can run with the data loaded (LOSO: test participant present)."""
    if scheme == "runwise":
        return [f["fold"] for f in splits["runwise"]]
    present = set(np.unique(np.asarray(subject)).tolist())
    return [f["fold"] for f in splits["loso"] if f["test"][0] in present]


def fold_masks(splits: dict, scheme: str, fold: int, subject, y=None, run=None,
               use_val: bool = False) -> dict[str, np.ndarray]:
    """Boolean train/val/test masks over epochs for one fold.

    subject : per-epoch participant IDs ("P01", ...)
    y, run  : per-epoch class and runID (needed for runwise only)
    use_val : LOSO only. False -> val participants are merged into train.
    """
    subject = np.asarray(subject)
    if y is not None:
        bad = set(np.unique(y).tolist()) - set(CLASSES)
        if bad:
            raise ValueError(f"y contains conditions {sorted(bad)}; only 0/1/2 (NV/MDV/HDV) are in scope")
    f = splits[scheme][fold]
    if scheme == "loso":
        train = np.isin(subject, f["train"] + ([] if use_val else f["val"]))
        val = np.isin(subject, f["val"]) if use_val else np.zeros(len(subject), bool)
        test = np.isin(subject, f["test"])
        # Leakage guard: no participant on both sides.
        assert not set(subject[train]) & set(subject[test]), "subject leak"
        assert not set(subject[val]) & set(subject[test]), "subject leak (val)"
    elif scheme == "runwise":
        if y is None or run is None:
            raise ValueError("runwise needs y and run")
        ric = run_in_cond(subject, y, run)
        train = np.isin(ric, f["train_run_in_cond"])
        test = np.isin(ric, f["test_run_in_cond"])
        val = np.zeros(len(subject), bool)
        # Leakage guard: no (participant, run) on both sides.
        key = np.char.add(subject.astype(str), np.char.add("_", np.asarray(run).astype(str)))
        assert not set(key[train]) & set(key[test]), "run leak"
    else:
        raise ValueError(f"unknown scheme {scheme!r}")
    return {"train": train, "val": val, "test": test}


def _check(mat_paths: list[str]) -> None:
    """Build per-flash metadata from .mat files (10 flashes per trial) and print fold sizes."""
    from scipy.io import loadmat

    subj, ys, runs = [], [], []
    for p in mat_paths:
        m = loadmat(p, simplify_cells=True)
        b = m["bciexp"][0]  # blur experiment, cond 0/1/2
        n_flash = 10
        subj += [m["subject"]["ID"]] * (len(b["cond"]) * n_flash)
        ys.append(np.repeat(np.asarray(b["cond"], int), n_flash))
        runs.append(np.repeat(np.asarray(b["runID"], int), n_flash))
    subj, y, run = np.array(subj), np.concatenate(ys), np.concatenate(runs)
    s = load_splits()

    print("LOSO (use_val=False):")
    for fold in available_folds(s, "loso", subj):
        mk = fold_masks(s, "loso", fold, subj)
        print(f"  fold {fold:2d} test={s['loso'][fold]['test'][0]}  "
              f"train={mk['train'].sum():5d}  test={mk['test'].sum():5d}")

    for sid in np.unique(subj):
        sel = subj == sid
        print(f"Run-wise, {sid} only:")
        for fold in available_folds(s, "runwise", subj[sel]):
            mk = fold_masks(s, "runwise", fold, subj[sel], y[sel], run[sel])
            te_runs = sorted(set(run[sel][mk["test"]].tolist()))
            counts = np.bincount(y[sel][mk["test"]], minlength=3)
            print(f"  fold {fold}  train={mk['train'].sum():4d}  test={mk['test'].sum():4d}  "
                  f"test runIDs={te_runs}  test per class={counts.tolist()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", nargs="*", metavar="MAT", help="sanity-check on these .mat files")
    args = ap.parse_args()
    if args.check:
        _check(args.check)
    else:
        save_splits(make_splits())
        print(f"wrote {SPLITS_PATH}")
