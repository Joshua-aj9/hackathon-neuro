"""Evaluation harness for 20/20 Hz (Task 2, Josh). Every model runs through this.

One function, `evaluate()`, does the whole protocol so all models are compared on
identical terms:

  1. take the fold's train/val/test masks from splits.json (never re-split)
  2. average k flashes SEPARATELY within train, val and test (no leakage)
  3. build a fresh model, fit on train (+ val if the model uses it), predict test
  4. score balanced accuracy per fold; pool predictions for the confusion matrix
     and significance tests

Model interface (sklearn-like). `model_factory(info)` returns an object with
    fit(X, y)                      or   fit(X, y, X_val=..., y_val=...)  (use_val=True)
    predict(X) -> class labels 0/1/2
X is epochs x channels x time (float32, uV). `info` has ch_names, times, sfreq.
Fit any scaler/normaliser INSIDE fit() so it only ever sees training data.

    from harness import load_npz, evaluate, log_result
    data = load_npz("data/preprocessed")
    res = evaluate(lambda info: MyModel(info), data, scheme="loso", k=5)
    log_result(res, eeg="raw")
"""
from __future__ import annotations

import csv
import datetime as dt
import random
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).parent))
from averaging import average_flashes  # noqa: E402
from splits import CLASSES, available_folds, fold_masks, load_splits  # noqa: E402

UNICORN = ["Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8"]
RESULTS_PATH = Path(__file__).with_name("results.csv")
CHANCE = 1 / len(CLASSES)


# --------------------------------------------------------------------------- data
def load_npz(source) -> dict:
    """Load and pool *_blur.npz files (a directory, one file, or a list of files)."""
    if isinstance(source, (str, Path)):
        source = Path(source)
        paths = sorted(source.glob("*_blur.npz")) if source.is_dir() else [source]
    else:
        paths = sorted(Path(p) for p in source)
    if not paths:
        raise FileNotFoundError(f"no *_blur.npz files in {source}")

    keys = ["X", "eog", "y", "run", "stim_channel"]
    parts = {k: [] for k in keys + ["subject"]}
    ref = None
    for p in paths:
        with np.load(p, allow_pickle=False) as d:
            meta = (d["ch_names"].tolist(), float(d["sfreq"]), d["times"].round(6).tolist())
            if ref is None:
                ref = meta
                eog_names = d["eog_ch_names"].tolist()
            elif meta != ref:
                raise ValueError(f"{p.name}: channels/sfreq/times differ from {paths[0].name}")
            for k in keys:
                parts[k].append(d[k])
            parts["subject"].append(np.full(len(d["y"]), str(d["subject"])))  # scalar -> per epoch
    data = {k: np.concatenate(v) for k, v in parts.items()}
    data.update(ch_names=ref[0], sfreq=ref[1], times=np.asarray(ref[2]), eog_ch_names=eog_names)
    bad = set(np.unique(data["y"]).tolist()) - set(CLASSES)
    if bad:
        raise ValueError(f"unexpected conditions {sorted(bad)}; only 0/1/2 are in scope")
    return data


# --------------------------------------------------------------------------- folds
def _folds(splits, scheme, subject, y, run, use_val):
    """Yield (label, masks) over the full pooled arrays."""
    if scheme == "loso":
        for f in available_folds(splits, "loso", subject):
            yield splits["loso"][f]["test"][0], fold_masks(splits, "loso", f, subject, use_val=use_val)
    elif scheme == "runwise":  # within-subject: one model per participant per fold
        for s in np.unique(subject):
            sel = subject == s
            for f in available_folds(splits, "runwise", subject[sel]):
                m = fold_masks(splits, "runwise", f, subject[sel], y[sel], run[sel])
                full = {}
                for name, mk in m.items():
                    full[name] = np.zeros(len(subject), bool)
                    full[name][sel] = mk
                yield f"{s}/run{f + 1}", full
    else:
        raise ValueError(f"unknown scheme {scheme!r}")


def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def _run_fold(model_factory, info, X, y, subject, run, group, k, seed, use_val, fi, label, m,
              threads=None):
    """One fold: average each side separately, fit a fresh model, predict test."""
    if threads:
        try:
            import torch
            torch.set_num_threads(threads)
        except ImportError:
            pass

    def avg(mask, s):
        return average_flashes(X[mask], y[mask], subject[mask], run[mask], k,
                               group=None if group is None else group[mask], seed=s)

    base = seed * 100_000 + fi * 10
    tr, te = avg(m["train"], base), avg(m["test"], base + 1)
    _seed_everything(seed + fi)
    model = model_factory(info)
    if use_val and m["val"].any():
        va = avg(m["val"], base + 2)
        model.fit(tr["X"], tr["y"], X_val=va["X"], y_val=va["y"])
    else:
        model.fit(tr["X"], tr["y"])
    pred = np.asarray(model.predict(te["X"]))
    bacc = balanced_accuracy_score(te["y"], pred)
    return {"fold": {"test": label, "n_train": len(tr["y"]), "n_test": len(te["y"]), "bacc": bacc},
            "y_true": te["y"], "y_pred": pred,
            "name": getattr(model, "name", type(model).__name__)}


def _print_fold(o):
    f = o["fold"]
    print(f"  {f['test']:>10}  train={f['n_train']:5d}  test={f['n_test']:4d}  bacc={f['bacc']:.3f}", flush=True)


# --------------------------------------------------------------------------- evaluate
def evaluate(model_factory, data, *, scheme="loso", k=1, input="eeg", channels=None,
             use_val=False, group_by_stim=True, seed=0, splits=None, name=None,
             verbose=True, n_jobs=1, threads_per_job=None, align=None) -> dict:
    """Run one model under the shared protocol. Returns a result dict (see keys below).

    input    : "eeg" or "eog" (EOG-only control uses the HEOG/VEOG epochs)
    channels : None = all, "unicorn" = the 8 Unicorn channels, or a list of names
    use_val  : LOSO only; True passes 2 held-out validation participants to fit()
    group_by_stim : average flashes separately per stim channel (flash layout)
    n_jobs   : run folds in parallel processes (results identical to n_jobs=1)
    threads_per_job : torch threads per worker (e.g. cores // n_jobs)
    align    : None, "scale" or "ea"; per-participant label-free alignment (align.py)
    """
    splits = splits or load_splits()
    if input == "eeg":
        X, names = data["X"], list(data["ch_names"])
    elif input == "eog":
        X, names = data["eog"], list(data["eog_ch_names"])
    else:
        raise ValueError("input must be 'eeg' or 'eog'")
    ch_label = "all" if channels is None else ("unicorn" if channels == "unicorn" else "custom")
    if channels is not None:
        if input == "eog":
            raise ValueError("channel selection applies to EEG only")
        channels = UNICORN if channels == "unicorn" else list(channels)
        missing = [c for c in channels if c not in names]
        if missing:
            raise ValueError(f"channels not in data: {missing}")
        X = X[:, [names.index(c) for c in channels]]
        names = channels
    y, subject, run = data["y"], data["subject"], data["run"]
    if align is not None:  # per participant, label-free; after channel selection
        from align import align as _align
        X = _align(X, subject, align)
    info = {"ch_names": names, "times": np.asarray(data["times"]), "sfreq": data["sfreq"]}
    group = data["stim_channel"] if group_by_stim else None

    jobs = []
    for fi, (label, m) in enumerate(_folds(splits, scheme, subject, y, run, use_val)):
        if not m["train"].any() or not m["test"].any():
            if verbose:
                print(f"  skip {label}: empty train or test (participants not loaded)")
            continue
        jobs.append((fi, label, m))
    args = (model_factory, info, X, y, subject, run, group, k, seed, use_val)
    if n_jobs == 1:
        outs = []
        for fi, label, m in jobs:
            outs.append(_run_fold(*args, fi, label, m, threads=None))
            if verbose:
                _print_fold(outs[-1])
    else:
        # Folds are independent; each worker averages its own fold and fits a fresh model.
        # Same seeds as the sequential path, so results do not depend on n_jobs.
        import os
        from joblib import Parallel, delayed
        # Worker processes must be able to import harness/models by name.
        here = str(Path(__file__).resolve().parent)
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [here, os.environ.get("PYTHONPATH")]))
        outs = Parallel(n_jobs=n_jobs)(delayed(_run_fold)(*args, fi, label, m, threads=threads_per_job)
                                       for fi, label, m in jobs)
        if verbose:
            for o in outs:
                _print_fold(o)
    folds = [o["fold"] for o in outs]
    y_true = [o["y_true"] for o in outs]
    y_pred = [o["y_pred"] for o in outs]
    model_name_from_fold = outs[0]["name"] if outs else None

    if not folds:
        raise RuntimeError("no fold could run; load more participants or use scheme='runwise'")
    y_true, y_pred = np.concatenate(y_true), np.concatenate(y_pred)
    baccs = np.array([f["bacc"] for f in folds])
    n_correct = int((y_true == y_pred).sum())
    p_ttest = (stats.ttest_1samp(baccs, CHANCE, alternative="greater").pvalue
               if len(baccs) >= 3 else float("nan"))
    model_name = name or model_name_from_fold
    return {
        "model": model_name, "input": input, "channels": ch_label, "k": k, "scheme": scheme,
        "seed": seed, "folds": folds, "n_folds": len(folds),
        "bacc_mean": float(baccs.mean()),
        "bacc_sd": float(baccs.std(ddof=1)) if len(baccs) > 1 else float("nan"),
        "pooled_acc": n_correct / len(y_true),
        "confusion": confusion_matrix(y_true, y_pred, labels=CLASSES),  # rows = true class
        # Binomial on pooled test predictions vs 1/3. Treats averages as independent,
        # which flatters it a little; the across-fold t-test is the stricter check.
        "p_binom": float(stats.binomtest(n_correct, len(y_true), CHANCE, alternative="greater").pvalue),
        "p_ttest_folds": float(p_ttest),
        "y_true": y_true, "y_pred": y_pred,
    }


# --------------------------------------------------------------------------- reporting
COLUMNS = ["timestamp", "source", "model", "input", "channels", "eeg", "k", "scheme",
           "n_folds", "bacc_mean", "bacc_sd", "pooled_acc", "p_binom", "p_ttest_folds",
           "seed", "command"]


def summary(res: dict) -> str:
    cm = res["confusion"]
    rows = "\n".join(f"      true {c}: {' '.join(f'{v:5d}' for v in cm[i])}" for i, c in enumerate(CLASSES))
    return (f"PUBLIC DATASET | {res['model']} | input={res['input']} channels={res['channels']} "
            f"k={res['k']} scheme={res['scheme']} folds={res['n_folds']}\n"
            f"  balanced acc = {res['bacc_mean']:.3f} +/- {res['bacc_sd']:.3f} (mean +/- SD over folds; chance 0.333)\n"
            f"  pooled acc = {res['pooled_acc']:.3f}   p_binom = {res['p_binom']:.2g}   "
            f"p_ttest_folds = {res['p_ttest_folds']:.2g}\n"
            f"  confusion (rows true, cols pred {CLASSES}):\n{rows}")


def log_result(res: dict, *, eeg="raw", path=RESULTS_PATH, command=None) -> None:
    """Append one row to the shared results table (CSV)."""
    path = Path(path)
    new = not path.exists()
    row = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"), "source": "PUBLIC DATASET",
        "eeg": eeg, "command": command or " ".join(sys.argv),
        **{c: res[c] for c in ["model", "input", "channels", "k", "scheme", "n_folds", "seed"]},
        **{c: f"{res[c]:.4f}" for c in ["bacc_mean", "bacc_sd", "pooled_acc"]},
        **{c: f"{res[c]:.3g}" for c in ["p_binom", "p_ttest_folds"]},
    }
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


def results_table(path=RESULTS_PATH) -> str:
    """Markdown table of the results CSV (model, channels, k, EEG, balanced acc)."""
    with Path(path).open() as f:
        rows = list(csv.DictReader(f))
    head = "| model | input | channels | k | EEG | scheme | folds | balanced acc (mean ± SD) | p (folds) |\n|---|---|---|---|---|---|---|---|---|"
    body = [f"| {r['model']} | {r['input']} | {r['channels']} | {r['k']} | {r['eeg']} | {r['scheme']} | "
            f"{r['n_folds']} | {float(r['bacc_mean']):.3f} ± {float(r['bacc_sd']):.3f} | {r['p_ttest_folds']} |"
            for r in rows]
    return "**PUBLIC DATASET**\n\n" + "\n".join([head, *body])
