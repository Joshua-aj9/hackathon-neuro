"""Recording-level evaluation: one decision per simulated demo recording.

The demo records ~30 s (~40 flashes) at ONE blur level and then gives one answer.
This scores exactly that on the public data, under the same LOSO folds:

  1. train as usual on k-flash averages from the 17 training participants
  2. cut the test participant's data into "recordings" of n consecutive flashes,
     each inside one run (so one blur level, contiguous in time, like the demo);
     chunks start on trial boundaries, so each holds both flash layouts equally
  3. inside each recording make k-flash averages, predict class probabilities,
     average them, and take the most likely class as the recording's answer

Reported per recording length n (10 flashes = ~7.5 s, 40 = ~30 s, 120 = one run):
  3-class balanced accuracy (chance 0.333), and
  2-class "blurred vs normal" balanced accuracy (chance 0.5), where a recording
  counts as blurred if its predicted class is MDV or HDV.
Plus the per-average accuracy (no recording pooling) for reference.

  py task2_eval/recording_eval.py --data data/preprocessed --model binned --k 5
  py task2_eval/recording_eval.py --data data/preprocessed --model eegnet --align ea --n-jobs 6 --threads 4
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).parent))
from averaging import average_flashes  # noqa: E402
from harness import UNICORN, _folds, _seed_everything, load_npz  # noqa: E402
from models import MODELS  # noqa: E402
from splits import load_splits  # noqa: E402

RESULTS = Path(__file__).with_name("results_recording.csv")


def _fold(model_factory, info, X, y, subject, run, group, k, seed, fi, label, m, lengths, threads=None):
    if threads:
        import torch
        torch.set_num_threads(threads)
    base = seed * 100_000 + fi * 10
    tr = m["train"]
    a = average_flashes(X[tr], y[tr], subject[tr], run[tr], k, group=group[tr], seed=base)
    _seed_everything(seed + fi)
    model = model_factory(info)
    model.fit(a["X"], a["y"])

    te = np.flatnonzero(m["test"])  # stored in recording order within each run
    out = {"label": label}
    for n in lengths:
        yt, yp, avg_t, avg_p = [], [], [], []
        for r in np.unique(run[te]):
            idx = te[run[te] == r]
            for s in range(0, len(idx) - n + 1, n):
                c = idx[s:s + n]
                av = average_flashes(X[c], y[c], subject[c], run[c], k, group=group[c], seed=base + 1)
                proba = model.predict_proba(av["X"])
                yt.append(y[c[0]])
                yp.append(int(proba.mean(0).argmax()))
                avg_t += av["y"].tolist()
                avg_p += proba.argmax(1).tolist()
        yt, yp = np.array(yt), np.array(yp)
        out[n] = {
            "n_rec": len(yt),
            "bacc3": balanced_accuracy_score(yt, yp),
            "bacc2": balanced_accuracy_score(yt > 0, yp > 0),
            "bacc_avg": balanced_accuracy_score(avg_t, avg_p),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--channels", choices=["all", "unicorn"], default="all")
    ap.add_argument("--align", choices=["scale", "ea"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--lengths", type=int, nargs="+", default=[10, 20, 40, 120])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args()
    if any(n % 10 or n < args.k for n in args.lengths):
        ap.error("recording lengths must be multiples of 10 flashes (whole trials) and >= k")

    data = load_npz(args.data)
    X, names = data["X"], list(data["ch_names"])
    if args.channels == "unicorn":
        X, names = X[:, [names.index(c) for c in UNICORN]], UNICORN
    y, subject, run, group = data["y"], data["subject"], data["run"], data["stim_channel"]
    if args.align:
        from align import align
        X = align(X, subject, args.align)
    info = {"ch_names": names, "times": np.asarray(data["times"]), "sfreq": data["sfreq"]}
    Model = MODELS[args.model]
    factory = lambda inf: Model(inf)  # noqa: E731
    name = Model.name + (f"+{args.align}" if args.align else "")

    jobs = list(enumerate(_folds(load_splits(), "loso", subject, y, run, use_val=False)))
    common = (factory, info, X, y, subject, run, group, args.k, args.seed)
    if args.n_jobs == 1:
        outs = [_fold(*common, fi, lab, m, args.lengths) for fi, (lab, m) in jobs]
    else:
        from joblib import Parallel, delayed
        here = str(Path(__file__).resolve().parent)
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [here, os.environ.get("PYTHONPATH")]))
        outs = Parallel(n_jobs=args.n_jobs)(delayed(_fold)(*common, fi, lab, m, args.lengths, args.threads)
                                            for fi, (lab, m) in jobs)

    print(f"\nPUBLIC DATASET | {name} | channels={args.channels} k={args.k} | LOSO {len(outs)} folds")
    print(f"{'flashes/rec':>11} {'~sec':>5} {'recs/person':>11} | {'3-class':>15} {'p':>7} | "
          f"{'blur vs normal':>15} {'p':>7} | {'per-average':>11}")
    rows = []
    for n in args.lengths:
        b3 = np.array([o[n]["bacc3"] for o in outs])
        b2 = np.array([o[n]["bacc2"] for o in outs])
        ba = np.array([o[n]["bacc_avg"] for o in outs])
        p3 = stats.ttest_1samp(b3, 1 / 3, alternative="greater").pvalue
        p2 = stats.ttest_1samp(b2, 0.5, alternative="greater").pvalue
        print(f"{n:>11} {n * 0.75:>5.0f} {outs[0][n]['n_rec']:>11} | {b3.mean():.3f} +/- {b3.std(ddof=1):.3f} {p3:>7.1e} | "
              f"{b2.mean():.3f} +/- {b2.std(ddof=1):.3f} {p2:>7.1e} | {ba.mean():>11.3f}")
        rows.append({"timestamp": dt.datetime.now().isoformat(timespec="seconds"), "source": "PUBLIC DATASET",
                     "model": name, "channels": args.channels, "k": args.k, "flashes_per_recording": n,
                     "recordings_per_person": outs[0][n]["n_rec"], "n_folds": len(outs),
                     "bacc3_mean": f"{b3.mean():.4f}", "bacc3_sd": f"{b3.std(ddof=1):.4f}", "p3": f"{p3:.3g}",
                     "bacc2_mean": f"{b2.mean():.4f}", "bacc2_sd": f"{b2.std(ddof=1):.4f}", "p2": f"{p2:.3g}",
                     "bacc_per_average": f"{ba.mean():.4f}",
                     "per_fold_bacc3": " ".join(f"{v:.3f}" for v in b3),
                     "command": "py " + __import__("re").sub(r" --results \S+", "", " ".join(sys.argv))})
    if not args.no_log:
        new = not args.results.exists()
        with args.results.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)
        print(f"logged to {args.results}")


if __name__ == "__main__":
    main()
