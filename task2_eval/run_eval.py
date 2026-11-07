"""Run a model through the shared harness and log it to the results table.

Examples
--------
  py task2_eval/run_eval.py --data data/preprocessed --model p1n1 --k 1 3 5 10
  py task2_eval/run_eval.py --data data/preprocessed --model binned --input eog      # EOG-only control
  py task2_eval/run_eval.py --data data/preprocessed --model binned --channels unicorn
  py task2_eval/run_eval.py --data data/preprocessed --model p1n1 --scheme runwise --no-log
  py task2_eval/run_eval.py --table                                                 # print results table

Results are appended to task2_eval/results.csv (PUBLIC DATASET). Use --no-log or
--results <path> for development runs so they don't clutter the shared table.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from harness import RESULTS_PATH, evaluate, load_npz, log_result, results_table, summary  # noqa: E402
from models import MODELS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, help="directory of *_blur.npz files")
    ap.add_argument("--model", choices=sorted(MODELS))
    ap.add_argument("--input", choices=["eeg", "eog"], default="eeg")
    ap.add_argument("--channels", default="all", help="all | unicorn | comma-separated names")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 3, 5, 10])
    ap.add_argument("--scheme", choices=["loso", "runwise"], default="loso")
    ap.add_argument("--eeg", default="raw", help="label for the EEG variant: raw | eog-clean")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-stim-group", action="store_true", help="average across both flash layouts")
    ap.add_argument("--align", choices=["scale", "ea"], help="per-participant alignment (align.py)")
    ap.add_argument("--n-jobs", type=int, default=1, help="run folds in parallel processes")
    ap.add_argument("--threads", type=int, default=None, help="torch threads per parallel job")
    ap.add_argument("--results", type=Path, default=RESULTS_PATH)
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--table", action="store_true", help="print the results table and exit")
    args = ap.parse_args()

    if args.table:
        print(results_table(args.results))
        return
    if not args.data or not args.model:
        ap.error("--data and --model are required")

    channels = {"all": None, "unicorn": "unicorn"}.get(args.channels, None)
    if args.channels not in ("all", "unicorn"):
        channels = [c.strip() for c in args.channels.split(",")]

    data = load_npz(args.data)
    subs = sorted(set(data["subject"].tolist()))
    print(f"loaded {len(data['y'])} epochs from {len(subs)} participants: {', '.join(subs)}")
    Model = MODELS[args.model]
    name = Model.name if args.input == "eeg" else f"eog_{Model.name}"
    if args.align:
        name += f"+{args.align}"
    for k in args.k:
        print(f"\n== {name}  k={k}")
        res = evaluate(lambda info: Model(info), data, scheme=args.scheme, k=k, input=args.input,
                       channels=channels, group_by_stim=not args.no_stim_group, seed=args.seed, name=name,
                       n_jobs=args.n_jobs, threads_per_job=args.threads, align=args.align)
        print(summary(res))
        if not args.no_log:
            log_result(res, eeg=args.eeg, path=args.results)
    if not args.no_log:
        print(f"\nlogged to {args.results}")


if __name__ == "__main__":
    main()
