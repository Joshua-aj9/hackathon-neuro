"""Print each participant's condition order (from runID, which is chronological).

Feeds the block/drift confound discussion: if one condition is always recorded
first or last, "condition" is partly "time in session" even across participants.

    py task2_eval/condition_order.py data/preprocessed
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

NAMES = {0: "NV", 1: "MDV", 2: "HDV"}


def order(y, run):
    seq = []
    for r in np.unique(run):
        c = int(y[run == r][0])
        if not seq or seq[-1] != c:
            seq.append(c)
    return tuple(seq)


def main(folder):
    orders = {}
    for p in sorted(Path(folder).glob("*_blur.npz")):
        with np.load(p) as d:
            orders[str(d["subject"])] = order(d["y"], d["run"])
    for s, o in orders.items():
        print(f"{s}: {' -> '.join(NAMES[c] for c in o)}")
    n = len(orders)
    print(f"\n{n} participants. Distinct orders: {len(set(orders.values()))} of 6")
    for o, c in Counter(orders.values()).most_common():
        print(f"  {c:2d} x  {' -> '.join(NAMES[x] for x in o)}")
    for pos, label in [(0, "first"), (1, "second"), (2, "last")]:
        cnt = Counter(o[pos] for o in orders.values())
        print(f"{label:>6}: " + "  ".join(f"{NAMES[c]}={cnt.get(c, 0)}" for c in (0, 1, 2)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/preprocessed")
