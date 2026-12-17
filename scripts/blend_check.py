"""Offline blend check: average out-of-fold probabilities of two models on the same eval rows.

    uv run python scripts/blend_check.py --cv circuit \
        --a logreg '{"feature_set": "base", "design": "old", "out_lo": null, "out_hi": null, "calib_rows": "all", "C": 0.03}' \
        --b xgboost '{}' [--weights 0.5]

Uses get_folds with config.SEED (same folds and simulated cuts as evaluate.py). Prints the
fold-mean log loss of A, B and each blend weight w (p = w * A + (1 - w) * B). Writes nothing.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import N_FOLDS, SEED, TARGET  # noqa: E402
from src.data import load_train  # noqa: E402
from src.features import build_features  # noqa: E402
from src.metrics import clip_and_normalise, log_loss  # noqa: E402
from src.models import build  # noqa: E402
from src.validation import DEFAULT_MODE, DEFAULT_N_CUTS, SCHEMES, get_folds  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", nargs=2, required=True, metavar=("MODEL", "PARAMS"))
    ap.add_argument("--b", nargs=2, required=True, metavar=("MODEL", "PARAMS"))
    ap.add_argument("--weights", type=float, nargs="+", default=[0.5], help="weights on model A")
    ap.add_argument("--cv", default="race", choices=SCHEMES)
    ap.add_argument("--folds", type=int, default=N_FOLDS)
    ap.add_argument("--n-cuts", type=int, default=DEFAULT_N_CUTS)
    args = ap.parse_args()

    feats = build_features(load_train())
    lls = {"A": [], "B": [], **{w: [] for w in args.weights}}
    for k, (tr, ev) in enumerate(get_folds(feats, args.folds, SEED, DEFAULT_MODE, args.n_cuts, args.cv)):
        y = ev[TARGET].to_numpy(dtype=object)
        pa = clip_and_normalise(build(args.a[0], **json.loads(args.a[1])).fit(tr, tr[TARGET]).predict_proba(ev))
        pb = clip_and_normalise(build(args.b[0], **json.loads(args.b[1])).fit(tr, tr[TARGET]).predict_proba(ev))
        lls["A"].append(log_loss(y, pa))
        lls["B"].append(log_loss(y, pb))
        for w in args.weights:
            lls[w].append(log_loss(y, w * pa + (1 - w) * pb))
        print(f"fold {k}: A {lls['A'][-1]:.4f}  B {lls['B'][-1]:.4f}  "
              + "  ".join(f"w={w:g} {lls[w][-1]:.4f}" for w in args.weights))

    print(f"\n[cv={args.cv}] A = {args.a[0]} {args.a[1]}\n           B = {args.b[0]} {args.b[1]}")
    for key, v in lls.items():
        name = key if isinstance(key, str) else f"blend w_A={key:g}"
        print(f"  {name:>14}: {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}")


if __name__ == "__main__":
    main()
