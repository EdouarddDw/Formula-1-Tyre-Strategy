"""Rebuild the final Kaggle submission (public log loss 1.0819) from the raw data.

    uv run python scripts/make_final.py [--out submissions/final_submission.csv] [--compare FILE]

Fits the three models of FINAL_BLEND on all training races (same steps as predict.py), averages
their probabilities (same function as scripts/blend.py) and writes the checked submission.
--compare (default: the committed submissions/final_submission.csv) prints the largest absolute
difference to an existing submission, read before anything is written.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from predict import fit_predict, load_fit_data, to_submission  # noqa: E402
from scripts.blend import blend, read_probs  # noqa: E402
from src.config import CLASSES, ID_COL, SUBMISSIONS_DIR  # noqa: E402

FINAL_CSV = SUBMISSIONS_DIR / "final_submission.csv"
ATOL = 1e-9  # two runs agreeing within this count as identical

# (weight, registry name, parameters)
FINAL_BLEND = [
    # "Old" logistic regression: the design and features used before PR #12.
    (0.5, "logreg", {"feature_set": "base", "design": "old", "out_lo": None, "out_hi": None,
                     "calib_rows": "all", "C": 0.03}),
    # Robust XGBoost: base features, no circuit / team / season columns, 5 seed bags.
    (0.3, "xgboost", {"max_depth": 3, "n_bags": 5}),
    # Race-bagged MLP on the base features, without circuit / team / season columns.
    (0.2, "mlp", {"feature_set": "base"}),
]


def main():
    """Command line: fit, blend, compare with an existing file, write."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=FINAL_CSV)
    ap.add_argument("--compare", type=Path, default=None, help="existing submission to compare with")
    args = ap.parse_args()

    train, X, sample = load_fit_data()
    reference = args.compare or (FINAL_CSV if FINAL_CSV.is_file() else None)
    p_ref = read_probs(reference, sample[ID_COL].tolist()) if reference else None

    probs = []
    for weight, name, params in FINAL_BLEND:
        print(f"fitting {weight:g} x {name} {params}", flush=True)
        probs.append(fit_predict(name, params, train, X))
    sub = to_submission(blend(probs, [weight for weight, _, _ in FINAL_BLEND]), sample)

    if p_ref is not None:
        p = sub[CLASSES].to_numpy()
        same = np.allclose(p, p_ref, rtol=0, atol=ATOL)
        print(f"max |difference| to {reference}: {np.abs(p - p_ref).max():.3g}  "
              f"({'identical' if same else 'NOT identical'} within {ATOL:g})")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(args.out, index=False)
    print(f"wrote {args.out}  ({len(sub)} rows)")


if __name__ == "__main__":
    main()
