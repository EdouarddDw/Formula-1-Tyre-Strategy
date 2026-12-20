"""Cross-validate a registered model on simulated official cuts.

    uv run python evaluate.py --model transition [--folds 5] [--n-cuts 5] [--save-plots]
    uv run python evaluate.py --model prior --params '{"fit_on": "all"}'
    uv run python evaluate.py --model logreg --cv circuit   # or --cv chrono
    uv run python evaluate.py --model logreg --params '{"extra_weight": 0.3}' --test-laps
"""

import argparse
import json
import subprocess
from datetime import datetime

import numpy as np
import pandas as pd

from src.config import CLASSES, N_FOLDS, RESULTS_DIR, SEED, TARGET
from src.data import load_train
from src.features import build_features
from src.metrics import (
    accuracy,
    clip_and_normalise,
    confusion_matrix,
    log_loss,
    plot_confusion,
    plot_reliability,
)
from src.models import build
from src.models.common import extra_mask
from src.validation import DEFAULT_MODE, DEFAULT_N_CUTS, SCHEMES, add_test_laps, get_folds

RESULTS_CSV = RESULTS_DIR / "results.csv"


def git_commit() -> str:
    """Short hash of HEAD, with '+dirty' if tracked files have uncommitted changes."""
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"]).returncode != 0
        return sha + ("+dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def main():
    """Command line: cross-validate one model, print the scores and log them to results.csv."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--params", default="{}", help="JSON dict of model parameters")
    ap.add_argument("--folds", type=int, default=N_FOLDS)
    ap.add_argument("--n-cuts", type=int, default=DEFAULT_N_CUTS, help="simulated cuts per eval race")
    ap.add_argument("--mode", default=DEFAULT_MODE, choices=["laps", "time"])
    ap.add_argument("--cv", default="race", choices=SCHEMES,
                    help="split scheme: race (GroupKFold races), circuit (unseen circuits), chrono (<=2024 -> 2025-26)")
    ap.add_argument("--test-laps", action="store_true",
                    help="add the labelled pre-cut laps of each fold's eval races to its training data "
                         "(needs a model with an extra_weight param)")
    ap.add_argument("--save-oof", action="store_true",
                    help="store the OOF probabilities in the scripts/blend_check.py cache")
    ap.add_argument("--save-plots", action="store_true")
    args = ap.parse_args()
    params = json.loads(args.params)
    # Enforced so that extra_weight > 0 in results.csv always means a --test-laps run.
    if args.test_laps != (params.get("extra_weight", 0) > 0):
        ap.error("--test-laps and an extra_weight > 0 in --params go together")
    if args.save_oof and args.mode != DEFAULT_MODE:
        ap.error(f"--save-oof needs --mode {DEFAULT_MODE}")
    if args.save_oof:  # path computed before fitting, so it describes the code that ran
        from scripts.blend_check import inputs_fingerprint, oof_path, save_oof

        oof_file = oof_path(args.model, params, args.cv, args.folds, args.n_cuts, inputs_fingerprint(), args.test_laps)

    laps = load_train()
    folds = get_folds(build_features(laps), args.folds, SEED, args.mode, args.n_cuts, args.cv)
    if args.test_laps:
        folds = add_test_laps(folds, laps, args.mode)
    fold_ll, fold_ref, oof_y, oof_p = [], [], [], []
    for k, (tr_df, ev_df) in enumerate(folds):
        model = build(args.model, **params).fit(tr_df, tr_df[TARGET])
        p = clip_and_normalise(model.predict_proba(ev_df))
        y = ev_df[TARGET].to_numpy(dtype=object)
        normal = tr_df[~extra_mask(tr_df)]
        prior_all = normal[TARGET].value_counts(normalize=True).reindex(CLASSES, fill_value=0).to_numpy()
        fold_ll.append(log_loss(y, p))
        fold_ref.append(log_loss(y, np.tile(prior_all, (len(y), 1))))
        oof_y.append(y)
        oof_p.append(p)
        print(f"fold {k}: log loss {fold_ll[-1]:.4f}  (n = {len(y)}, {ev_df['race_id'].nunique()} races)")

    y, p = np.concatenate(oof_y), np.vstack(oof_p)
    if args.save_oof:
        save_oof(oof_file, p)
    mean = float(np.mean(fold_ll))
    std = float(np.std(fold_ll, ddof=1)) if len(fold_ll) > 1 else float("nan")  # chrono: 1 split
    acc = accuracy(y, p)
    print(f"\n{args.model} {params} [cv={args.cv}{', test laps' if args.test_laps else ''}]: CV log loss {mean:.4f} ± {std:.4f}  |  accuracy {acc:.3f}")
    print(f"reference: uniform ln 5 = {np.log(len(CLASSES)):.4f}  |  "
          f"all-laps prior = {np.mean(fold_ref):.4f}")
    print("\nconfusion matrix (row-normalised, pooled over folds)")
    print(confusion_matrix(y, p).round(2).to_string())

    row = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "model": args.model,
        "params": json.dumps(params, sort_keys=True),
        "mode": args.mode,
        "cv": args.cv,
        "folds": 1 if args.cv == "chrono" else args.folds,
        "n_cuts": args.n_cuts,
        "cv_logloss_mean": round(mean, 5),
        "cv_logloss_std": round(std, 5),
        "accuracy": round(acc, 4),
        "git_commit": git_commit(),
    }
    new = pd.DataFrame([row])
    if RESULTS_CSV.exists():
        prev = pd.read_csv(RESULTS_CSV, dtype=str)
        if "cv" not in prev.columns:  # runs logged before --cv existed were all race-grouped
            prev.insert(prev.columns.get_loc("mode") + 1, "cv", "race")
        new = pd.concat([prev, new.astype(str)], ignore_index=True)
    new.to_csv(RESULTS_CSV, index=False)
    print(f"\nappended to {RESULTS_CSV.relative_to(RESULTS_DIR.parent)}")

    if args.save_plots:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for name, draw in [
            ("confusion", lambda ax: plot_confusion(confusion_matrix(y, p), ax=ax)),
            ("calibration", lambda ax: plot_reliability(y, p, ax=ax)),
        ]:
            fig, ax = plt.subplots(figsize=(5.5, 5))
            draw(ax)
            ax.set_title(f"{args.model}: {name} (CV log loss {mean:.3f})", fontsize=9)
            path = RESULTS_DIR / f"{args.model}_{name}.png"
            fig.tight_layout()
            fig.savefig(path, dpi=130)
            plt.close(fig)
            print(f"saved {path.relative_to(RESULTS_DIR.parent)}")


if __name__ == "__main__":
    main()
