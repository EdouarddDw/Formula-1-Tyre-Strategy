"""Rebuild our Kaggle submissions from the raw data.

    uv run python reproducibility.py                    # all three submissions below
    uv run python reproducibility.py --only two_stage   # or three_way, or look_ahead

three_way   the model we recommend in the report (Kaggle 1.0819), same as scripts/make_final.py
look_ahead  submitted on 21 December (Kaggle 1.0688)
two_stage   submitted on 22 December, our best Kaggle score (1.0686)

Each one is written to submissions/reproduced_<name>.csv and compared with the file we uploaded.
look_ahead and two_stage are described in src/late_blends.py.
"""

import argparse

import numpy as np

from predict import fit_predict, last_test_laps, to_submission
from scripts.blend import blend, read_probs
from scripts.make_final import FINAL_BLEND
from src.config import CLASSES, ID_COL, SUBMISSIONS_DIR, TARGET
from src.data import load_data
from src.features import build_features
from src.late_blends import look_ahead_blend, two_stage_blend
from src.race_features import add_race_features
from src.target import add_next_compound


def three_way_blend(train, X):
    """0.5 logistic regression + 0.3 XGBoost + 0.2 neural network."""
    return blend([fit_predict(name, params, train, X) for _, name, params in FINAL_BLEND],
                 [weight for weight, _, _ in FINAL_BLEND])


SUBMISSIONS = {  # name -> (model, the file we uploaded)
    "three_way": (three_way_blend, "final_submission.csv"),
    "look_ahead": (look_ahead_blend, "look_ahead_submission.csv"),
    "two_stage": (two_stage_blend, "best_submission.csv"),
}


def main():
    """Command line: rebuild, write and compare."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=list(SUBMISSIONS), help="rebuild one submission instead of all three")
    args = ap.parse_args()

    train, test, sample = load_data()
    train, test = add_race_features(build_features(train), build_features(test))
    train = add_next_compound(train, name=TARGET)
    train = train[train[TARGET].notna()].reset_index(drop=True)
    X = last_test_laps(test, sample[ID_COL])

    for name in [args.only] if args.only else SUBMISSIONS:
        model, uploaded = SUBMISSIONS[name]
        print(f"building {name} ...", flush=True)
        sub = to_submission(model(train, X), sample)
        path = SUBMISSIONS_DIR / f"reproduced_{name}.csv"
        sub.to_csv(path, index=False)
        diff = np.abs(sub[CLASSES].to_numpy() - read_probs(SUBMISSIONS_DIR / uploaded, sub[ID_COL].tolist())).max()
        print(f"wrote {path.relative_to(SUBMISSIONS_DIR.parent)}  ({len(sub)} rows), "
              f"largest difference to the uploaded {uploaded}: {diff:.2g}", flush=True)


if __name__ == "__main__":
    main()
