"""Fit a registered model on all train races and write a Kaggle submission.

    uv run python predict.py --model transition [--params '{"alpha": 1}'] [--tag probeA]
    uv run python predict.py --model logreg --params '{"extra_weight": 0.3}' --test-laps

--test-laps also trains on the labelled pre-cut laps of the test races (evaluate.py --test-laps
simulates this offline).
"""

import argparse
import json
from datetime import date

import numpy as np
import pandas as pd

from src.config import CLASSES, DRIVER_KEYS, EXTRA_COL, ID_COL, SUBMISSIONS_DIR, TARGET, make_id
from src.data import load_data
from src.features import build_features
from src.metrics import clip_and_normalise
from src.models import build
from src.target import add_next_compound
from src.validation import labelled_visible_laps


def last_test_laps(test: pd.DataFrame, ids: pd.Series) -> pd.DataFrame:
    """Each test car's last visible lap, in the order of `ids`."""
    last = test.sort_values("lap_number").groupby(DRIVER_KEYS).tail(1)
    last = last.set_index(make_id(last).rename(ID_COL))
    missing = set(ids) - set(last.index)
    assert not missing, f"{len(missing)} submission ids not found in test_laps"
    return last.loc[ids]


def check_submission(sub: pd.DataFrame, sample: pd.DataFrame) -> None:
    """Assert the submission matches sample_submission: ids, order, columns, valid rows."""
    assert list(sub.columns) == [ID_COL] + CLASSES, f"columns {list(sub.columns)}"
    assert list(sample.columns) == list(sub.columns), "column order differs from sample_submission"
    assert sub[ID_COL].tolist() == sample[ID_COL].tolist(), "ids / order differ from sample_submission"
    p = sub[CLASSES].to_numpy()
    assert np.isfinite(p).all(), "non-finite probabilities"
    assert (p > 0).all(), "zero probabilities"
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-6), "rows do not sum to 1"


def load_fit_data(test_laps: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(train, X, sample): known-target laps to fit on, the rows to predict, sample_submission.

    test_laps=True appends the labelled pre-cut laps of the test races to train (EXTRA_COL = 1).
    """
    train, test, sample = load_data()
    extra = labelled_visible_laps(test) if test_laps else None
    train, test = build_features(train), build_features(test)  # before the last-lap selection
    train = add_next_compound(train, name=TARGET)
    train = train[train[TARGET].notna()].reset_index(drop=True)
    if extra is not None:
        assert not set(extra["race_id"]) & set(train["race_id"]) and not (extra[TARGET] == "NONE").any()
        train = pd.concat([train.assign(**{EXTRA_COL: 0}), extra], ignore_index=True)
        print(f"{len(extra)} extra rows, {extra.groupby(DRIVER_KEYS).ngroups} cars, {extra['race_id'].nunique()} "
              f"test races: {extra[TARGET].value_counts().to_dict()}")
    return train, last_test_laps(test, sample[ID_COL]), sample


def fit_predict(name: str, params: dict, train: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
    """Fit a registered model on train; clipped, normalised probabilities for X in CLASSES order."""
    model = build(name, **params).fit(train, train[TARGET])
    return clip_and_normalise(model.predict_proba(X))


def to_submission(p: np.ndarray, sample: pd.DataFrame) -> pd.DataFrame:
    """Probabilities (rows in sample order) as a checked submission table."""
    sub = pd.DataFrame(p, columns=CLASSES)
    sub.insert(0, ID_COL, sample[ID_COL].to_numpy())
    check_submission(sub, sample)
    return sub


def main():
    """Command line: fit one model and write its submission file."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--params", default="{}", help="JSON dict of model parameters")
    ap.add_argument("--tag", default=None, help="optional label: submissions/<model>_<tag>_<date>.csv")
    ap.add_argument("--test-laps", action="store_true",
                    help="also train on the labelled pre-cut laps of the test races (needs extra_weight > 0)")
    args = ap.parse_args()
    params = json.loads(args.params)
    if args.test_laps != (params.get("extra_weight", 0) > 0):
        ap.error("--test-laps and an extra_weight > 0 in --params go together")

    train, X, sample = load_fit_data(args.test_laps)
    sub = to_submission(fit_predict(args.model, params, train, X), sample)

    stem = f"{args.model}_{args.tag}" if args.tag else args.model
    path = SUBMISSIONS_DIR / f"{stem}_{date.today().isoformat()}.csv"
    sub.to_csv(path, index=False)
    print(f"wrote {path.relative_to(SUBMISSIONS_DIR.parent)}  ({len(sub)} rows)")
    print("mean predicted probabilities:", sub[CLASSES].mean().round(3).to_dict())


if __name__ == "__main__":
    main()
