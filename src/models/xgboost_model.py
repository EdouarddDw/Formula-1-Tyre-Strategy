"""XGBoost multiclass model on the shared tree feature set.

Uses the same anti-memorisation design as random_forest.py / res_catboost.py:
`build_tree_design` (no circuit_id / team / year one-hots, no circuit-geometry proxies)
and `build_tree_preprocessor` without numeric imputation, because XGBoost routes NaNs
natively and some NaNs are informative (e.g. pit-window features before the first stop).
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from xgboost import XGBClassifier

from src.config import CLASSES, PROB_EPS, SEED, TARGET
from src.models.common import (
    TREE_CATEGORICAL,
    build_tree_design,
    build_tree_preprocessor,
    select_training_window,
)


class XGBoostModel(ClassifierMixin, BaseEstimator):
    """Regularised XGBoost multiclass probabilities with race-window training.

    Training rows come from `select_training_window` (default: known-target laps in the
    official [0.3, 0.5] race-progress window, each driver-race weighted to sum to 1).
    Defaults = best logged config on the old (smooth-design) feature path:
    max_depth=2, subsample=0.6, colsample_bytree=0.6, lr=0.03, 500 trees,
    min_child_weight=10, reg_lambda=10 (5-fold, 5-cut CV log loss 1.0655).
    """

    def __init__(
        self,
        fit_on: str = "window",
        n_cuts: int = 20,
        n_estimators: int = 500,
        max_depth: int = 2,
        learning_rate: float = 0.03,
        min_child_weight: float = 10.0,
        subsample: float = 0.6,
        colsample_bytree: float = 0.6,
        reg_lambda: float = 10.0,
        n_jobs: int = -1,
    ):
        # Keep these as estimator parameters so sklearn clone/grid search can use them.
        self.fit_on = fit_on
        self.n_cuts = n_cuts
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.n_jobs = n_jobs

    def fit(self, X: pd.DataFrame, y):
        self.classes_ = np.asarray(CLASSES)
        win, y_idx, weights = select_training_window(
            X, y, fit_on=self.fit_on, n_cuts=self.n_cuts
        )
        if (y_idx < 0).any():
            invalid = sorted(set(win.loc[y_idx < 0, TARGET].astype(str)))
            raise ValueError(f"training targets must be in {CLASSES}; got {invalid}")

        D = build_tree_design(win, cat_cols=TREE_CATEGORICAL)
        self.ct_ = build_tree_preprocessor(
            list(D.columns), cat_cols=TREE_CATEGORICAL, impute_numeric=False
        )
        X_t = self.ct_.fit_transform(D)

        # XGBoost needs contiguous labels 0..k-1: if a class (e.g. WET_OR_INTER) is absent
        # from a training fold, remap the present ones and scatter back in predict_proba.
        self.present_ = np.unique(y_idx)
        y_code = np.searchsorted(self.present_, y_idx)

        self.clf_ = XGBClassifier(
            # softprob returns probabilities for every class, as required by log loss.
            objective="multi:softprob",
            eval_metric="mlogloss",
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            min_child_weight=self.min_child_weight,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            random_state=SEED,
            n_jobs=self.n_jobs,
            tree_method="hist",
        )
        self.clf_.fit(X_t, y_code, sample_weight=weights)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return clipped, row-normalised probabilities in the fixed config.CLASSES order."""
        X_t = self.ct_.transform(build_tree_design(X, cat_cols=TREE_CATEGORICAL))
        p_present = self.clf_.predict_proba(X_t)
        p = np.zeros((len(p_present), len(CLASSES)), dtype=float)
        p[:, self.present_] = p_present
        # Avoid exact zero probabilities (incl. classes unseen in training).
        p = np.clip(p, PROB_EPS, 1.0)
        return p / p.sum(axis=1, keepdims=True)
