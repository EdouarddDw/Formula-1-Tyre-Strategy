"""XGBoost multiclass model built to transfer to unseen races, mainly as a blend partner.

Lesson from the Kaggle probes: every change that made models more flexible improved CV but
hurt the leaderboard. This model is therefore deliberately rigid:
- feature_set="base" (default): BASE_NUMERIC only, plus the row-local regime/slope columns of
  `build_tree_design` that read BASE_NUMERIC features. No PR #12 (NEW_CAUSAL) feature, and
  never circuit_id / team / year_cat / circuit geometry (asserted).
- Training rows: the official core window race_progress in [0.30, 0.50], every driver-race
  weighted to sum to 1 (as in logreg with out_lo=out_hi=None).
- Strongly regularised shallow trees (depth 2, min_child_weight 20, lambda 10, row/col 0.6).
- Number of trees by early stopping on an inner GroupKFold grouped by circuit_id within the
  training races (weighted mlogloss on core-window rows = expected loss over simulated cuts,
  the way logreg scores its inner folds); the median best iteration is refitted on all races.
- Temperature-only calibration on those inner circuit-grouped out-of-fold predictions.
- Optional seed bagging (n_bags > 1): the whole procedure is repeated with seeds SEED + i and
  the probabilities are averaged before the (single) temperature is fitted.
- No numeric imputation: XGBoost routes NaNs natively.

Used in the final submission with max_depth=3, n_bags=5 (weight 0.3 in scripts/make_final.py;
race CV 1.0684, circuit CV 1.1071).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin

from src.config import CLASSES, SEED, TARGET
from src.metrics import clip_and_normalise
from src.models.common import (
    GEOMETRY_PROXIES,
    NEW_CAUSAL_NUMERIC,
    TREE_CATEGORICAL,
    align_proba,
    build_tree_design,
    build_tree_preprocessor,
    extra_mask,
    inner_splits,
    select_training_window,
)

# Columns that identify a circuit / team / season and let trees memorise races.
_FORBIDDEN = {"circuit_id", "team", "year_cat", "year"} | set(GEOMETRY_PROXIES)
_NEW_CAUSAL = set(NEW_CAUSAL_NUMERIC)
# build_tree_design columns derived from a NEW_CAUSAL feature (dropped under "base").
_DERIVED_FROM_NEW_CAUSAL = {"pit_urgency_stint1"}


class _Booster:
    """Minimal classifier view of a native booster so align_proba can map its columns.

    Trained with num_class=len(CLASSES) on CLASSES indices, so a class absent from a training
    fold still gets its own (low-probability) output column.
    """

    classes_ = np.arange(len(CLASSES))

    def __init__(self, booster: xgb.Booster, n_trees: int):
        self.booster = booster
        self.n_trees = n_trees

    def predict_proba(self, X_t: np.ndarray) -> np.ndarray:
        return self.booster.predict(xgb.DMatrix(X_t), iteration_range=(0, self.n_trees))


def _temperature(p: np.ndarray, T: float) -> np.ndarray:
    """Temperature scaling of probabilities: softmax(log(p) / T)."""
    return softmax(np.log(np.clip(p, 1e-7, 1.0)) / T, axis=1)


class XGBoostModel(ClassifierMixin, BaseEstimator):
    """Regularised, early-stopped, temperature-calibrated XGBoost on the core window.

    Parameters
    ----------
    feature_set : {"base", "full"}
        "base" = BASE_NUMERIC-derived columns only; "full" = all TREE_NUMERIC columns.
    fit_on, out_lo, out_hi, out_w, n_cuts : see `select_training_window`
        (default: core window [0.30, 0.50], per-car unit weights).
    max_rounds, early_stopping_rounds : cap and patience of the inner early stopping.
    inner_folds : circuit-grouped inner folds for early stopping + temperature.
    calibrate : fit temperature scaling on the inner out-of-fold predictions.
    n_bags : boosters trained with row/column sampling seeds SEED + i (i < n_bags), each with
        its own early-stopped tree count; their probabilities are averaged before calibration.
    extra_weight : total training weight per car of the extra rows (EXTRA_COL == 1, see
        `select_training_window`); 0 = ignored. Never used for early stopping or the temperature.
    """

    def __init__(
        self,
        feature_set: str = "base",
        fit_on: str = "window",
        out_lo: float | None = None,
        out_hi: float | None = None,
        out_w: float = 0.30,
        n_cuts: int = 20,
        max_rounds: int = 3000,
        early_stopping_rounds: int = 100,
        inner_folds: int = 5,
        calibrate: bool = True,
        max_depth: int = 2,
        learning_rate: float = 0.03,
        min_child_weight: float = 20.0,
        subsample: float = 0.6,
        colsample_bytree: float = 0.6,
        reg_lambda: float = 10.0,
        n_jobs: int = -1,
        n_bags: int = 1,
        extra_weight: float = 0.0,
    ):
        self.feature_set = feature_set
        self.fit_on = fit_on
        self.out_lo = out_lo
        self.out_hi = out_hi
        self.out_w = out_w
        self.n_cuts = n_cuts
        self.max_rounds = max_rounds
        self.early_stopping_rounds = early_stopping_rounds
        self.inner_folds = inner_folds
        self.calibrate = calibrate
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.n_jobs = n_jobs
        self.n_bags = n_bags
        self.extra_weight = extra_weight

    # ---------------------------------------------------------------- design
    def _design(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.feature_set not in ("base", "full"):
            raise ValueError(f"feature_set must be 'base' or 'full', got {self.feature_set!r}")
        D = build_tree_design(X, cat_cols=TREE_CATEGORICAL)
        if self.feature_set == "base":
            drop = [
                c
                for c in D.columns
                if c in _NEW_CAUSAL
                or c in _DERIVED_FROM_NEW_CAUSAL
                or any(c.endswith(f"_x_{f}") for f in _NEW_CAUSAL)
            ]
            D = D.drop(columns=drop)
        bad = _FORBIDDEN & set(D.columns)
        assert not bad, f"forbidden columns reached the XGBoost design: {sorted(bad)}"
        return D

    def _params(self, bag: int = 0) -> dict:
        return {
            "objective": "multi:softprob",
            "num_class": len(CLASSES),
            "eval_metric": "mlogloss",
            "tree_method": "hist",
            "max_depth": self.max_depth,
            "eta": self.learning_rate,
            "min_child_weight": self.min_child_weight,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "lambda": self.reg_lambda,
            "seed": SEED + bag,
            "nthread": self.n_jobs,
        }

    def _preprocess(self, D: pd.DataFrame):
        ct = build_tree_preprocessor(list(D.columns), cat_cols=TREE_CATEGORICAL, impute_numeric=False)
        X_t = ct.fit_transform(D)
        names = [n.split("__", 1)[-1] for n in ct.get_feature_names_out()]
        bad = [n for n in names if n in _FORBIDDEN or n.split("_", 1)[0] in ("circuit", "team", "year")]
        assert not bad, f"forbidden columns reached the XGBoost model: {bad}"
        return ct, X_t.astype(float)

    # ------------------------------------------------------------------- fit
    def fit(self, X: pd.DataFrame, y):
        """Fit on laps X (all columns) with next_compound labels y (no NA); returns self."""
        if self.n_bags < 1:
            raise ValueError(f"n_bags must be >= 1, got {self.n_bags!r}")
        self.classes_ = np.asarray(CLASSES)
        win, y_idx, w = select_training_window(
            X, y, fit_on=self.fit_on, out_lo=self.out_lo, out_hi=self.out_hi,
            out_w=self.out_w, n_cuts=self.n_cuts,
            extra_weight=self.extra_weight,
        )
        extra = extra_mask(win)
        if (y_idx < 0).any():
            invalid = sorted(set(win.loc[y_idx < 0, TARGET].astype(str)))
            raise ValueError(f"training targets must be in {CLASSES}; got {invalid}")
        D = self._design(win)

        # Inner circuit-grouped early stopping (+ OOF predictions for the temperature).
        groups = win["circuit_id"].to_numpy()
        n_splits = min(self.inner_folds, pd.Series(groups[~extra]).nunique())
        oof = np.zeros((len(D), len(CLASSES)))
        best = [[] for _ in range(self.n_bags)]  # best iteration per bag and inner fold
        for tr, va in inner_splits(groups, extra, n_splits):
            ct, X_tr = self._preprocess(D.iloc[tr])
            X_va = ct.transform(D.iloc[va]).astype(float)
            dtr = xgb.DMatrix(X_tr, label=y_idx[tr], weight=w[tr])
            dva = xgb.DMatrix(X_va, label=y_idx[va], weight=w[va])
            for i in range(self.n_bags):
                booster = xgb.train(
                    self._params(i), dtr, num_boost_round=self.max_rounds, evals=[(dva, "va")],
                    early_stopping_rounds=self.early_stopping_rounds, verbose_eval=False,
                )
                n_best = booster.best_iteration + 1
                best[i].append(n_best)
                oof[va] += align_proba(_Booster(booster, n_best), X_va) / self.n_bags
        self.inner_best_iterations_ = best
        self.n_trees_ = [max(1, int(np.median(b))) for b in best]  # one per bag

        # Temperature only (no class bias): one scalar, hard to overfit.
        if self.calibrate:
            p_oof, y_oof, w_oof = oof[~extra], y_idx[~extra], w[~extra]
            ww = w_oof / w_oof.sum()
            rows = np.arange(len(y_oof))

            def nll(log_t: float) -> float:
                p = _temperature(p_oof, np.exp(log_t))
                return float(-np.sum(ww * np.log(p[rows, y_oof])))

            self.temperature_ = float(np.exp(minimize_scalar(nll, bounds=(-2, 2), method="bounded").x))
        else:
            self.temperature_ = 1.0

        # Refit on every training race of the fold with the median best iteration.
        self.ct_, X_all = self._preprocess(D)
        dall = xgb.DMatrix(X_all, label=y_idx, weight=w)
        self.clfs_ = [
            _Booster(xgb.train(self._params(i), dall, num_boost_round=n), n)
            for i, n in enumerate(self.n_trees_)
        ]
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return clipped, row-normalised probabilities in the fixed config.CLASSES order."""
        X_t = self.ct_.transform(self._design(X)).astype(float)
        p = sum(align_proba(clf, X_t) for clf in self.clfs_) / len(self.clfs_)
        return clip_and_normalise(_temperature(p, self.temperature_))
