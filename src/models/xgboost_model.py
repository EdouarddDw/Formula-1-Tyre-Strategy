"""XGBoost multiclass model on the shared causal features."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from src.config import CLASSES, CUT_FRAC_MAX, CUT_FRAC_MIN, DRIVER_KEYS, PROB_EPS, SEED, TARGET
from src.models.baselines import _LapsWindowMixin
from src.models.logreg import CATEGORICAL, NUMERIC, _design


def _make_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    *,
    n_estimators: int,
    max_depth: int,
    learning_rate: float,
    min_child_weight: float,
    subsample: float,
    colsample_bytree: float,
    reg_lambda: float,
    n_jobs: int,
):
    """Impute/encode the shared features, then fit a probabilistic XGBoost classifier.

    XGBoost expects numeric input, so numeric columns get median imputation and
    categorical columns get a one-hot encoding. Unknown categories at prediction
    time are ignored rather than causing an error.
    """
    preprocess = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), numeric_features),
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="constant", fill_value="UNKNOWN"),
                    OneHotEncoder(handle_unknown="ignore"),
                ),
                categorical_features,
            ),
        ]
    )
    classifier = XGBClassifier(
        # softprob returns probabilities for every class, as required by log loss.
        objective="multi:softprob",
        num_class=len(CLASSES),
        eval_metric="mlogloss",
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        min_child_weight=min_child_weight,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_lambda=reg_lambda,
        random_state=SEED,
        n_jobs=n_jobs,
        tree_method="hist",
    )
    return make_pipeline(preprocess, classifier)


class XGBoostModel(_LapsWindowMixin, ClassifierMixin, BaseEstimator):
    """Regularised XGBoost multiclass probabilities with race-window training.

    The default training rows are known-target laps in the official [0.3, 0.5]
    race-progress window, weighted so each driver-race contributes equally.
    Best CV setting so far: max_depth=2, subsample=0.6, colsample_bytree=0.6
    (5-fold, 5-cut log loss 1.0655); defaults remain unchanged for future comparisons.
    """

    def __init__(
        self,
        fit_on: str = "window",
        n_cuts: int = 20,
        n_estimators: int = 500,
        max_depth: int = 3,
        learning_rate: float = 0.03,
        min_child_weight: float = 10.0,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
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

    def _select_training_rows(self, X: pd.DataFrame, y) -> tuple[pd.DataFrame, np.ndarray]:
        """Choose rows and weight them to limit influence from repeated laps per car."""
        if self.fit_on == "window":
            df = X.assign(**{TARGET: np.asarray(y, dtype=object)})
            mask = (df["race_progress"] >= CUT_FRAC_MIN) & (df["race_progress"] <= CUT_FRAC_MAX)
            win = df.loc[mask].reset_index(drop=True)
            # Each car's laps in this window sum to one unit of training weight.
            counts = win.groupby(DRIVER_KEYS)["lap_number"].transform("count").to_numpy(dtype=float)
            return win, 1.0 / counts
        df = self._fit_rows(X, y)
        if self.fit_on == "cut":
            # cut_rows samples n_cuts cut windows per race; scale each sampled row accordingly.
            return df, np.full(len(df), 1.0 / self.n_cuts, dtype=float)
        if self.fit_on == "all":
            counts = df.groupby(DRIVER_KEYS)["lap_number"].transform("count").to_numpy(dtype=float)
            return df, 1.0 / counts
        raise ValueError(f"fit_on must be 'window', 'cut', or 'all', got {self.fit_on!r}")

    def fit(self, X: pd.DataFrame, y):
        self.classes_ = np.asarray(CLASSES)
        df, weights = self._select_training_rows(X, y)
        # XGBoost expects integer labels; config order keeps its columns aligned with submissions.
        y_idx = pd.Index(CLASSES).get_indexer(df[TARGET].astype(object))
        if (y_idx < 0).any():
            invalid = sorted(set(df.loc[y_idx < 0, TARGET].astype(str)))
            raise ValueError(f"training targets must be in {CLASSES}; got {invalid}")

        # _design selects the established model inputs and derives its compound/stint fields.
        D = _design(df)
        numeric_features = [name for name in NUMERIC if name in D.columns]
        categorical_features = [name for name in CATEGORICAL if name in D.columns]
        self.pipe_ = _make_pipeline(
            numeric_features,
            categorical_features,
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            min_child_weight=self.min_child_weight,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            n_jobs=self.n_jobs,
        )
        self.pipe_.fit(D, y_idx, xgbclassifier__sample_weight=weights)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return clipped, row-normalized probabilities in the fixed config.CLASSES order."""
        p = self.pipe_.predict_proba(_design(X))
        # Avoid exact zero probabilities, which make log-loss penalties unbounded.
        p = np.clip(p, PROB_EPS, 1.0)
        return p / p.sum(axis=1, keepdims=True)
