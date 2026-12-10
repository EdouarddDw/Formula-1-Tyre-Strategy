"""Random forest on the shared causal features, with inner-fold probability calibration.

X must carry the build_features columns (evaluate.py / predict.py add them before cutting).
Key design choices, same constraints as the logistic regression:
- Fits on the official cut window [CUT_FRAC_MIN, CUT_FRAC_MAX] (default fit_on="window")
  with per-car equal weights (1 / laps_in_window), so each driver-race counts once and
  the class priors match the test cut. No class weighting: it would distort probabilities.
- Uses the engineered numeric features plus one-hot compound / circuit / team / stint cell.
  Trees form the compound x progress interactions themselves, so the linear slopes and
  splines from logreg are not repeated here.
- Median-imputes missing values and does not add a missingness flag. *_Lplus14 gaps in
  train mark "the race is already over", which never happens at the test cut.
- Raw forest votes are overconfident. Temperature and a small L2 class-bias correction
  are fit on out-of-fold predictions from an inner GroupKFold on race_id, then applied
  to a forest refit on the whole training window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import CLASSES, CUT_FRAC_MAX, CUT_FRAC_MIN, DRIVER_KEYS, SEED, TARGET
from src.models.baselines import _LapsWindowMixin

# Same engineered numerics as LogReg, plus season as an ordered split (trees only).
NUMERIC = [
    "race_progress", "laps_remaining", "scheduled_laps", "eff_stint", "eff_tyre_life",
    "eff_tyre_life_frac", "fresh_tyre", "position", "laps_down", "pit_lane_start",
    "pitted_this_lap", "stops_so_far", "eff_stint_to_flag_frac",
    "used_soft", "used_medium", "used_hard", "used_wet", "n_dry_used", "owes_second_dry",
    "c_hardness", "race_mid_c", "race_hard_c", "race_med_c", "race_soft_c",
    "tyre_deg_s", "l14_pace_ratio", "car_pace_ratio",
    "air_temp_c", "track_temp_c", "humidity_pct", "rainfall", "rainfall_Lplus14", "red_flag_Lplus14",
    "safety_car", "virtual_sc", "safety_car_Lplus14", "virtual_sc_Lplus14",
    "drive_through_pending", "stop_go_pending", "black_orange_flag",
    "field_stopped_share", "field_mean_stops", "stops_vs_field", "tyre_life_vs_field",
    "field_soft_share", "field_medium_share", "field_hard_share", "field_wet_share",
    "field_post_soft", "field_post_medium", "field_post_hard", "field_post_wet",
    "same_post_soft", "same_post_medium", "same_post_hard",
    "tm_stopped", "tm_post_soft", "tm_post_medium", "tm_post_hard",
    "year",
]  # fmt: skip

CATEGORICAL = ["compound", "cell", "circuit_id", "team"]


def _design(X: pd.DataFrame) -> pd.DataFrame:
    """Numeric features plus the discrete strategy cell (compound | capped stint)."""
    D = X[NUMERIC].astype(float).copy()
    comp = X["compound"].astype(object).fillna("UNKNOWN").astype(str)
    eff_stint = X["eff_stint"].clip(upper=3).fillna(-1).astype(int).astype(str)
    D["compound"] = comp
    D["cell"] = comp + "|" + eff_stint
    D["circuit_id"] = X["circuit_id"].astype(object).fillna("UNKNOWN").astype(str)
    D["team"] = X["team"].astype(object).fillna("UNKNOWN").astype(str)
    return D


def _build_pipeline(
    columns: list[str],
    n_estimators: int,
    max_depth: int | None,
    min_samples_leaf: int,
    max_features: str | float,
) -> object:
    num_cols = [c for c in columns if c not in CATEGORICAL]
    cat_cols = [c for c in CATEGORICAL if c in columns]
    pre = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ]
    )
    forest = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        bootstrap=True,
        class_weight=None,
        random_state=SEED,
        n_jobs=-1,
    )
    return make_pipeline(pre, forest)


def _align_proba(pipe, D: pd.DataFrame) -> np.ndarray:
    """Reorder sklearn's alphabetical class probabilities to config.CLASSES."""
    p = pd.DataFrame(pipe.predict_proba(D), columns=pipe.classes_)
    return p.reindex(columns=CLASSES, fill_value=0.0).to_numpy(dtype=float)


class RandomForest(_LapsWindowMixin, ClassifierMixin, BaseEstimator):
    """Random forest with per-car weights and inner-CV temperature calibration.

    Parameters
    ----------
    fit_on : {"window", "cut", "all"}, default="window"
        Training row selection. "window" uses known-target laps in
        [CUT_FRAC_MIN, CUT_FRAC_MAX], weighted so each driver-race sums to 1.
    n_cuts : int, default=20
        Random cuts per race when fit_on="cut".
    n_estimators : int, default=300
        Number of trees.
    max_depth : int or None, default=12
        Maximum tree depth. None grows until min_samples_leaf.
    min_samples_leaf : int, default=40
        Minimum rows in a leaf. The window has several laps per car, so this
        is larger than a one-row-per-car setting.
    max_features : {"sqrt", "log2"} or float, default="sqrt"
        Features considered at each split.
    calibrate : bool, default=True
        Fit temperature + regularised class-bias on inner race-grouped folds.
    cal_folds : int, default=5
        Inner GroupKFold splits used only to estimate the calibration.
    """

    def __init__(
        self,
        fit_on: str = "window",
        n_cuts: int = 20,
        n_estimators: int = 300,
        max_depth: int | None = 12,
        min_samples_leaf: int = 40,
        max_features: str | float = "sqrt",
        calibrate: bool = True,
        cal_folds: int = 5,
    ):
        self.fit_on = fit_on
        self.n_cuts = n_cuts
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.calibrate = calibrate
        self.cal_folds = cal_folds

    def _select_training_rows(self, X: pd.DataFrame, y) -> tuple[pd.DataFrame, np.ndarray]:
        if self.fit_on == "window":
            df = X.assign(**{TARGET: np.asarray(y, dtype=object)})
            mask = (df["race_progress"] >= CUT_FRAC_MIN) & (df["race_progress"] <= CUT_FRAC_MAX)
            win = df.loc[mask].reset_index(drop=True)
            counts = win.groupby(DRIVER_KEYS)["lap_number"].transform("count").to_numpy(dtype=float)
            return win, 1.0 / counts
        df = self._fit_rows(X, y)
        if self.fit_on == "cut":
            return df, np.full(len(df), 1.0 / self.n_cuts, dtype=float)
        counts = df.groupby(DRIVER_KEYS)["lap_number"].transform("count").to_numpy(dtype=float)
        return df, 1.0 / counts

    def _pipe(self, columns: list[str]):
        depth = None if self.max_depth in (None, 0) else int(self.max_depth)
        return _build_pipeline(
            columns,
            n_estimators=int(self.n_estimators),
            max_depth=depth,
            min_samples_leaf=int(self.min_samples_leaf),
            max_features=self.max_features,
        )

    def _fit_calibration(
        self, D: pd.DataFrame, y: np.ndarray, weights: np.ndarray, groups: np.ndarray
    ) -> tuple[float, np.ndarray]:
        n_races = pd.Series(groups).nunique()
        n_splits = min(self.cal_folds, n_races)
        if n_splits < 2:
            return 1.0, np.zeros(len(CLASSES), dtype=float)

        gkf = GroupKFold(n_splits=n_splits)
        oof_log_p, oof_y, oof_w = [], [], []
        cols = list(D.columns)
        for tr_idx, va_idx in gkf.split(D, y, groups=groups):
            pipe = self._pipe(cols)
            pipe.fit(D.iloc[tr_idx], y[tr_idx], randomforestclassifier__sample_weight=weights[tr_idx])
            p_va = np.clip(_align_proba(pipe, D.iloc[va_idx]), 1e-6, 1.0)
            oof_log_p.append(np.log(p_va))
            oof_y.append(y[va_idx])
            oof_w.append(weights[va_idx])

        L = np.vstack(oof_log_p)
        y_idx = pd.Index(CLASSES).get_indexer(np.concatenate(oof_y))
        if (y_idx < 0).any():
            raise ValueError("calibration target contains a label outside CLASSES")
        w = np.concatenate(oof_w)
        w = w / w.sum()
        rows = np.arange(len(y_idx))

        def objective(params: np.ndarray) -> float:
            temp = np.exp(params[0])
            bias = params[1:]
            lp = log_softmax(L / temp + bias, axis=1)
            return float(-np.sum(w * lp[rows, y_idx]) + 0.01 * np.sum(bias**2))

        res = minimize(objective, np.zeros(1 + len(CLASSES)), method="BFGS")
        return float(np.exp(res.x[0])), np.asarray(res.x[1:], dtype=float)

    def fit(self, X: pd.DataFrame, y):
        self.classes_ = np.array(CLASSES)
        df, weights = self._select_training_rows(X, y)
        D = _design(df)
        y_arr = df[TARGET].astype(object).to_numpy()

        if self.calibrate:
            self.temperature_, self.class_bias_ = self._fit_calibration(
                D, y_arr, weights, df["race_id"].to_numpy()
            )
        else:
            self.temperature_ = 1.0
            self.class_bias_ = np.zeros(len(CLASSES), dtype=float)

        self.pipe_ = self._pipe(list(D.columns))
        self.pipe_.fit(D, y_arr, randomforestclassifier__sample_weight=weights)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = _align_proba(self.pipe_, _design(X))
        if self.calibrate:
            p = softmax(np.log(np.clip(p, 1e-7, 1.0)) / self.temperature_ + self.class_bias_, axis=1)
        return p
