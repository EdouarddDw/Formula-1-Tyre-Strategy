"""Multinomial logistic regression on the shared causal features (src/features.py).

X must carry the build_features columns (evaluate.py / predict.py add them before cutting).
Key design choices driven by EDA and CV diagnostics:
- Fits on the exact official cut window [CUT_FRAC_MIN, CUT_FRAC_MAX] (default fit_on="window")
  with per-car equal weights (1 / laps_in_window), avoiding Monte Carlo variance from random
  training cuts while matching the test-window class priors.
- Adds domain-informed linear interactions (dry-compound-specific slopes, effective stint cell,
  pit-lap interactions) plus quadratic B-splines on key nonlinear variables (race_progress,
  laps_remaining, eff_tyre_life, eff_stint_to_flag_frac, l14_pace_ratio).
- Fits post-hoc temperature scaling and small L2-regularised class-bias calibration strictly
  inside the training fold via inner GroupKFold on race_id (zero validation leakage).
- Missing values are median-imputed without a missingness flag (*_Lplus14 missingness marks
  the final 14 laps of a race in train only).
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from src.config import CLASSES, CUT_FRAC_MAX, CUT_FRAC_MIN, DRIVER_KEYS, TARGET
from src.models.baselines import _LapsWindowMixin

DRY = ("SOFT", "MEDIUM", "HARD")

# Raw + engineered numeric inputs (keeps race_progress + laps_remaining from the collinear block).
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
]  # fmt: skip

# Features that get a separate linear slope for each current dry compound.
SLOPES = [
    "race_progress",
    "eff_stint_to_flag_frac",
    "owes_second_dry",
    "race_mid_c",
    "field_post_hard",
    "field_post_medium",
    "field_post_soft",
]

# Nonlinear numeric features expanded with quadratic B-splines.
SPLINES = [
    "race_progress",
    "laps_remaining",
    "eff_tyre_life",
    "eff_stint_to_flag_frac",
    "l14_pace_ratio",
]

CATEGORICAL = ["compound", "cell", "circuit_id", "year_cat", "team"]


def _design(X: pd.DataFrame) -> pd.DataFrame:
    """Build the model design matrix with explicit domain interactions."""
    comp = X["compound"].astype(object).fillna("UNKNOWN")
    D = X[NUMERIC].astype(float).copy()

    for c in DRY:
        mask = (comp == c).to_numpy()
        for f in SLOPES:
            D[f"{c}_x_{f}"] = mask * D[f].fillna(0.0).to_numpy()

    pitted = D["pitted_this_lap"].fillna(0.0).to_numpy()
    D["pitted_x_progress"] = pitted * D["race_progress"].fillna(0.0).to_numpy()
    D["pitted_x_stint1"] = pitted * (X["stint"] == 1).fillna(False).to_numpy(dtype=float)

    eff_stint_str = X["eff_stint"].clip(upper=3).fillna(-1).astype(int).astype(str)
    D["compound"] = comp.astype(str)
    D["cell"] = D["compound"] + "|" + eff_stint_str
    D["circuit_id"] = X["circuit_id"].astype(object).fillna("UNKNOWN").astype(str)
    D["year_cat"] = X["year"].astype(str)
    D["team"] = X["team"].astype(object).fillna("UNKNOWN").astype(str)
    return D


def _build_pipeline(columns: list[str], C: float, n_knots: int):
    num_cols = [c for c in columns if c not in CATEGORICAL]
    spl_cols = [c for c in SPLINES if c in num_cols]
    transformers = [
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ]
    if n_knots >= 2 and spl_cols:
        transformers.append(
            (
                "spl",
                make_pipeline(
                    SimpleImputer(strategy="median"),
                    SplineTransformer(n_knots=n_knots, degree=2, include_bias=False),
                    StandardScaler(),
                ),
                spl_cols,
            )
        )
    return make_pipeline(ColumnTransformer(transformers), LogisticRegression(C=C, max_iter=3000))


def _align_proba(pipe, D: pd.DataFrame) -> np.ndarray:
    """Reorder sklearn's alphabetical class probabilities to config.CLASSES."""
    p = pd.DataFrame(pipe.predict_proba(D), columns=pipe.classes_)
    return p.reindex(columns=CLASSES, fill_value=0.0).to_numpy(dtype=float)


class LogReg(_LapsWindowMixin, ClassifierMixin, BaseEstimator):
    """Regularised multinomial logistic regression with splines and inner-CV calibration.

    Parameters
    ----------
    fit_on : {"window", "cut", "all"}, default="window"
        Training row selection. "window" uses all known-target laps in [CUT_FRAC_MIN,
        CUT_FRAC_MAX] weighted so each driver-race sums to 1 (deterministic, matches test).
    n_cuts : int, default=20
        Number of random cuts per race when fit_on="cut".
    C : float, default=0.03
        Inverse L2 penalty strength (calibrated for unit-weighted cars).
    calibrate : bool, default=True
        Fit post-hoc temperature + regularised class-bias calibration via inner GroupKFold.
    cal_folds : int, default=5
        Number of inner race-grouped folds used to estimate calibration parameters.
    n_knots : int, default=5
        Number of B-spline knots for key nonlinear features (set < 2 to disable splines).
    """

    def __init__(
        self,
        fit_on: str = "window",
        n_cuts: int = 20,
        C: float = 0.03,
        calibrate: bool = True,
        cal_folds: int = 5,
        n_knots: int = 5,
    ):
        self.fit_on = fit_on
        self.n_cuts = n_cuts
        self.C = C
        self.calibrate = calibrate
        self.cal_folds = cal_folds
        self.n_knots = n_knots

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
            pipe = _build_pipeline(cols, self.C, self.n_knots)
            pipe.fit(D.iloc[tr_idx], y[tr_idx], logisticregression__sample_weight=weights[tr_idx])
            p_va = np.clip(_align_proba(pipe, D.iloc[va_idx]), 1e-6, 1.0)
            oof_log_p.append(np.log(p_va))
            oof_y.append(y[va_idx])
            oof_w.append(weights[va_idx])

        L = np.vstack(oof_log_p)
        y_idx = pd.Index(CLASSES).get_indexer(np.concatenate(oof_y))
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

        self.pipe_ = _build_pipeline(list(D.columns), self.C, self.n_knots)
        self.pipe_.fit(D, y_arr, logisticregression__sample_weight=weights)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = _align_proba(self.pipe_, _design(X))
        if self.calibrate:
            p = softmax(np.log(np.clip(p, 1e-7, 1.0)) / self.temperature_ + self.class_bias_, axis=1)
        return p
