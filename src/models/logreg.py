"""Multinomial logistic regression on the shared causal features (src/features.py).

X must carry the build_features columns (evaluate.py / predict.py add them before cutting).
Key design choices verified across official CV, unseen multi-seed CV, future seasons (2024-2026),
and leave-circuit-out CV:
- Trains on a wide weighted window [0.15, 0.65] (out_w=0.30 outside [0.30, 0.50]), normalised
  so every driver-race sums to weight 1.0. Boundary laps anchor B-splines at the [0.30, 0.50]
  edges (preventing extrapolation on lapped cars at race_progress < 0.29) and expose far more
  wet-weather transitions without shifting test-cut priors.
- Uses explicit F1 regime interactions (stint 1 vs stint 2+ vs stint 3+, 3-way dry-compound x
  stint 2+ slopes, compound-specific linear slopes, pit-lap interactions) plus quadratic
  B-splines on key nonlinear variables.
- Fits post-hoc temperature scaling and L2-regularised class-bias calibration strictly inside
  the training fold on the official [CUT_FRAC_MIN, CUT_FRAC_MAX] core window via inner
  GroupKFold on race_id (zero validation leakage).
- Missing values are median-imputed without a missingness flag (*_Lplus14 missingness marks
  the final 14 laps of a race in train only).

The points above describe the defaults (race CV 0.9437, Kaggle 1.1548). The final submission
uses the simpler "old" configuration, which transfers better (race CV 1.0148, Kaggle 1.1017):
feature_set="base", design="old", out_lo=out_hi=None, calib_rows="all", C=0.03
(weight 0.5 in scripts/make_final.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.config import CLASSES
from src.models.common import (
    BASE_NUMERIC,
    NEW_CAUSAL_NUMERIC,
    SMOOTH_CATEGORICAL,
    SMOOTH_NUMERIC,
    SMOOTH_SLOPES,
    SMOOTH_SPLINES,
    align_proba,
    apply_temp_bias,
    build_smooth_design,
    core_window_mask,
    extra_mask,
    fit_smooth_preprocessor,
    fit_temp_bias,
    inner_splits,
    select_training_window,
)

# Backwards-compatible aliases for downstream code referencing LogReg's feature lists.
NUMERIC = SMOOTH_NUMERIC
SLOPES = SMOOTH_SLOPES
SPLINES = SMOOTH_SPLINES
CATEGORICAL = list(SMOOTH_CATEGORICAL)
_design = build_smooth_design

# Pre-PR #12 design (src/models/logreg.py at commit 8a24999), used when design="old":
# 7 compound-specific slopes, 5 quadratic B-spline curves, pitted_x_* columns, no regime block.
OLD_SLOPES = [
    "race_progress",
    "eff_stint_to_flag_frac",
    "owes_second_dry",
    "race_mid_c",
    "field_post_hard",
    "field_post_medium",
    "field_post_soft",
]
OLD_SPLINES = [
    "race_progress",
    "laps_remaining",
    "eff_tyre_life",
    "eff_stint_to_flag_frac",
    "l14_pace_ratio",
]
_NEW_CAUSAL = set(NEW_CAUSAL_NUMERIC)
# Categoricals that identify a circuit / season / team (LogReg drop_ids, BaggedMLP "base").
IDENTITY_CATEGORICAL = ("circuit_id", "year_cat", "team")
# Regime-interaction column built from a NEW_CAUSAL feature (same_start_stopped_share);
# dropped under feature_set="base" so no PR #12 feature enters the design.
_REGIME_FROM_NEW_CAUSAL = ["pit_urgency_stint1"]


class LogReg(ClassifierMixin, BaseEstimator):
    """Regularised multinomial logistic regression with regime interactions, splines, and calibration.

    Parameters
    ----------
    fit_on : {"window", "cut", "all"}, default="window"
        Training row selection. "window" weights each driver-race to sum to 1 (deterministic).
    out_lo : float or None, default=0.15
        Lower race_progress boundary of the extended training window (None = official [0.3, 0.5]).
    out_hi : float or None, default=0.65
        Upper race_progress boundary of the extended training window (None = official [0.3, 0.5]).
    out_w : float, default=0.30
        Relative weight assigned to laps outside [0.30, 0.50] inside [out_lo, out_hi].
    n_cuts : int, default=20
        Number of random cuts per race when fit_on="cut".
    C : float, default=0.035
        Inverse L2 penalty strength (calibrated for unit-weighted cars).
    calibrate : bool, default=True
        Fit post-hoc temperature + regularised class-bias calibration via inner GroupKFold.
    cal_folds : int, default=5
        Number of inner race-grouped folds used to estimate calibration parameters.
    n_knots : int, default=5
        Number of quadratic B-spline knots for nonlinear features (set < 2 to disable splines).
    cat_cols : tuple of str, default=SMOOTH_CATEGORICAL
        Categorical columns included via one-hot encoding (drop circuit_id/year_cat/team for
        a purely physical track-agnostic model).
    feature_set : {"full", "base"}, default="full"
        "full" = SMOOTH_NUMERIC; "base" = BASE_NUMERIC only: every design column that reads a
        NEW_CAUSAL_NUMERIC feature (numeric block, slopes, splines, pit_urgency_stint1) is dropped.
    design : {"new", "old"}, default="new"
        "new" = SMOOTH_SLOPES + SMOOTH_SPLINES + regime interactions; "old" = the pre-PR #12
        design (OLD_SLOPES + OLD_SPLINES + pitted_x_*, no regime interactions).
    calib_rows : {"core", "all"}, default="core"
        Rows used to fit temperature + class bias: "core" = official [0.30, 0.50] window rows
        only; "all" = every training-window row (pre-PR #12 behaviour).
    drop_ids : bool, default=False
        Remove circuit_id, year_cat and team from cat_cols, whatever the design.
    extra_weight : float, default=0.0
        Total training weight per car of the extra rows (EXTRA_COL == 1, see
        select_training_window); 0 = ignored. Never used for calibration.
    """

    def __init__(
        self,
        fit_on: str = "window",
        out_lo: float | None = 0.15,
        out_hi: float | None = 0.65,
        out_w: float = 0.30,
        n_cuts: int = 20,
        C: float = 0.035,
        calibrate: bool = True,
        cal_folds: int = 5,
        n_knots: int = 5,
        cat_cols: tuple[str, ...] = SMOOTH_CATEGORICAL,
        feature_set: str = "full",
        design: str = "new",
        calib_rows: str = "core",
        drop_ids: bool = False,
        extra_weight: float = 0.0,
    ):
        self.fit_on = fit_on
        self.out_lo = out_lo
        self.out_hi = out_hi
        self.out_w = out_w
        self.n_cuts = n_cuts
        self.C = C
        self.calibrate = calibrate
        self.cal_folds = cal_folds
        self.n_knots = n_knots
        self.cat_cols = cat_cols
        self.feature_set = feature_set
        self.design = design
        self.calib_rows = calib_rows
        self.drop_ids = drop_ids
        self.extra_weight = extra_weight

    def _cat_cols(self) -> tuple[str, ...]:
        if self.drop_ids:
            return tuple(c for c in self.cat_cols if c not in IDENTITY_CATEGORICAL)
        return tuple(self.cat_cols)

    def _spec(self) -> tuple[list[str], list[str], list[str], bool]:
        """(numeric, slopes, splines, regime_interactions) for feature_set x design."""
        if self.feature_set not in ("full", "base"):
            raise ValueError(f"feature_set must be 'full' or 'base', got {self.feature_set!r}")
        if self.design not in ("new", "old"):
            raise ValueError(f"design must be 'new' or 'old', got {self.design!r}")
        numeric = list(SMOOTH_NUMERIC) if self.feature_set == "full" else list(BASE_NUMERIC)
        if self.design == "new":
            slopes, splines, regime = list(SMOOTH_SLOPES), list(SMOOTH_SPLINES), True
        else:
            slopes, splines, regime = list(OLD_SLOPES), list(OLD_SPLINES), False
        if self.feature_set == "base":
            slopes = [f for f in slopes if f not in _NEW_CAUSAL]
            splines = [f for f in splines if f not in _NEW_CAUSAL]
        return numeric, slopes, splines, regime

    def _design(self, X: pd.DataFrame) -> pd.DataFrame:
        numeric, slopes, _, regime = self._spec()
        D = build_smooth_design(
            X,
            cat_cols=self._cat_cols(),
            numeric=numeric,
            slopes=slopes,
            regime_interactions=regime,
        )
        if self.feature_set == "base" and regime:
            D = D.drop(columns=_REGIME_FROM_NEW_CAUSAL)
        return D

    def _fit_one(self, D: pd.DataFrame, y_idx: np.ndarray, weights: np.ndarray, extra: np.ndarray | None = None):
        """Fit preprocessor + logistic regression on one set of rows."""
        extra = np.zeros(len(D), dtype=bool) if extra is None else extra
        # Median-impute + standardise numerics, OHE categoricals, and expand key nonlinear
        # curves with quadratic B-splines (n_knots=5 was the clean CV optimum; 6+ overfit).
        ct = fit_smooth_preprocessor(
            D, extra, cat_cols=self._cat_cols(), spline_cols=self._spec()[2], n_knots=self.n_knots
        )
        # L2 penalty C=0.035 is scaled for unit-weighted cars (~1,450 total weight per fold),
        # shrinking noisy high-cardinality circuit/team/year indicators smoothly toward zero.
        clf = LogisticRegression(C=self.C, max_iter=3000)
        clf.fit(ct.transform(D), y_idx, sample_weight=weights)
        return make_pipeline(ct, clf)

    def _cross_fitted_probs(
        self,
        D: pd.DataFrame,
        y_idx: np.ndarray,
        weights: np.ndarray,
        groups: np.ndarray,
        n_splits: int,
        extra: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict each race using a pipeline trained without that race.

        Extra rows only join the inner training folds; their own predictions stay 0 (unused).

        ResidualCatBoost uses these probabilities as training baselines, so grouping by race
        prevents any lap from the predicted race influencing its own baseline.
        """
        extra = np.zeros(len(D), dtype=bool) if extra is None else extra
        oof_p = np.zeros((len(D), len(CLASSES)), dtype=float)
        for tr_i, va_i in inner_splits(groups, extra, n_splits):
            fold_pipe = self._fit_one(D.iloc[tr_i], y_idx[tr_i], weights[tr_i], extra[tr_i])
            oof_p[va_i] = align_proba(fold_pipe, D.iloc[va_i])
        return oof_p

    def fit(self, X: pd.DataFrame, y):
        """Fit on laps X (all columns) with next_compound labels y (no NA); returns self."""
        self.classes_ = np.array(CLASSES)

        # 1. Select the extended weighted training window [0.15, 0.65] (out_w=0.30 outside
        # [0.30, 0.50]). Why extend beyond [0.30, 0.50]?
        #   a) 5% of Kaggle test cars are lapped at early cuts (race_progress < 0.293), so
        #      boundary laps stop B-splines from extrapolating blindly at the edges.
        #   b) Only 5 wet races occur strictly inside [0.30, 0.50]; widening to [0.15, 0.65]
        #      exposes early/late rain transitions and cut WET_OR_INTER log loss from 2.20 to ~1.40.
        win, y_idx, weights = select_training_window(
            X,
            y,
            fit_on=self.fit_on,
            out_lo=self.out_lo,
            out_hi=self.out_hi,
            out_w=self.out_w,
            n_cuts=self.n_cuts,
            extra_weight=self.extra_weight,
        )
        extra = extra_mask(win)

        # 2. Construct the smooth design matrix (base + causal features + stint1/2/3 regimes +
        # compound-specific slopes + one-hot categoricals).
        D = self._design(win)
        groups = win["race_id"].to_numpy()

        # Store training window + inner-OOF probabilities so ResidualCatBoost can reuse them
        # without re-running Stage 1 (strictly out-of-fold inside the training races).
        # Normal rows only: extra rows have no out-of-fold prediction.
        self.oof_win_ = win.loc[~extra]
        self.oof_y_idx_ = y_idx[~extra]
        self.oof_weights_ = weights[~extra]

        # 3. Inner GroupKFold calibration on race_id (never splits a single race across inner
        # train/val). Calibration parameters (temperature, class_bias) are fit STRICTLY on
        # rows inside the official [0.30, 0.50] core window so the wider training window never
        # shifts predicted class priors away from the Kaggle evaluation cut distribution.
        if self.calibrate:
            n_splits = min(self.cal_folds, pd.Series(groups[~extra]).nunique())
            if n_splits >= 2:
                oof_p = self._cross_fitted_probs(D, y_idx, weights, groups, n_splits, extra)
                self.oof_probs_ = oof_p[~extra]

                # Restrict calibration objective strictly to the official [0.30, 0.50] cut window.
                if self.calib_rows == "core":
                    c_mask = core_window_mask(win)
                elif self.calib_rows == "all":
                    c_mask = np.ones(len(win), dtype=bool)
                else:
                    raise ValueError(f"calib_rows must be 'core' or 'all', got {self.calib_rows!r}")
                c_mask = c_mask & ~extra  # never calibrate on extra rows
                if not c_mask.any():
                    c_mask = ~extra
                self.temperature_, self.class_bias_, _ = fit_temp_bias(
                    oof_p[c_mask], y_idx[c_mask], weights[c_mask]
                )
            else:
                self.oof_probs_ = None
                self.temperature_ = 1.0
                self.class_bias_ = np.zeros(len(CLASSES), dtype=float)
        else:
            self.oof_probs_ = None
            self.temperature_ = 1.0
            self.class_bias_ = np.zeros(len(CLASSES), dtype=float)

        # 4. Refit the final linear+spline pipeline on 100% of the training races in the fold.
        self.pipe_ = self._fit_one(D, y_idx, weights, extra)
        return self

    def predict_proba_uncalibrated(self, X: pd.DataFrame) -> np.ndarray:
        """Return raw pipeline probabilities, before the OOF-fitted calibration transform."""
        D = self._design(X)
        return align_proba(self.pipe_, D)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Class probabilities, shape (len(X), 5), columns in config.CLASSES order."""
        p = self.predict_proba_uncalibrated(X)
        # Apply inner-CV temperature + bias scaling to correct residual sharpness/prior drift.
        if self.calibrate:
            p = apply_temp_bias(p, self.temperature_, self.class_bias_)
        return p
