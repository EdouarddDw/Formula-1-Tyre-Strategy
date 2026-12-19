"""Deliberately simple, cautious two-stage logistic model built to generalise to the Kaggle test.

Experimental, not used in the final submission. Log loss (race / circuit / chrono CV):
- robust, defaults: 1.0438 / 1.0942 / 1.0036
- robust, best swept configuration (C1=1, lam=0.1, floor=0.02, five extra_groups):
  1.0217 / 1.0547 / 0.9592
- weather_table: 1.2917 / 1.3412 / not run
weather_regime and REGIMES are also used by the diagnostic scripts.

Motivation (results/shift_check.txt): CV ~0.93 vs Kaggle 1.13-1.18 is not explained by
covariate shift (adversarial AUC ~0.45-0.46) but by losses in rare regimes: wet and drying
races (rain now, dry at L+14) are a few training races. So this model trades race-CV score
for caution:

- Features: the ORIGINAL logreg feature set (pre-PR #12: BASE_NUMERIC, 7 dry-compound slopes,
  5 splines, pitted interactions, compound / compound|stint cells) computed from the current
  features.py, with NO circuit_id, team, year or circuit-geometry columns. `extra_groups`
  adds the newer columns of named features.py groups (see EXTRA_GROUPS).
- Weather regime categorical (both stages and the table):
  dry / rain_coming / raining / drying / wet_steady.
- Two stages, L2 logistic: P(stop again) on all window rows (C1), then
  P(compound | stop) on rows with target != NONE (C2).
  P(NONE) = 1 - P(stop), P(k) = P(stop) * P(k | stop).
- Shrinkage to a weather-aware transition table (regime x current compound class),
  Laplace-smoothed towards the global prior: p = (1 - lam) * p_model + lam * p_table.
- Temperature-only calibration on inner out-of-fold predictions grouped by circuit_id,
  fitted on core-window rows only. Then a probability floor and renormalisation.
- Training rows / weights: select_training_window (same defaults as LogReg).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

from src.config import CLASSES, SEED
from src.models.common import (
    BASE_NUMERIC,
    DRY,
    build_smooth_preprocessor,
    core_window_mask,
    select_training_window,
)

NONE_IDX = CLASSES.index("NONE")
STOP_CLASSES = [c for c in CLASSES if c != "NONE"]  # stage-2 output order
WET_TYRES = ("INTERMEDIATE", "WET")
REGIMES = ("dry", "rain_coming", "raining", "drying", "wet_steady")

# Original pre-PR #12 logreg design (commit 670af27): NUMERIC == common.BASE_NUMERIC.
SLOPES = [
    "race_progress", "eff_stint_to_flag_frac", "owes_second_dry", "race_mid_c",
    "field_post_hard", "field_post_medium", "field_post_soft",
]  # fmt: skip
SPLINES = ["race_progress", "laps_remaining", "eff_tyre_life", "eff_stint_to_flag_frac", "l14_pace_ratio"]
CATEGORICAL = ("compound", "cell", "regime")

# Columns each features.py group added after the original design (group name = function name).
# circuit_geometry is deliberately not offered (no circuit-identifying columns).
EXTRA_GROUPS = {
    "pit_and_stint_state": ["rf_tyre_change"],
    "tyre_allocation_hardness": ["race_hard_med_gap", "race_med_soft_gap", "is_step_skip"],
    "field_strategy_context": [
        "same_start_stopped_share", "same_start_median_pit_frac", "tyre_life_vs_same_start_pit",
    ],
    "pace_and_degradation": ["l14_vs_recent_pace", "race_had_wet"],
    "neutralisation_oracle": [
        "any_neutral_L14", "sc14_x_progress", "sc14_x_tyre_life", "sc14_x_stint_to_flag",
        "vsc14_x_tyre_life", "rf14_x_progress", "sc_laps_so_far", "had_red_flag_race",
    ],
    "free_pit_and_position_context": [
        "in_points", "pos_gain_from_start", "is_last_car", "free_pit_15s", "free_pit_22s",
        "log_gap_behind", "free_pit_x_stint2plus", "free_pit_x_no_owe",
    ],
}  # fmt: skip


def weather_regime(X: pd.DataFrame) -> np.ndarray:
    """dry / rain_coming / raining / drying / wet_steady per row.

    rain_coming: dry now, rain at L+14.  raining: rain now and at L+14 on dry tyres.
    wet_steady: rain now and at L+14 on INTERMEDIATE/WET.  drying: rain now but dry at L+14,
    or on INTERMEDIATE/WET with no rain now or at L+14 (track drying out).
    A missing rainfall_Lplus14 (race over by L+14; ~1% of test rows) takes the current rainfall.
    """
    rain = X["rainfall"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    r14 = X["rainfall_Lplus14"].astype("boolean")
    rain14 = np.where(r14.isna().to_numpy(), rain, r14.fillna(False).to_numpy(dtype=bool))
    wet = X["compound"].isin(WET_TYRES).to_numpy()
    return np.select(
        [~rain & rain14, rain & rain14 & ~wet, rain & rain14 & wet, rain & ~rain14, wet],
        ["rain_coming", "raining", "wet_steady", "drying", "drying"],
        default="dry",
    )


def compound_class(X: pd.DataFrame) -> np.ndarray:
    """SOFT / MEDIUM / HARD / WET (inter or wet) / UNKNOWN."""
    comp = X["compound"].astype(object)
    return np.where(comp.isin(DRY), comp.astype(str), np.where(comp.isin(WET_TYRES), "WET", "UNKNOWN"))



def _table_cells(X: pd.DataFrame) -> pd.Series:
    """Table key of each row: weather regime | current compound class."""
    return pd.Series(weather_regime(X)) + "|" + compound_class(X)


def fit_weather_table(
    X: pd.DataFrame, y_idx: np.ndarray, w: np.ndarray, alpha: float
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """P(class | weather regime x compound class), weighted counts (cars) + alpha * global prior.

    Returns (cell -> probabilities, global prior).
    """
    prior = np.bincount(y_idx, weights=w, minlength=len(CLASSES)) / w.sum()
    prior = np.clip(prior, 1e-4, None) / np.clip(prior, 1e-4, None).sum()
    cells = _table_cells(X)
    table = {}
    for cell, idx in cells.groupby(cells).groups.items():
        idx = np.asarray(idx)
        counts = np.bincount(y_idx[idx], weights=w[idx], minlength=len(CLASSES))
        table[cell] = (counts + alpha * prior) / (counts.sum() + alpha)
    return table, prior


def predict_weather_table(table: dict[str, np.ndarray], prior: np.ndarray, X: pd.DataFrame) -> np.ndarray:
    """Table row of each car's cell; unseen cells fall back to the global prior."""
    return np.vstack([table.get(c, prior) for c in _table_cells(X)])


class WeatherTable(ClassifierMixin, BaseEstimator):
    """The weather-aware transition table of RobustTwoStage as a model of its own.

    Experimental, not used in the final submission (race CV 1.2917, circuit CV 1.3412).

    Same training rows / weights and table_alpha defaults as RobustTwoStage; no calibration
    (smoothed frequencies) and no floor (the smoothing already keeps every class above 0).
    """

    def __init__(
        self,
        table_alpha: float = 5.0,
        fit_on: str = "window",
        out_lo: float | None = 0.15,
        out_hi: float | None = 0.65,
        out_w: float = 0.30,
        n_cuts: int = 20,
    ):
        self.table_alpha = table_alpha
        self.fit_on = fit_on
        self.out_lo = out_lo
        self.out_hi = out_hi
        self.out_w = out_w
        self.n_cuts = n_cuts

    def fit(self, X: pd.DataFrame, y):
        """Fit on laps X (all columns) with next_compound labels y (no NA); returns self."""
        self.classes_ = np.array(CLASSES)
        win, y_idx, w = select_training_window(
            X, y, fit_on=self.fit_on, out_lo=self.out_lo, out_hi=self.out_hi,
            out_w=self.out_w, n_cuts=self.n_cuts,
        )
        self.table_, self.prior_ = fit_weather_table(win, y_idx, w, self.table_alpha)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Class probabilities, shape (len(X), 5), columns in config.CLASSES order."""
        return predict_weather_table(self.table_, self.prior_, X)


class RobustTwoStage(ClassifierMixin, BaseEstimator):
    """Two-stage L2 logistic + weather-aware transition-table shrinkage + temperature + floor.

    Experimental, not used in the final submission (defaults: race CV 1.0438, circuit CV 1.0942).

    Parameters
    ----------
    C1, C2 : inverse L2 strength of stage 1 (stop vs NONE) and stage 2 (compound | stop).
    lam : weight of the transition table in the final mixture.
    floor : minimum probability after calibration (then renormalised).
    extra_groups : names from EXTRA_GROUPS whose columns are added to the design.
    table_alpha : Laplace pseudo-count (in car units) pulling table cells to the global prior.
    cal_folds : inner GroupKFold splits on circuit_id for the temperature (0 = no calibration).
    fit_on, out_lo, out_hi, out_w, n_cuts : select_training_window, same defaults as LogReg.
    n_knots : B-spline knots for SPLINES.
    """

    def __init__(
        self,
        C1: float = 0.1,
        C2: float = 0.1,
        lam: float = 0.2,
        floor: float = 0.01,
        extra_groups: list[str] | tuple[str, ...] = (),
        table_alpha: float = 5.0,
        cal_folds: int = 5,
        fit_on: str = "window",
        out_lo: float | None = 0.15,
        out_hi: float | None = 0.65,
        out_w: float = 0.30,
        n_cuts: int = 20,
        n_knots: int = 5,
        verbose: bool = False,
    ):
        self.C1 = C1
        self.C2 = C2
        self.lam = lam
        self.floor = floor
        self.extra_groups = extra_groups
        self.table_alpha = table_alpha
        self.cal_folds = cal_folds
        self.fit_on = fit_on
        self.out_lo = out_lo
        self.out_hi = out_hi
        self.out_w = out_w
        self.n_cuts = n_cuts
        self.n_knots = n_knots
        self.verbose = verbose

    # ------------------------------------------------------------------ design
    def _extra_cols(self) -> list[str]:
        unknown = set(self.extra_groups) - set(EXTRA_GROUPS)
        if unknown:
            raise ValueError(f"unknown extra_groups {sorted(unknown)}; available: {sorted(EXTRA_GROUPS)}")
        return [c for g in self.extra_groups for c in EXTRA_GROUPS[g]]

    def _design(self, X: pd.DataFrame) -> pd.DataFrame:
        comp = X["compound"].astype(object).fillna("UNKNOWN")
        D = X[BASE_NUMERIC + self._extra_cols()].astype(float).copy()
        for c in DRY:
            mask = (comp == c).to_numpy()
            for f in SLOPES:
                D[f"{c}_x_{f}"] = mask * D[f].fillna(0.0).to_numpy()
        pitted = D["pitted_this_lap"].fillna(0.0).to_numpy()
        D["pitted_x_progress"] = pitted * D["race_progress"].fillna(0.0).to_numpy()
        D["pitted_x_stint1"] = pitted * (X["stint"] == 1).fillna(False).to_numpy(dtype=float)
        D["compound"] = comp.astype(str).to_numpy()
        D["cell"] = D["compound"] + "|" + X["eff_stint"].clip(upper=3).fillna(-1).astype(int).astype(str).to_numpy()
        D["regime"] = weather_regime(X)
        return D

    def _pipe(self, columns: list[str], C: float):
        ct = build_smooth_preprocessor(columns, cat_cols=CATEGORICAL, spline_cols=SPLINES, n_knots=self.n_knots)
        return make_pipeline(ct, LogisticRegression(C=C, max_iter=3000))

    # ------------------------------------------------------------------ core fit / predict
    def _fit_core(self, D: pd.DataFrame, X: pd.DataFrame, y_idx: np.ndarray, w: np.ndarray) -> dict:
        """Fit both stages and the transition table on one set of rows."""
        stop = (y_idx != NONE_IDX).astype(int)
        s1 = self._pipe(list(D.columns), self.C1).fit(D, stop, logisticregression__sample_weight=w)
        m = stop == 1
        y2 = np.array([STOP_CLASSES.index(CLASSES[i]) for i in y_idx[m]])
        s2 = self._pipe(list(D.columns), self.C2).fit(D[m], y2, logisticregression__sample_weight=w[m])

        table, prior = fit_weather_table(X, y_idx, w, self.table_alpha)
        return {"s1": s1, "s2": s2, "table": table, "prior": prior}

    def _predict_core(self, core: dict, D: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
        """P(stop) x P(compound | stop), mixed with the transition table (uncalibrated)."""
        p_stop = core["s1"].predict_proba(D)[:, list(core["s1"].classes_).index(1)]
        p2 = np.zeros((len(D), len(STOP_CLASSES)))
        p2[:, core["s2"].classes_.astype(int)] = core["s2"].predict_proba(D)  # absent class -> 0
        p_model = np.zeros((len(D), len(CLASSES)))
        for j, c in enumerate(STOP_CLASSES):
            p_model[:, CLASSES.index(c)] = p_stop * p2[:, j]
        p_model[:, NONE_IDX] = 1.0 - p_stop
        p_table = predict_weather_table(core["table"], core["prior"], X)
        return (1.0 - self.lam) * p_model + self.lam * p_table

    @staticmethod
    def _temper(p: np.ndarray, T: float) -> np.ndarray:
        return softmax(np.log(np.clip(p, 1e-12, 1.0)) / T, axis=1)

    def _floor(self, p: np.ndarray) -> np.ndarray:
        p = np.maximum(p, self.floor)
        return p / p.sum(axis=1, keepdims=True)

    # ------------------------------------------------------------------ sklearn API
    def fit(self, X: pd.DataFrame, y):
        """Fit on laps X (all columns) with next_compound labels y (no NA); returns self."""
        self.classes_ = np.array(CLASSES)
        win, y_idx, w = select_training_window(
            X, y, fit_on=self.fit_on, out_lo=self.out_lo, out_hi=self.out_hi,
            out_w=self.out_w, n_cuts=self.n_cuts,
        )
        D = self._design(win)

        # Temperature from inner out-of-fold predictions, grouped by circuit (unseen tracks).
        self.temperature_ = 1.0
        groups = win["circuit_id"].astype(str).to_numpy()
        if self.cal_folds >= 2 and len(np.unique(groups)) >= self.cal_folds:
            oof = np.zeros((len(win), len(CLASSES)))
            gkf = GroupKFold(n_splits=self.cal_folds, shuffle=True, random_state=SEED)
            for tr_i, va_i in gkf.split(D, y_idx, groups=groups):
                core = self._fit_core(D.iloc[tr_i], win.iloc[tr_i], y_idx[tr_i], w[tr_i])
                oof[va_i] = self._predict_core(core, D.iloc[va_i], win.iloc[va_i])
            cw = core_window_mask(win)  # calibrate on the official [0.3, 0.5] window only
            L, yc, wc = np.log(np.clip(oof[cw], 1e-12, 1.0)), y_idx[cw], w[cw] / w[cw].sum()
            rows = np.arange(cw.sum())

            def nll(logT):
                return -float(np.sum(wc * log_softmax(L / np.exp(logT), axis=1)[rows, yc]))

            self.temperature_ = float(np.exp(minimize_scalar(nll, bounds=(-1.5, 1.5), method="bounded").x))

        self.core_ = self._fit_core(D, win, y_idx, w)
        if self.verbose:
            reg = pd.Series(weather_regime(win))
            counts = pd.DataFrame({"rows": reg.value_counts(), "car_weight": pd.Series(w).groupby(reg).sum().round(1)})
            print("robust: training regimes\n" + counts.reindex(REGIMES).fillna(0).to_string())
            print(f"robust: temperature = {self.temperature_:.3f}  ({len(self.core_['table'])} table cells)")
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Class probabilities, shape (len(X), 5), columns in config.CLASSES order."""
        X = X.reset_index(drop=True)
        p = self._predict_core(self.core_, self._design(X), X)
        return self._floor(self._temper(p, self.temperature_))
