"""The blends of our last two Kaggle submissions (21 and 22 December).

look_ahead_blend(train, X) and two_stage_blend(train, X) fit on laps with a known target and return
the probabilities of the rows X in CLASSES order. Both need the columns of
src/race_features.py: add_race_features(), so both use result_status, a column of the test set that
is only known after the race. The 3-way blend we recommend does not use it.
"""

from contextlib import contextmanager

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.config import CLASSES, CUT_FRAC_MAX, CUT_FRAC_MIN, DRIVER_KEYS, TARGET
from src.metrics import clip_and_normalise
from src.models import build, common
from src.models.xgboost_model import XGBoostModel
from src.race_features import CRASHED, FINISHED, OUTCOME, PACE, TYRES, WET, WINDOW

WET_IDX, NONE_IDX = CLASSES.index("WET_OR_INTER"), CLASSES.index("NONE")

# build_features() columns the "base" models leave out; copied under a new name to add them back.
GAPS = ["log_gap_behind", "free_pit_15s", "free_pit_x_stint2plus", "tyre_life_vs_same_start_pit",
        "track_limit_deletions_so_far", "time_penalties_announced_so_far"]
GAPS_COPY = [f"g_{c}" for c in GAPS]
SMOOTH_EXTRA = ["r_unlap", "own_res", "own_unlap", "s2_r_unlap", "s2_own_res", "pit_loss_rel", "race_deg"]
TREE_EXTRA = WINDOW + OUTCOME + TYRES
# The logistic regression of the 3-way blend.
OLD_LOGREG = {"feature_set": "base", "design": "old", "out_lo": None, "out_hi": None, "calib_rows": "all", "C": 0.03}
XGB_PARAMS = {"max_depth": 3, "eta": 0.04, "subsample": 0.6, "colsample_bytree": 0.15, "lambda": 20,
              "min_child_weight": 8, "tree_method": "hist", "max_bin": 64,
              "nthread": 1}  # one thread, so that the result does not depend on the number of cores


@contextmanager
def extra_inputs(columns: list[str], extra: list[str]):
    """Temporarily append `extra` to one of the shared input column lists of src/models/common.py."""
    before = list(columns)
    columns.extend(extra)
    try:
        yield
    finally:
        columns[:] = before


def _fit_predict(name: str, params: dict, extra: list[str], train: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
    """A registered model on its "base" inputs plus `extra`."""
    with extra_inputs(common.BASE_NUMERIC, extra):
        model = build(name, **params).fit(train, train[TARGET])
        return clip_and_normalise(model.predict_proba(X))


def _core_laps(train: pd.DataFrame) -> pd.DataFrame:
    """Laps inside the cut window, every third lap of a car."""
    return train[train.race_progress.between(CUT_FRAC_MIN, CUT_FRAC_MAX)
                 & (train.lap_number % 3 == train.driver_number.astype(int) % 3)].copy()


def _tree_inputs(train: pd.DataFrame, X: pd.DataFrame, extra: list[str]):
    """(training inputs, inputs of X, target index, weights): every car in a race weighs the same."""
    base = XGBoostModel()
    with extra_inputs(common.TREE_NUMERIC, extra):
        prep, A = base._preprocess(base._design(train))
        B = xgb.DMatrix(prep.transform(base._design(X)).astype(float))
    weight = 1 / train.groupby(DRIVER_KEYS).lap_number.transform("size").to_numpy(float)
    return A, B, pd.Index(CLASSES).get_indexer(train[TARGET]), weight


def _soften(p: np.ndarray, T: float) -> np.ndarray:
    p = p ** (1 / T)
    return p / p.sum(axis=1, keepdims=True)


def fit_look_ahead_xgb(train: pd.DataFrame, X: pd.DataFrame, n_seeds: int = 4, rounds: int = 600, T: float = 1.15) -> np.ndarray:
    """One five-class XGBoost."""
    A, B, y, weight = _tree_inputs(_core_laps(train), X, TREE_EXTRA)
    d = xgb.DMatrix(A, label=y, weight=weight)
    params = {**XGB_PARAMS, "objective": "multi:softprob", "num_class": len(CLASSES)}
    p = sum(xgb.train({**params, "seed": seed}, d, rounds).predict(B) for seed in range(n_seeds))
    return clip_and_normalise(_soften(p / n_seeds, T))


def fit_two_stage_xgb(train: pd.DataFrame, X: pd.DataFrame, n_seeds: int = 2, rounds: int = 500, T: float = 1.12) -> np.ndarray:
    """XGBoost in two steps: P(no further stop), then the compound given a stop."""
    train = _core_laps(train)
    finished = train.result_status.str.match(FINISHED).to_numpy(bool)
    # A training car that retires must not count itself among the retirements to come.
    crashed = train.result_status.astype(str).str.contains(CRASHED).to_numpy(float)
    train["r_dnf"] = np.clip(train.r_dnf - (~finished).astype(float), 0, 5)
    train["r_nodnf"] = (train.r_dnf == 0).astype(float)
    train["r_crash"] = np.clip(train.r_crash - crashed, 0, 4)
    A, B, y, weight = _tree_inputs(train, X, TREE_EXTRA + GAPS_COPY + PACE)
    stops = y != NONE_IDX
    d_none = xgb.DMatrix(A[finished], label=~stops[finished], weight=weight[finished])
    d_tyre = xgb.DMatrix(A[stops], label=y[stops], weight=weight[stops])
    margin = tyre = 0
    for seed in range(n_seeds):
        none_model = xgb.train({**XGB_PARAMS, "objective": "binary:logistic", "seed": seed}, d_none, rounds)
        tyre_model = xgb.train({**XGB_PARAMS, "objective": "multi:softprob", "num_class": 4, "seed": seed}, d_tyre, rounds)
        margin = margin + none_model.predict(B, output_margin=True) / n_seeds
        tyre = tyre + tyre_model.predict(B) / n_seeds
    p_none = 1 / (1 + np.exp(-margin / T))
    return clip_and_normalise(np.c_[_soften(tyre, T) * (1 - p_none)[:, None], p_none])


def rain_inputs(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(inputs of the rain model, rows where rain matters)."""
    def col(name, default):
        return d[name].astype(float).fillna(default).to_numpy()

    wet = d.compound.isin(WET).to_numpy(float)
    rain, slowest = col("fut_rain", 0), col("gp_max", 1)
    slow, very_slow = np.clip(col("gp_med", 1) - 1.02, 0, 0.2), np.clip(slowest - 1.04, 0, 0.2)
    fast = np.clip(0.99 - col("gp_min", 1), 0, 0.2)
    left = col("laps_remaining", 0) / col("scheduled_laps", 60)
    inputs = np.c_[wet, (1 - wet) * rain, (1 - wet) * slow * 10, (1 - wet) * very_slow * 10,
                   wet * rain, wet * col("fut_rain_last", 0), wet * slow * 10, wet * fast * 10, wet * left]
    return inputs, (wet > 0) | (slowest > 1.05) | ((rain > 0) & (slowest > 1.03))


def correct_for_rain(p: np.ndarray, train: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
    """On rain rows, average P(WET_OR_INTER) with a small logistic regression fitted on rain rows only."""
    train = train[train.race_progress.between(0.15, 0.65)]
    A, rows = rain_inputs(train)
    race = train.race_id[rows]
    scaler = StandardScaler().fit(A[rows])
    model = LogisticRegression(C=0.03, max_iter=500).fit(
        scaler.transform(A[rows]), (train[TARGET] == "WET_OR_INTER").to_numpy(int)[rows],
        sample_weight=10 / race.map(race.value_counts()).to_numpy(float))  # every race weighs the same
    B, rows = rain_inputs(X)
    p = p.copy()
    if rows.any():
        old = p[rows, WET_IDX]
        new = 0.5 * old + 0.5 * np.clip(model.predict_proba(scaler.transform(B[rows]))[:, 1], 0.01, 0.97)
        p[rows] *= ((1 - new) / (1 - old))[:, None]
        p[rows, WET_IDX] = new
    return p


def _wide_window(train: pd.DataFrame) -> pd.DataFrame:
    return train[train.race_progress.between(0.12, 0.7)].reset_index(drop=True)


def look_ahead_blend(train: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
    """0.4 logistic regression + 0.4 XGBoost + 0.2 neural network (Kaggle 1.0688)."""
    train = _wide_window(train)
    return (0.4 * _fit_predict("logreg", OLD_LOGREG, SMOOTH_EXTRA, train, X)
            + 0.4 * fit_look_ahead_xgb(train, X)
            + 0.2 * _fit_predict("mlp", {"feature_set": "base"}, SMOOTH_EXTRA, train, X))


def two_stage_blend(train: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
    """0.5 logistic regression + 0.5 two-stage XGBoost, then the rain correction (Kaggle 1.0686)."""
    train, X = (d.assign(**{copy: d[c] for copy, c in zip(GAPS_COPY, GAPS)}) for d in (_wide_window(train), X))
    p = (0.5 * _fit_predict("logreg", OLD_LOGREG, SMOOTH_EXTRA + GAPS_COPY, train, X)
         + 0.5 * fit_two_stage_xgb(train, X))
    return correct_for_rain(p, train, X)
