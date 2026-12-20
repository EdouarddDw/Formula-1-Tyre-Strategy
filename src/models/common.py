"""Shared window selection, inner-CV calibration, and design-matrix helpers for models.

Imported by the model modules only; not a model itself.

Keeping these utilities in one place avoids copy-paste drift across LogReg, BaggedMLP,
RandomForest, ResidualCatBoost, and BlendEnsemble while enforcing the same anti-leakage rules:
- Training windows weight every driver-race equally (sum of weights = 1 per car-race).
- Optional wider windows [out_lo, out_hi] anchor nonlinear splines at the [0.3, 0.5] cut edges
  and expose more rain transitions, while post-hoc calibration is ALWAYS fit strictly on the
  official [CUT_FRAC_MIN, CUT_FRAC_MAX] core window via inner GroupKFold on race_id.
- Smooth L2-regularised models (LogReg, MLP) receive circuit geometry & full regime interactions;
  tree models exclude static circuit-geometry proxies and high-cardinality IDs to prevent
  memorising individual races on ~76 training races per fold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from src.config import CLASSES, CUT_FRAC_MAX, CUT_FRAC_MIN, DRIVER_KEYS, EXTRA_COL, SEED, TARGET

DRY = ("SOFT", "MEDIUM", "HARD")
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# Original causal numeric inputs from src/features.py + raw race telemetry.
BASE_NUMERIC = [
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

# Newly engineered causal domain features (validated monotonically across 4 generalisation tests).
NEW_CAUSAL_NUMERIC = [
    # Allowed *_Lplus14 neutralisation timing interactions & race chaos history
    "any_neutral_L14", "sc14_x_progress", "sc14_x_tyre_life", "sc14_x_stint_to_flag",
    "vsc14_x_tyre_life", "rf14_x_progress", "sc_laps_so_far",
    # Real-time durability proxy from rivals who started on the same dry compound
    "same_start_stopped_share", "same_start_median_pit_frac", "tyre_life_vs_same_start_pit",
    # Rolling recent pace baseline for rain/SC slowdowns & race wet-tyre history
    "l14_vs_recent_pace", "race_had_wet",
    # Static circuit geometry (helps smooth L2 models generalise to unseen circuits)
    "circuit_length_km", "turns", "turns_per_km", "is_clockwise",
    # Red-flag history & free tyre changes on the grid
    "had_red_flag_race", "rf_tyre_change",
    # Track position & free pit-stop window behind the car
    "in_points", "pos_gain_from_start",
    "is_last_car", "free_pit_15s", "free_pit_22s", "log_gap_behind",
    "free_pit_x_stint2plus", "free_pit_x_no_owe",
    # Pirelli step-skip compound allocation gaps
    "race_hard_med_gap", "race_med_soft_gap", "is_step_skip",
]  # fmt: skip

# Static circuit geometry uniquely identifies circuits, which helps L2-shrunk linear/MLP models
# on unseen tracks but lets greedy decision trees memorise specific races -> excluded from trees.
GEOMETRY_PROXIES = {"circuit_length_km", "turns", "turns_per_km", "is_clockwise"}

SMOOTH_NUMERIC = BASE_NUMERIC + NEW_CAUSAL_NUMERIC
TREE_NUMERIC = BASE_NUMERIC + [c for c in NEW_CAUSAL_NUMERIC if c not in GEOMETRY_PROXIES]

# Features given separate linear slopes for each current dry compound (SOFT, MEDIUM, HARD).
SMOOTH_SLOPES = [
    "race_progress",
    "eff_stint_to_flag_frac",
    "owes_second_dry",
    "race_mid_c",
    "field_post_hard",
    "field_post_medium",
    "field_post_soft",
    "same_start_median_pit_frac",
    "tyre_life_vs_same_start_pit",
    "used_soft",
    "used_medium",
    "used_hard",
    "same_start_stopped_share",
]

# Compact compound-specific slopes for shallow tree models (keeps tree feature space focused).
TREE_SLOPES = [
    "race_progress",
    "eff_stint_to_flag_frac",
    "owes_second_dry",
    "race_mid_c",
    "field_post_hard",
    "field_post_medium",
    "field_post_soft",
    "same_start_median_pit_frac",
    "tyre_life_vs_same_start_pit",
]

# Key nonlinear curves expanded with quadratic B-splines in smooth models.
SMOOTH_SPLINES = [
    "race_progress",
    "laps_remaining",
    "eff_tyre_life",
    "eff_stint_to_flag_frac",
    "l14_pace_ratio",
    "stint2_x_stint_to_flag",
    "tyre_life_vs_same_start_pit",
    "stint2_x_rem_frac",
    "stint1_x_tyre_life",
    "field_stopped_x_stint1",
]

SMOOTH_CATEGORICAL = ("compound", "cell", "circuit_id", "year_cat", "team")
TREE_CATEGORICAL = ("compound", "cell")


def select_training_window(
    X: pd.DataFrame,
    y,
    fit_on: str = "window",
    out_lo: float | None = None,
    out_hi: float | None = None,
    out_w: float = 0.30,
    n_cuts: int = 20,
    extra_weight: float = 0.0,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Select training rows and per-car unit weights (deterministic for 'window').

    When out_lo/out_hi are provided (e.g. [0.15, 0.65] with out_w=0.30), laps inside the
    official cut range [0.30, 0.50] keep full relative weight 1.0 while surrounding boundary
    laps receive downweighted weight out_w. Weights are normalised per driver-race so every
    car contributes total weight 1.0 regardless of how many laps it ran in the window.

    Extra rows (EXTRA_COL == 1, labelled pre-cut laps of cut races) bypass the window. With
    extra_weight > 0 they are appended after the normal rows, each weighted extra_weight / (extra
    rows of that car); with extra_weight = 0 they are dropped. Normal rows never change.
    """
    if extra_weight < 0:
        raise ValueError(f"extra_weight must be >= 0, got {extra_weight!r}")
    if EXTRA_COL in X.columns:
        extra = extra_mask(X)
        y = np.asarray(y, dtype=object)
        win, y_idx, w = select_training_window(
            X.loc[~extra].drop(columns=EXTRA_COL), y[~extra], fit_on, out_lo, out_hi, out_w, n_cuts
        )
        if extra_weight == 0 or not extra.any():
            return win, y_idx, w
        ex = X.loc[extra].assign(**{TARGET: y[extra]})
        n_rows = ex.groupby(DRIVER_KEYS)["lap_number"].transform("size").to_numpy(dtype=float)
        ex_idx = pd.Index(CLASSES).get_indexer(ex[TARGET])
        assert (ex_idx >= 0).all(), "extra rows must have a known target"
        win = pd.concat([win.assign(**{EXTRA_COL: 0}), ex], ignore_index=True)
        return win, np.concatenate([y_idx, ex_idx]), np.concatenate([w, extra_weight / n_rows])

    df = X.assign(**{TARGET: np.asarray(y, dtype=object)})
    if fit_on == "window":
        rp = df["race_progress"].astype(float)
        if out_lo is None or out_hi is None:
            # Core window [0.30, 0.50]: exact match to the Kaggle cut range.
            # Dividing by each car's lap count in the window makes every car-race sum to 1.0
            # (eliminating the Monte Carlo noise of fit_on="cut" while preserving cut priors).
            mask = (rp >= CUT_FRAC_MIN) & (rp <= CUT_FRAC_MAX)
            win = df.loc[mask].reset_index(drop=True)
            counts = win.groupby(DRIVER_KEYS)["lap_number"].transform("count").to_numpy(dtype=float)
            w = 1.0 / counts
        else:
            # Extended weighted window (default [0.15, 0.65], out_w=0.30):
            # Laps inside [0.30, 0.50] get full relative weight 1.0; boundary laps in
            # [out_lo, 0.30) and (0.50, out_hi] get weight out_w. Normalising by car_sum
            # ensures every driver-race still totals 1.0 regardless of race length or retirements.
            mask = (rp >= out_lo) & (rp <= out_hi)
            win = df.loc[mask].reset_index(drop=True)
            rp_w = win["race_progress"].astype(float)
            in_core = ((rp_w >= CUT_FRAC_MIN) & (rp_w <= CUT_FRAC_MAX)).to_numpy(dtype=float)
            raw_w = np.where(in_core > 0.5, 1.0, out_w)
            car_sum = (
                pd.Series(raw_w)
                .groupby([win["race_id"], win["driver_code"]])
                .transform("sum")
                .to_numpy(dtype=float)
            )
            w = raw_w / np.clip(car_sum, 1e-9, None)
    elif fit_on == "cut":
        from src.validation import cut_rows

        win = cut_rows(df, np.random.default_rng(SEED), n_cuts=n_cuts)
        w = np.full(len(win), 1.0 / n_cuts, dtype=float)
    elif fit_on == "all":
        win = df.reset_index(drop=True)
        counts = win.groupby(DRIVER_KEYS)["lap_number"].transform("count").to_numpy(dtype=float)
        w = 1.0 / counts
    else:
        raise ValueError(f"fit_on must be 'window', 'cut', or 'all', got {fit_on!r}")

    # Convert string labels to integer indices in config.CLASSES order (NOT alphabetical!).
    y_idx = pd.Index(CLASSES).get_indexer(win[TARGET].astype(object).to_numpy())
    return win, y_idx, w


def extra_mask(df: pd.DataFrame) -> np.ndarray:
    """Boolean mask of the extra training rows (all False without an EXTRA_COL column)."""
    if EXTRA_COL not in df.columns:
        return np.zeros(len(df), dtype=bool)
    return (df[EXTRA_COL] == 1).to_numpy(dtype=bool)


def inner_splits(groups: np.ndarray, extra: np.ndarray, n_splits: int):
    """GroupKFold (train, validation) positions with validation on normal rows only.

    The folds are those of the normal rows alone; extra rows only join the training side, unless
    their group is held out (e.g. another race at a held-out circuit).
    """
    normal, ex = np.flatnonzero(~extra), np.flatnonzero(extra)
    for tr, va in GroupKFold(n_splits=n_splits).split(normal, groups=groups[normal]):
        keep = ex[~np.isin(groups[ex], groups[normal[va]])]
        yield np.concatenate([normal[tr], keep]), normal[va]


def core_window_mask(df: pd.DataFrame) -> np.ndarray:
    """Boolean mask identifying rows inside the official [CUT_FRAC_MIN, CUT_FRAC_MAX] window."""
    rp = df["race_progress"].astype(float)
    return ((rp >= CUT_FRAC_MIN) & (rp <= CUT_FRAC_MAX)).to_numpy()


def align_proba(clf, X_t) -> np.ndarray:
    """Reorder an estimator's predict_proba output to match config.CLASSES column order."""
    p = clf.predict_proba(X_t)
    out = np.zeros((len(p), len(CLASSES)), dtype=float)
    # Defensive mapping: handles both integer-encoded classes (0..4) and string labels,
    # even if a rare class (e.g. WET_OR_INTER) were ever absent in a small inner fold.
    for j, cls in enumerate(clf.classes_):
        idx = int(cls) if isinstance(cls, (int, np.integer)) else CLASS_TO_IDX[str(cls)]
        out[:, idx] = p[:, j]
    return out


def fit_temp_bias(
    oof_probs: np.ndarray,
    y_idx: np.ndarray,
    weights: np.ndarray,
    reg_bias: float = 0.01,
    eps: float = 1e-6,
    prior_smooth: float = 0.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit post-hoc temperature scaling + L2-regularised class bias strictly on OOF probabilities.

    For tree ensembles where raw votes can hit 0.0 (notably on rare WET_OR_INTER), setting
    prior_smooth > 0 mixes in a small empirical-prior floor before taking logs so rare classes
    do not explode to log(1e-6) = -13.8 during temperature scaling.
    """
    # Normalise sample weights to sum to 1 so the L2 bias penalty (reg_bias=0.01) has a
    # consistent scale regardless of sample size.
    w = weights / weights.sum()
    prior = np.bincount(y_idx, weights=w, minlength=len(CLASSES)).astype(float)
    prior = np.clip(prior, 1e-4, 1.0)
    prior /= prior.sum()

    p = np.asarray(oof_probs, dtype=float)
    if prior_smooth > 0.0:
        # Smooth raw forest probabilities slightly toward empirical class priors before log().
        p = (1.0 - prior_smooth) * p + prior_smooth * prior[None, :]
    L = np.log(np.clip(p, eps, 1.0))
    rows = np.arange(len(y_idx))

    def objective(params: np.ndarray) -> float:
        # Parameterise temp = exp(params[0]) so temperature stays strictly positive;
        # temp > 1 softens overconfident predictions, temp < 1 sharpens underconfident ones.
        temp = np.exp(np.clip(params[0], -2.0, 2.0))
        bias = params[1:]
        lp = log_softmax(L / temp + bias, axis=1)
        # Regularise class biases gently so rare WET_OR_INTER does not overfit inner folds.
        return float(-np.sum(w * lp[rows, y_idx]) + reg_bias * np.sum(bias**2))

    res = minimize(objective, np.zeros(1 + len(CLASSES)), method="BFGS")
    temp = float(np.exp(np.clip(res.x[0], -2.0, 2.0)))
    bias = np.asarray(res.x[1:], dtype=float)
    return temp, bias, prior


def apply_temp_bias(
    probs: np.ndarray,
    temp: float,
    bias: np.ndarray,
    prior: np.ndarray | None = None,
    prior_smooth: float = 0.0,
    eps: float = 1e-7,
) -> np.ndarray:
    """Apply fitted temperature + class-bias calibration (and optional prior smoothing)."""
    p = np.asarray(probs, dtype=float)
    if prior_smooth > 0.0 and prior is not None:
        p = (1.0 - prior_smooth) * p + prior_smooth * prior[None, :]
    return softmax(np.log(np.clip(p, eps, 1.0)) / temp + bias, axis=1)


def _add_regime_interactions(D: pd.DataFrame, X: pd.DataFrame, include_3way: bool) -> None:
    """Add row-local stint-regime interactions (stint 1 vs stint 2+ vs stint 3+) in place.

    In F1, stint 1 and stint 2+ are fundamentally different decision regimes:
    - Stint 1 cars still owe a mandatory pit stop, so field_stopped_share and field_post_*
      indicate *when* they will stop and *which* second compound rivals chose.
    - Stint 2+ cars have usually satisfied the two-compound rule, so eff_stint_to_flag_frac
      and laps_remaining decide between finishing on NONE vs making a second stop (SOFT/MEDIUM).
    """
    sched = X["scheduled_laps"].astype(float).to_numpy()
    rem_frac = X["laps_remaining"].astype(float).to_numpy() / sched
    eff_stint = X["eff_stint"].astype(float).to_numpy()
    stf = X["eff_stint_to_flag_frac"].astype(float).to_numpy()
    etl_frac = X["eff_tyre_life_frac"].astype(float).to_numpy()

    st1 = (eff_stint == 1.0).astype(float)
    st2p = (eff_stint >= 2.0).astype(float)
    st3p = (eff_stint >= 3.0).astype(float)

    # Stint-1 vs stint-2+ core regime slopes (single biggest FE jump in wave ablation: -0.015).
    # Without these, linear models are forced to share one slope across cars that MUST pit
    # (stint 1) and cars deciding whether to nurse tyres to the chequered flag (stint 2+).
    D["stint2_x_stint_to_flag"] = st2p * stf
    D["stint2_x_rem_frac"] = st2p * rem_frac
    D["stint1_x_tyre_life"] = st1 * etl_frac
    D["field_stopped_x_stint1"] = st1 * X["field_stopped_share"].astype(float).to_numpy()
    D["pit_urgency_stint1"] = st1 * X["same_start_stopped_share"].astype(float).to_numpy()

    # On stint 1, high field_post_hard means "pit onto HARD next"; on stint 2+, the car has
    # ALREADY pitted onto HARD, so high field_post_hard means "field is on a 1-stop -> NONE".
    D["st2_x_fp_hard"] = st2p * X["field_post_hard"].astype(float).to_numpy()
    D["st2_x_fp_med"] = st2p * X["field_post_medium"].astype(float).to_numpy()
    D["st2_x_fp_soft"] = st2p * X["field_post_soft"].astype(float).to_numpy()
    D["st2_x_sp_hard"] = st2p * X["same_post_hard"].astype(float).to_numpy()
    D["st2_x_sp_med"] = st2p * X["same_post_medium"].astype(float).to_numpy()
    D["st2_x_sp_soft"] = st2p * X["same_post_soft"].astype(float).to_numpy()

    # Stint 3+ cars are already in a 2-stop or multi-stop race (different remaining-stint math).
    D["is_stint3p"] = st3p
    D["st3_x_stf"] = st3p * stf
    D["st3_x_rem"] = st3p * rem_frac
    D["st3_x_etl"] = st3p * etl_frac

    if include_3way:
        # 3-way (dry compound x stint 2+) slopes for smooth models only: e.g. a stint-2 HARD
        # can reach the flag at stf=0.70 (NONE), whereas a stint-2 SOFT at stf=0.70 must pit.
        # Excluded from tree models (include_3way=False) to keep tree splits parsimonious.
        comp = X["compound"].astype(str).to_numpy()
        midc = X["race_mid_c"].astype(float).to_numpy()
        fph = X["field_post_hard"].astype(float).to_numpy()
        for prefix, c_name in (("S", "SOFT"), ("M", "MEDIUM"), ("H", "HARD")):
            mask = (comp == c_name).astype(float) * st2p
            D[f"{prefix}_st2_x_stf"] = mask * stf
            D[f"{prefix}_st2_x_rem"] = mask * rem_frac
            D[f"{prefix}_st2_x_etl"] = mask * etl_frac
            D[f"{prefix}_st2_x_midc"] = mask * midc
            D[f"{prefix}_st2_x_fph"] = mask * fph


def build_smooth_design(
    X: pd.DataFrame,
    cat_cols: tuple[str, ...] = SMOOTH_CATEGORICAL,
    numeric: list[str] | tuple[str, ...] = SMOOTH_NUMERIC,
    slopes: list[str] | tuple[str, ...] = SMOOTH_SLOPES,
    regime_interactions: bool = True,
) -> pd.DataFrame:
    """Build the full domain-interaction design matrix for smooth models (LogReg, MLP).

    numeric / slopes / regime_interactions default to the current design; LogReg overrides
    them to reproduce the pre-PR #12 design (BASE_NUMERIC, its 7 slopes, no regime block).
    """
    comp = X["compound"].astype(object).fillna("UNKNOWN")
    D = X[list(numeric)].astype(float).copy()
    if regime_interactions:
        _add_regime_interactions(D, X, include_3way=True)

    # Dry-compound-specific linear slopes (e.g. tyre_life_vs_same_start_pit and used_* have
    # completely different meanings depending on whether the car is currently on S, M, or H).
    # Values are read from X so a slope feature need not be in the numeric block.
    for c in DRY:
        mask = (comp == c).to_numpy()
        for f in slopes:
            D[f"{c}_x_{f}"] = mask * X[f].astype(float).fillna(0.0).to_numpy()

    # Pit-lap interactions distinguish early vs late current-lap stops (remember official_stop
    # on lap L does not count as the target stop, so lap L shifts the car onto fresh tyres).
    pitted = D["pitted_this_lap"].fillna(0.0).to_numpy()
    D["pitted_x_progress"] = pitted * D["race_progress"].fillna(0.0).to_numpy()
    D["pitted_x_stint1"] = pitted * (X["stint"] == 1).fillna(False).to_numpy(dtype=float)

    # Discrete categorical indicators (L2-shrunk smoothly in LogReg/MLP; subset via cat_cols).
    eff_stint_str = X["eff_stint"].clip(upper=3).fillna(-1).astype(int).astype(str)
    if "compound" in cat_cols:
        D["compound"] = comp.astype(str)
    if "cell" in cat_cols:
        D["cell"] = comp.astype(str) + "|" + eff_stint_str
    if "circuit_id" in cat_cols:
        D["circuit_id"] = X["circuit_id"].astype(object).fillna("UNKNOWN").astype(str)
    if "year_cat" in cat_cols:
        D["year_cat"] = X["year"].astype(str)
    if "team" in cat_cols:
        D["team"] = X["team"].astype(object).fillna("UNKNOWN").astype(str)
    return D


def build_tree_design(
    X: pd.DataFrame,
    cat_cols: tuple[str, ...] = TREE_CATEGORICAL,
) -> pd.DataFrame:
    """Build the clean, anti-memorisation design matrix for tree models (RF, CatBoost).

    Excludes circuit-geometry proxies and high-cardinality IDs (circuit_id, year_cat, team)
    while providing core stint-regime and compound-slope interactions that shallow trees
    otherwise struggle to approximate cleanly on ~76 training races.
    """
    comp = X["compound"].astype(object).fillna("UNKNOWN")
    D = X[TREE_NUMERIC].astype(float).copy()
    _add_regime_interactions(D, X, include_3way=False)

    # Pre-computed compound slopes help shallow trees (depth 2-4) capture diagonal boundaries
    # like compound x eff_stint_to_flag_frac without wasting split depth.
    for c in DRY:
        mask = (comp == c).to_numpy()
        for f in TREE_SLOPES:
            D[f"{c}_x_{f}"] = mask * D[f].fillna(0.0).to_numpy()

    pitted = D["pitted_this_lap"].fillna(0.0).to_numpy()
    D["pitted_x_progress"] = pitted * D["race_progress"].fillna(0.0).to_numpy()
    D["pitted_x_stint1"] = pitted * (X["stint"] == 1).fillna(False).to_numpy(dtype=float)

    # Only keep low-cardinality strategy cells (compound and compound|stint); dropping
    # circuit_id, year_cat, and team cut tree CV log loss by ~0.025-0.030 by stopping memorisation.
    eff_stint_str = X["eff_stint"].clip(upper=3).fillna(-1).astype(int).astype(str)
    if "compound" in cat_cols:
        D["compound"] = comp.astype(str)
    if "cell" in cat_cols:
        D["cell"] = comp.astype(str) + "|" + eff_stint_str
    return D


def build_smooth_preprocessor(
    columns: list[str],
    cat_cols: tuple[str, ...] = SMOOTH_CATEGORICAL,
    spline_cols: list[str] | tuple[str, ...] = SMOOTH_SPLINES,
    n_knots: int = 5,
    categories: list | str = "auto",
) -> ColumnTransformer:
    """Median-impute + standardise numerics, one-hot encode categoricals, add B-splines.

    categories: one-hot levels per categorical column ("auto" = those of the fitted rows).
    """
    cat_list = [c for c in cat_cols if c in columns]
    num_cols = [c for c in columns if c not in cat_list]
    spl_cols = [c for c in spline_cols if c in num_cols]
    # Never add a missingness indicator flag: *_Lplus14 NaNs occur only in the last 14 laps
    # of complete training races and would leak "end of race" if flagged.
    transformers = [
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
    ]
    if cat_list:
        ohe = OneHotEncoder(categories=categories, handle_unknown="ignore")
        transformers.append(("cat", ohe, cat_list))
    if n_knots >= 2 and spl_cols:
        # Quadratic B-splines (degree=2, 5 knots) capture nonlinear cliffs (e.g. stint-to-flag
        # threshold for NONE vs 2-stop, or pit-window cliff at tyre_life_vs_same_start_pit = 0).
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
    return ColumnTransformer(transformers)


def fit_smooth_preprocessor(
    D: pd.DataFrame,
    extra: np.ndarray,
    cat_cols: tuple[str, ...] = SMOOTH_CATEGORICAL,
    spline_cols: list[str] | tuple[str, ...] = SMOOTH_SPLINES,
    n_knots: int = 5,
) -> ColumnTransformer:
    """Fit the smooth preprocessor on the normal rows of D.

    Medians, scales and spline knots are unweighted, so early extra laps would otherwise move them
    even at a tiny extra_weight. Only the one-hot levels also include the extra rows (a circuit
    may occur in extra rows only).
    """
    cats: list | str = "auto"
    if extra.any():
        cats = [np.unique(D[c].to_numpy(dtype=object)) for c in cat_cols if c in D.columns]
    ct = build_smooth_preprocessor(
        list(D.columns), cat_cols=cat_cols, spline_cols=spline_cols, n_knots=n_knots, categories=cats
    )
    return ct.fit(D.loc[~extra])


def build_tree_preprocessor(
    columns: list[str],
    cat_cols: tuple[str, ...] = TREE_CATEGORICAL,
    impute_numeric: bool = False,
) -> ColumnTransformer:
    """One-hot encode low-cardinality strategy categories; optionally median-impute numerics."""
    cat_list = [c for c in cat_cols if c in columns]
    num_cols = [c for c in columns if c not in cat_list]
    # CatBoost/XGBoost handle NaNs natively (impute_numeric=False preserves informative NaNs
    # such as same_start_median_pit_frac before the first pit stop); sklearn RF requires imputation.
    num_step = SimpleImputer(strategy="median") if impute_numeric else "passthrough"
    transformers = [("num", num_step, num_cols)]
    if cat_list:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_list)
        )
    return ColumnTransformer(transformers)
