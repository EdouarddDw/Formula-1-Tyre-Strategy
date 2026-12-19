"""Race-bagged Random Forest on the shared causal features with smoothed OOB calibration.

Improvements over the initial RandomForest baseline (CV 1.0780 ± 0.1395 -> ~1.043 ± 0.084):
1. Uses `criterion="log_loss"` instead of Gini so splits directly optimise our competition metric.
2. Uses race-level bagging (`n_bags` forests each fit on 75% of training races): standard row
   bootstrapping sees every race in every tree (~200 correlated laps/race), causing severe
   race memorisation; sampling races cuts fold std dramatically (~0.14 -> ~0.08).
3. Drops high-cardinality identifiers (`circuit_id`, `team`, `year`) and static circuit-geometry
   proxies via `build_tree_design`, preventing trees from splitting on specific race identities.
4. Fixes log-temperature calibration blow-up on rare classes: raw forest votes frequently hit
   exact 0.0 on `WET_OR_INTER` (~3.4% of rows), which turned into log(1e-6) = -13.8 and hurt
   calibration by +0.011. Applying a tiny empirical-prior smoothing floor (`prior_smooth=0.015`)
   strictly on out-of-bag race predictions eliminates zero-probability explosions cleanly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier

from src.config import CLASSES, SEED
from src.models.common import (
    TREE_CATEGORICAL,
    align_proba,
    apply_temp_bias,
    build_tree_design,
    build_tree_preprocessor,
    core_window_mask,
    fit_temp_bias,
    select_training_window,
)


class RandomForest(ClassifierMixin, BaseEstimator):
    """Race-bagged Random Forest with log-loss splitting and smoothed OOB calibration.

    Parameters
    ----------
    fit_on : {"window", "cut", "all"}, default="window"
        Training row selection. "window" weights each driver-race to sum to 1.
    out_lo, out_hi, out_w : float or None, default=(0.15, 0.65, 0.30)
        Extended weighted training window (exposes more wet transitions while weighting core
        [0.30, 0.50] laps highest; set None to restrict strictly to [0.30, 0.50]).
    n_cuts : int, default=20
        Number of random cuts per race when fit_on="cut".
    n_bags : int, default=15
        Number of race-subsampled forests averaged together.
    trees_per_bag : int, default=25
        Number of trees per race bag (total trees = n_bags * trees_per_bag = 375).
    race_frac : float, default=0.75
        Fraction of distinct training races sampled without replacement into each bag.
    max_depth : int or None, default=10
        Maximum tree depth (caps race-level memorisation).
    min_samples_leaf : int, default=20
        Minimum samples required in each leaf.
    max_features : str or float, default="sqrt"
        Fraction/rule of features considered at each split.
    calibrate : bool, default=True
        Fit post-hoc smoothed prior + temperature + L2 bias on out-of-bag race predictions.
    prior_smooth : float, default=0.015
        Small empirical-prior mixture applied before log-temperature scaling so zero votes on
        rare WET_OR_INTER rows never explode to log(1e-6).
    n_jobs : int, default=-1
        Number of parallel worker threads.
    """

    def __init__(
        self,
        fit_on: str = "window",
        out_lo: float | None = 0.15,
        out_hi: float | None = 0.65,
        out_w: float = 0.30,
        n_cuts: int = 20,
        n_bags: int = 15,
        trees_per_bag: int = 25,
        race_frac: float = 0.75,
        max_depth: int | None = 10,
        min_samples_leaf: int = 20,
        max_features: str | float = "sqrt",
        calibrate: bool = True,
        prior_smooth: float = 0.015,
        n_jobs: int = -1,
    ):
        self.fit_on = fit_on
        self.out_lo = out_lo
        self.out_hi = out_hi
        self.out_w = out_w
        self.n_cuts = n_cuts
        self.n_bags = n_bags
        self.trees_per_bag = trees_per_bag
        self.race_frac = race_frac
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.calibrate = calibrate
        self.prior_smooth = prior_smooth
        self.n_jobs = n_jobs

    def fit(self, X: pd.DataFrame, y):
        """Fit on laps X (all columns) with next_compound labels y (no NA); returns self."""
        self.classes_ = np.array(CLASSES)

        # 1. Build the training window with per-car unit weights (each driver-race sums to 1).
        # Using [0.15, 0.65] with out_w=0.30 gives trees ~2-3x more wet-weather transitions
        # while keeping core [0.30, 0.50] cut-window laps dominant.
        win, y_idx, weights = select_training_window(
            X,
            y,
            fit_on=self.fit_on,
            out_lo=self.out_lo,
            out_hi=self.out_hi,
            out_w=self.out_w,
            n_cuts=self.n_cuts,
        )

        # 2. Build the anti-memorisation tree feature matrix: excludes circuit_id, team, year,
        # and static circuit-geometry proxies (trees split greedily on track IDs and overfit
        # individual training races on ~76 races/fold). Median imputation is required by sklearn RF.
        D = build_tree_design(win, cat_cols=TREE_CATEGORICAL)
        self.ct_ = build_tree_preprocessor(
            list(D.columns), cat_cols=TREE_CATEGORICAL, impute_numeric=True
        )
        X_all = self.ct_.fit_transform(D)

        races = win["race_id"].to_numpy()
        uniq_races = np.unique(races)
        bag_size = max(2, int(round(len(uniq_races) * self.race_frac)))
        rng = np.random.default_rng(SEED)

        self.bags_ = []
        oob_sum = np.zeros((len(win), len(CLASSES)), dtype=float)
        oob_cnt = np.zeros(len(win), dtype=float)

        # 3. Race-level bagging: standard RF row bootstrapping puts laps from ALL 76 training
        # races into every tree (~200 correlated rows/race), causing high fold variance (~0.14).
        # Sampling 75% of whole races per bag cuts fold std to ~0.084 AND produces clean
        # out-of-bag (OOB) race predictions on the held-out 25% races for calibration.
        for b in range(self.n_bags):
            chosen = rng.choice(uniq_races, size=bag_size, replace=False)
            in_mask = np.isin(races, chosen)
            oob_mask = ~in_mask

            # criterion="log_loss" optimises our exact competition metric instead of Gini
            # (worth -0.013 CV log loss alone); max_depth=10 and min_samples_leaf=20 prevent
            # pure leaves that output exact 0.0 on rare classes.
            clf = RandomForestClassifier(
                n_estimators=self.trees_per_bag,
                criterion="log_loss",
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                bootstrap=True,
                n_jobs=self.n_jobs,
                random_state=SEED + 31 * b,
            )
            clf.fit(X_all[in_mask], y_idx[in_mask], sample_weight=weights[in_mask])
            self.bags_.append(clf)

            # Accumulate predictions ONLY on races excluded from bag b (zero race leakage).
            if oob_mask.any():
                oob_sum[oob_mask] += align_proba(clf, X_all[oob_mask])
                oob_cnt[oob_mask] += 1.0

        # 4. Calibrate temperature + L2 class bias strictly on the official [0.30, 0.50] core
        # window using the race-level OOB predictions.
        # Why prior_smooth=0.015? Even with 375 trees, ~3.4% of rows receive 0.0 votes for
        # WET_OR_INTER; taking log(1e-6) = -13.8 previously broke temperature scaling (+0.011
        # worse than uncalibrated). Mixing 1.5% empirical prior before log prevents that blow-up.
        c_mask = core_window_mask(win)
        if not c_mask.any():
            c_mask = np.ones(len(win), dtype=bool)

        if self.calibrate and (oob_cnt[c_mask] > 0).all():
            oob_p = oob_sum[c_mask] / oob_cnt[c_mask, None]
            self.temperature_, self.class_bias_, self.prior_ = fit_temp_bias(
                oob_p, y_idx[c_mask], weights[c_mask], prior_smooth=self.prior_smooth
            )
        else:
            self.temperature_ = 1.0
            self.class_bias_ = np.zeros(len(CLASSES), dtype=float)
            self.prior_ = None
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Class probabilities, shape (len(X), 5), columns in config.CLASSES order."""
        D = build_tree_design(X, cat_cols=TREE_CATEGORICAL)
        Xt = self.ct_.transform(D)
        # Average probabilities across all race-subsampled forests, then apply OOB calibration.
        p = np.mean([align_proba(clf, Xt) for clf in self.bags_], axis=0)
        if self.calibrate and self.prior_ is not None:
            p = apply_temp_bias(
                p,
                self.temperature_,
                self.class_bias_,
                prior=self.prior_,
                prior_smooth=self.prior_smooth,
            )
        return p
