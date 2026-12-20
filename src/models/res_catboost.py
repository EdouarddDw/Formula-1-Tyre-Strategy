"""Two-window residual-boosted CatBoost on race-cross-fitted LogReg logits.

Why residual boosting instead of standalone trees?
- Standalone GBDTs struggle (~1.02 log loss) on ~76 training races because axis-aligned splits
  approximate smooth physics (race progress, tyre life, stint-to-flag) coarsely and easily
  memorise individual race fingerprints.
- Starting CatBoost's symmetric (oblivious) trees from race-cross-fitted LogReg logits lets
  LogReg handle the smooth linear/spline backbone and circuit priors, while Stage-2 CatBoost
  spends its heavily regularised depth-4 trees purely on nonlinear residual interactions
  (notably wet-weather cliffs and compound-stint edges).
- Stage 1 trains LogReg on the wide [0.15, 0.65] window (rich rain transitions & smooth edge
  splines). Stage 2 fits 5 race-bagged CatBoost models strictly on the official [0.30, 0.50]
  core cut window so residual adjustments align with exact test-cut class priors.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import GroupKFold

from src.config import CLASSES, DRIVER_KEYS, SEED
from src.models.common import (
    SMOOTH_CATEGORICAL,
    TREE_CATEGORICAL,
    align_proba,
    build_smooth_design,
    build_tree_design,
    build_tree_preprocessor,
    core_window_mask,
)
from src.models.logreg import LogReg


class ResidualCatBoost(ClassifierMixin, BaseEstimator):
    """Oblivious-tree CatBoost boosting on race-cross-fitted LogReg logits.

    Parameters
    ----------
    lr_C : float, default=0.035
        Inverse L2 penalty for the Stage-1 LogReg backbone.
    out_lo, out_hi, out_w : float, default=(0.15, 0.65, 0.30)
        Extended weighted training window for Stage-1 LogReg.
    lr_cat_cols : tuple of str, default=SMOOTH_CATEGORICAL
        Categoricals passed to Stage-1 LogReg.
    depth : int, default=4
        Symmetric tree depth for Stage-2 CatBoost residual trees.
    iterations : int, default=220
        Number of boosting iterations per race-bagged Stage-2 model.
    learning_rate : float, default=0.025
        Shrinkage step size for Stage-2 residual updates.
    l2_leaf_reg : float, default=70.0
        Strong L2 leaf regularisation (keeps residual updates conservative under regime shift).
    random_strength : float, default=3.0
        Split-score randomisation to discourage memorising race-level constants.
    rsm : float, default=0.45
        Random subspace (feature subsampling) fraction per split level.
    subsample : float, default=0.75
        Bernoulli row subsampling fraction per iteration.
    cal_folds : int, default=5
        Number of inner race-grouped folds used both for Stage-1 OOF logits and Stage-2 bagging.
    res_core_only : bool, default=True
        If True, Stage-2 residual trees train strictly on the official [0.30, 0.50] window
        using the wide-window Stage-1 cross-fitted logits as baseline.
    """

    def __init__(
        self,
        lr_C: float = 0.035,
        out_lo: float | None = 0.15,
        out_hi: float | None = 0.65,
        out_w: float = 0.30,
        lr_cat_cols: tuple[str, ...] = SMOOTH_CATEGORICAL,
        depth: int = 4,
        iterations: int = 220,
        learning_rate: float = 0.025,
        l2_leaf_reg: float = 70.0,
        random_strength: float = 3.0,
        rsm: float = 0.45,
        subsample: float = 0.75,
        cal_folds: int = 5,
        res_core_only: bool = True,
    ):
        self.lr_C = lr_C
        self.out_lo = out_lo
        self.out_hi = out_hi
        self.out_w = out_w
        self.lr_cat_cols = lr_cat_cols
        self.depth = depth
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.l2_leaf_reg = l2_leaf_reg
        self.random_strength = random_strength
        self.rsm = rsm
        self.subsample = subsample
        self.cal_folds = cal_folds
        self.res_core_only = res_core_only

    def fit_with_backbone(self, lr_backbone: LogReg):
        """Fit Stage-2 residual CatBoost trees reusing an already-fitted Stage-1 LogReg.

        Used by BlendEnsemble to avoid fitting the identical deterministic LogReg twice.
        """
        self.classes_ = np.array(CLASSES)
        self.lr_ = lr_backbone
        # The backbone's stored OOF predictions may use other CatBoost bags' races for fitting.
        # Rebuild baselines below so each bag and each predicted race are both held out.
        full_win = lr_backbone.oof_win_.reset_index(drop=True)
        full_y_idx = lr_backbone.oof_y_idx_
        full_weights = lr_backbone.oof_weights_
        full_groups = full_win["race_id"].to_numpy()
        D_lr = build_smooth_design(full_win, cat_cols=tuple(lr_backbone.cat_cols))

        # 2. Two-window strategy (res_core_only=True):
        # Stage-1 LogReg saw the wide [0.15, 0.65] window (capturing rain transitions & smooth
        # boundary splines), while Stage-2 residual trees train strictly on the official
        # [0.30, 0.50] cut window. Training Stage-2 on [0.15, 0.65] caused trees to drift SOFT
        # and NONE class priors away from the official cut window; restricting Stage-2 to the
        # core window improved CV by ~0.005 while keeping WET_OR_INTER log loss around ~1.13.
        stage2_mask = (
            core_window_mask(full_win)
            if self.res_core_only
            else np.ones(len(full_win), dtype=bool)
        )
        win = full_win.loc[stage2_mask].reset_index(drop=True)
        y_idx = full_y_idx[stage2_mask]
        w = full_weights[stage2_mask]
        if self.res_core_only:
            counts = win.groupby(DRIVER_KEYS)["lap_number"].transform("count").to_numpy(dtype=float)
            w = 1.0 / counts

        # Rescale weights so mean weight = 1.0 (keeps l2_leaf_reg=70 invariant to window size).
        w_scaled = w * (len(w) / w.sum())
        groups = win["race_id"].to_numpy()

        # Use the anti-memorisation tree feature set (no circuit_id/team/year or static geometry)
        # so residual trees only fire on generalisable physics (wet cliffs, compound/stint edges).
        D_tr = build_tree_design(win, cat_cols=TREE_CATEGORICAL)

        # 3. Train 5 race-bagged Stage-2 CatBoost models (each leaves 20% of training races out).
        # Why symmetric (oblivious) CatBoost trees with strong l2_leaf_reg=70 instead of standard
        # GBDTs? Every split at a given depth shares the same feature/threshold, which resists
        # small-N race memorisation AND does not hard-block small WET_OR_INTER leaves (~55 cars)
        # the way high min_child_weight / min_child_samples thresholds did in XGBoost/LightGBM.
        # Higher l2_leaf_reg=70 (vs 40) proved better calibrated on unseen multi-seed and future splits.
        n_splits = min(self.cal_folds, pd.Series(groups).nunique())
        gkf = GroupKFold(n_splits=n_splits)
        self.res_models_ = []

        for k, (tr_i, _) in enumerate(gkf.split(D_tr, y_idx, groups=groups)):
            # Refit the LR baseline using only this CatBoost bag's races, then cross-fit it
            # by race within that subset. Neither the row's label nor the bag's held-out race
            # labels can affect its training baseline margin.
            bag_races = np.unique(groups[tr_i])
            bag_mask = np.isin(full_groups, bag_races)
            bag_win = full_win.loc[bag_mask].reset_index(drop=True)
            bag_D = D_lr.loc[bag_mask].reset_index(drop=True)
            bag_y_idx = full_y_idx[bag_mask]
            bag_weights = full_weights[bag_mask]
            bag_groups = full_groups[bag_mask]
            bag_splits = min(self.cal_folds, pd.Series(bag_groups).nunique())
            # Use raw OOF probabilities: the backbone's temperature/bias calibration was
            # estimated using labels across all races, including this bag's held-out races.
            bag_oof_p = lr_backbone._cross_fitted_probs(
                bag_D, bag_y_idx, bag_weights, bag_groups, bag_splits
            )
            bag_stage2_mask = stage2_mask[bag_mask]
            bag_core = bag_win.loc[bag_stage2_mask].reset_index(drop=True)
            # Ensure each baseline row still matches the CatBoost design/target row order.
            expected_rows = win.iloc[tr_i][["race_id", "driver_code", "lap_number"]].reset_index(
                drop=True
            )
            actual_rows = bag_core[["race_id", "driver_code", "lap_number"]]
            if not actual_rows.equals(expected_rows):
                raise RuntimeError("CatBoost bag rows do not align with cross-fitted LR baselines")
            base_margin = np.log(np.clip(bag_oof_p[bag_stage2_mask], 1e-6, 1.0))

            # OHE low-cardinality compound/cell gives faster, lower-variance splits than online CTR.
            ct = build_tree_preprocessor(
                list(D_tr.columns), cat_cols=TREE_CATEGORICAL, impute_numeric=False
            )
            X_tr = ct.fit_transform(D_tr.iloc[tr_i])
            pool_tr = Pool(X_tr, y_idx[tr_i], weight=w_scaled[tr_i], baseline=base_margin)
            cb = CatBoostClassifier(
                loss_function="MultiClass",
                iterations=self.iterations,
                learning_rate=self.learning_rate,
                depth=self.depth,
                l2_leaf_reg=self.l2_leaf_reg,
                random_strength=self.random_strength,
                rsm=self.rsm,
                bootstrap_type="Bernoulli",
                subsample=self.subsample,
                random_seed=SEED + 89 * k,
                thread_count=-1,
                allow_writing_files=False,  # Never write catboost_info/ logs into the repo
                verbose=False,
            )
            cb.fit(pool_tr)
            self.res_models_.append((ct, cb))
        return self

    def fit(self, X: pd.DataFrame, y):
        """Fit on laps X (all columns) with next_compound labels y (no NA); returns self."""
        # Standalone entry point: fit Stage-1 wide LogReg first, then Stage-2 residual trees.
        lr = LogReg(
            C=self.lr_C,
            out_lo=self.out_lo,
            out_hi=self.out_hi,
            out_w=self.out_w,
            cat_cols=self.lr_cat_cols,
            calibrate=True,
            cal_folds=self.cal_folds,
        ).fit(X, y)
        return self.fit_with_backbone(lr)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Class probabilities, shape (len(X), 5), columns in config.CLASSES order."""
        # At inference time, Stage-1 full-fold LogReg provides the raw baseline logits,
        # and each of the 5 race-bagged CatBoost models adds its nonlinear residual delta.
        # Match the raw-probability convention used for CatBoost's cross-fitted training baselines.
        base_p = self.lr_.predict_proba_uncalibrated(X)
        base_margin = np.log(np.clip(base_p, 1e-6, 1.0))
        D = build_tree_design(X, cat_cols=TREE_CATEGORICAL)
        preds = []
        for ct, cb in self.res_models_:
            pool = Pool(ct.transform(D), baseline=base_margin)
            preds.append(align_proba(cb, pool))
        return np.mean(preds, axis=0)
