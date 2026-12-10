"""Two-window residual-boosted CatBoost on top of inner-OOF LogReg logits.

Why residual boosting instead of standalone trees?
- Standalone GBDTs struggle (~1.02 log loss) on ~76 training races because axis-aligned splits
  approximate smooth physics (race progress, tyre life, stint-to-flag) coarsely and easily
  memorise individual race fingerprints.
- Starting CatBoost's symmetric (oblivious) trees from strictly inner-OOF LogReg logits lets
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
    apply_temp_bias,
    build_tree_design,
    build_tree_preprocessor,
    core_window_mask,
)
from src.models.logreg import LogReg


class ResidualCatBoost(ClassifierMixin, BaseEstimator):
    """Oblivious-tree CatBoost boosting strictly on top of inner-OOF LogReg logits.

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
        using the wide-window Stage-1 OOF logits as baseline.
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
        win = lr_backbone.oof_win_
        y_idx = lr_backbone.oof_y_idx_
        w = lr_backbone.oof_weights_

        # Stage-1 baseline logits come STRICTLY from inner-GroupKFold OOF predictions so Stage-2
        # trees see realistic out-of-sample residuals rather than over-optimistic training errors.
        base_p = apply_temp_bias(
            lr_backbone.oof_probs_, lr_backbone.temperature_, lr_backbone.class_bias_
        )
        base_margin = np.log(np.clip(base_p, 1e-6, 1.0))

        # Optionally restrict Stage-2 residual fitting to the exact official [0.30, 0.50] window
        # (recomputing per-car unit weights so every car in the core window counts equally).
        if self.res_core_only:
            c_mask = core_window_mask(win)
            win = win.loc[c_mask].reset_index(drop=True)
            y_idx = y_idx[c_mask]
            base_margin = base_margin[c_mask]
            counts = win.groupby(DRIVER_KEYS)["lap_number"].transform("count").to_numpy(dtype=float)
            w = 1.0 / counts

        # Rescale weights so mean weight = 1.0 (keeps l2_leaf_reg scale invariant to lap counts).
        w_scaled = w * (len(w) / w.sum())
        groups = win["race_id"].to_numpy()
        D_tr = build_tree_design(win, cat_cols=TREE_CATEGORICAL)

        # Train 5 race-bagged residual CatBoost models (each leaves 20% of training races out),
        # averaging their predictions at inference time to cut race-level variance.
        n_splits = min(self.cal_folds, pd.Series(groups).nunique())
        gkf = GroupKFold(n_splits=n_splits)
        self.res_models_ = []

        for k, (tr_i, _) in enumerate(gkf.split(D_tr, y_idx, groups=groups)):
            ct = build_tree_preprocessor(
                list(D_tr.columns), cat_cols=TREE_CATEGORICAL, impute_numeric=False
            )
            X_tr = ct.fit_transform(D_tr.iloc[tr_i])
            pool_tr = Pool(X_tr, y_idx[tr_i], weight=w_scaled[tr_i], baseline=base_margin[tr_i])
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
        base_p = self.lr_.predict_proba(X)
        base_margin = np.log(np.clip(base_p, 1e-6, 1.0))
        D = build_tree_design(X, cat_cols=TREE_CATEGORICAL)
        preds = []
        for ct, cb in self.res_models_:
            pool = Pool(ct.transform(D), baseline=base_margin)
            preds.append(align_proba(cb, pool))
        return np.mean(preds, axis=0)
