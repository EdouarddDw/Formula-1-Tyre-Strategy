"""Race-bagged regularised neural network (MLP) on the shared causal smooth feature space.

Key design choices for small-N (~76 training races/fold) tabular multiclass log loss:
- Uses the exact same standardised domain-interaction + B-spline design matrix as LogReg so
  the hidden layer focuses on smooth higher-order nonlinearities (especially SOFT sprint rules,
  where MLP consistently outperforms LogReg by ~0.03-0.04 log loss).
- Passes true car-level sample weights (sum = number of cars, NOT multiplied by lap count) to
  full-batch L-BFGS so sklearn's L2 term `0.5 * alpha * ||W||^2 / sum(w)` scales identically to
  `1 / C` in LogisticRegression and avoids stochastic minibatch weight distortion.
- Trains a 5-fold race-grouped ensemble (each fold leaves 20% of races out) x `n_seeds` random
  initialisations, averaging all models at inference time while calibrating temperature + bias
  strictly on their out-of-fold predictions inside [CUT_FRAC_MIN, CUT_FRAC_MAX].

The final submission uses feature_set="base", i.e. the old LogReg design without circuit / team /
season columns (weight 0.2 in scripts/make_final.py; race CV 1.0380, circuit CV 1.0648).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

from src.config import CLASSES, SEED
from src.models.common import (
    BASE_NUMERIC,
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
from src.models.logreg import IDENTITY_CATEGORICAL, OLD_SLOPES, OLD_SPLINES


class BaggedMLP(ClassifierMixin, BaseEstimator):
    """Race-bagged, L2-regularised single-hidden-layer MLP with honest inner-CV calibration.

    Parameters
    ----------
    hidden_layer_sizes : tuple of int, default=(48,)
        Hidden layer widths. One compact smooth layer outperforms deeper networks on 95 races.
    activation : {"tanh", "relu", "logistic"}, default="tanh"
        Smooth activation function for hidden units.
    alpha : float, default=45.0
        Strong L2 weight decay calibrated to car-level unit weights (analogous to 1 / C).
    max_iter : int, default=180
        Maximum L-BFGS optimisation iterations per bag member.
    n_seeds : int, default=2
        Number of random weight initialisations trained per inner race fold (total = cal_folds * n_seeds).
    n_knots : int, default=5
        Number of B-spline knots for nonlinear inputs (set < 2 to disable splines).
    out_lo, out_hi, out_w : float or None, default=(None, None, 0.30)
        Optional wider weighted training window; default None uses official [0.30, 0.50] window
        for sharpest SOFT probabilities and complementary diversity against wide-window LogReg.
    calibrate : bool, default=True
        Fit post-hoc temperature + L2 class-bias calibration on inner-fold OOF probabilities.
    cal_folds : int, default=5
        Number of inner race-grouped folds used both for race-bagging and OOF calibration.
    cat_cols : tuple of str, default=SMOOTH_CATEGORICAL
        Categorical columns one-hot encoded into the input vector.
    feature_set : {"full", "base"}, default="full"
        "full" = the current SMOOTH_* design. "base" = the numeric design of
        LogReg(feature_set="base", design="old") (BASE_NUMERIC, OLD_SLOPES, OLD_SPLINES, pitted_x_*,
        no regime block). Unlike that LogReg, circuit_id / year_cat / team are also dropped.
    extra_weight : float, default=0.0
        Total training weight per car of the extra rows (EXTRA_COL == 1, see
        select_training_window); 0 = ignored. Never used for calibration.
    """

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (48,),
        activation: str = "tanh",
        alpha: float = 45.0,
        max_iter: int = 180,
        n_seeds: int = 2,
        n_knots: int = 5,
        out_lo: float | None = None,
        out_hi: float | None = None,
        out_w: float = 0.30,
        calibrate: bool = True,
        cal_folds: int = 5,
        cat_cols: tuple[str, ...] = SMOOTH_CATEGORICAL,
        feature_set: str = "full",
        extra_weight: float = 0.0,
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.alpha = alpha
        self.max_iter = max_iter
        self.n_seeds = n_seeds
        self.n_knots = n_knots
        self.out_lo = out_lo
        self.out_hi = out_hi
        self.out_w = out_w
        self.calibrate = calibrate
        self.cal_folds = cal_folds
        self.cat_cols = cat_cols
        self.feature_set = feature_set
        self.extra_weight = extra_weight

    def _cat_cols(self) -> tuple[str, ...]:
        if self.feature_set == "base":
            return tuple(c for c in self.cat_cols if c not in IDENTITY_CATEGORICAL)
        return tuple(self.cat_cols)

    def _design(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.feature_set not in ("full", "base"):
            raise ValueError(f"feature_set must be 'full' or 'base', got {self.feature_set!r}")
        base = self.feature_set == "base"
        return build_smooth_design(
            X,
            cat_cols=self._cat_cols(),
            numeric=BASE_NUMERIC if base else SMOOTH_NUMERIC,
            slopes=OLD_SLOPES if base else SMOOTH_SLOPES,
            regime_interactions=not base,
        )

    def _fit_one(self, X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, seed: int):
        """Fit one network (one seed) on preprocessed inputs."""
        # Why full-batch L-BFGS instead of Adam + early_stopping=True?
        # 1) sklearn's early_stopping=True uses a random row split, which leaks correlated laps
        #    of the same car/race between train and validation.
        # 2) sklearn divides the L2 term `0.5 * alpha * ||W||^2` by `sample_weight.sum()`. With
        #    full-batch L-BFGS and true car-level weights (sum = n_cars), alpha=45 matches the
        #    exact 1/C regularisation scale of LogisticRegression without minibatch distortion.
        # 3) A single smooth hidden layer (48,) beat deeper 2-layer MLPs (0.968 vs 0.988) on ~76 races.
        mlp = MLPClassifier(
            hidden_layer_sizes=tuple(self.hidden_layer_sizes),
            activation=self.activation,
            solver="lbfgs",
            alpha=self.alpha,
            max_iter=self.max_iter,
            random_state=seed,
        )
        # Keep true car-level weights (sum = n_cars) so L2 alpha matches LogisticRegression(C=1/alpha).
        # max_iter acts as intentional early-stopping regularisation for L-BFGS on ~76 races,
        # so we silence sklearn's expected ConvergenceWarning locally to keep CLI output clean.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            mlp.fit(X_tr, y_tr, sample_weight=w_tr)
        return mlp

    def fit(self, X: pd.DataFrame, y):
        """Fit on laps X (all columns) with next_compound labels y (no NA); returns self."""
        self.classes_ = np.array(CLASSES)

        # 1. Select the official [0.30, 0.50] cut window by default: this gave BaggedMLP its
        # sharpest SOFT log loss (~1.54 vs ~1.58-1.60 for wide-window LogReg), maximising
        # class-level complementarity inside BlendEnsemble.
        win, y_idx, weights = select_training_window(
            X, y, fit_on="window", out_lo=self.out_lo, out_hi=self.out_hi, out_w=self.out_w,
            extra_weight=self.extra_weight,
        )
        extra = extra_mask(win)
        D = self._design(win)
        groups = win["race_id"].to_numpy()

        n_splits = min(self.cal_folds, pd.Series(groups[~extra]).nunique())
        oof_p = np.zeros((len(win), len(CLASSES)), dtype=float)
        self.bag_models_ = []

        # 2. Race-grouped bagging + inner-OOF calibration in one pass:
        # Each inner fold trains n_seeds random initialisations on 80% of races and predicts on
        # the held-out 20% races. Keeping all (cal_folds * n_seeds = 10) models averages out both
        # weight-init randomness and single-race variance at zero extra training cost.
        for k, (tr_i, va_i) in enumerate(inner_splits(groups, extra, n_splits)):
            ct = fit_smooth_preprocessor(
                D.iloc[tr_i],
                extra[tr_i],
                cat_cols=self._cat_cols(),
                spline_cols=OLD_SPLINES if self.feature_set == "base" else SMOOTH_SPLINES,
                n_knots=self.n_knots,
            )
            X_tr = ct.transform(D.iloc[tr_i])
            X_va = ct.transform(D.iloc[va_i])
            # Convert sparse one-hot blocks to dense float arrays once per fold for fast L-BFGS.
            if hasattr(X_tr, "toarray"):
                X_tr = X_tr.toarray()
                X_va = X_va.toarray()

            fold_preds = []
            for s in range(self.n_seeds):
                mlp = self._fit_one(X_tr, y_idx[tr_i], weights[tr_i], SEED + 100 * k + s)
                fold_preds.append(align_proba(mlp, X_va))
                self.bag_models_.append((ct, mlp))
            oof_p[va_i] = np.mean(fold_preds, axis=0)

        # 3. Fit post-hoc temperature + L2 class-bias strictly on the inner-OOF core window.
        if self.calibrate:
            c_mask = core_window_mask(win) & ~extra  # never calibrate on extra rows
            if not c_mask.any():
                c_mask = ~extra
            self.temperature_, self.class_bias_, _ = fit_temp_bias(
                oof_p[c_mask], y_idx[c_mask], weights[c_mask]
            )
        else:
            self.temperature_ = 1.0
            self.class_bias_ = np.zeros(len(CLASSES), dtype=float)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Class probabilities, shape (len(X), 5), columns in config.CLASSES order."""
        D = self._design(X)
        # Cache dense transformed matrices per fold preprocessor (shared across n_seeds members).
        cache: dict[int, np.ndarray] = {}
        preds = []
        for ct, mlp in self.bag_models_:
            cid = id(ct)
            if cid not in cache:
                Xt = ct.transform(D)
                if hasattr(Xt, "toarray"):
                    Xt = Xt.toarray()
                cache[cid] = Xt
            preds.append(align_proba(mlp, cache[cid]))
        # Average all 10 race-bagged neural nets in probability space, then apply OOF calibration.
        p = np.mean(preds, axis=0)
        if self.calibrate:
            p = apply_temp_bias(p, self.temperature_, self.class_bias_)
        return p
