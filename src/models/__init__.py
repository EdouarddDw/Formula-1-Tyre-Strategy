"""MODELS registry: name -> build(**params) returning an sklearn-style estimator.

Register new models here; evaluate.py and predict.py look them up by name.
"""

from src.models.baselines import PriorBaseline, TransitionBaseline
from src.models.ensemble import BlendEnsemble
from src.models.logreg import LogReg
from src.models.mlp import BaggedMLP
from src.models.xgboost_model import XGBoostModel
from src.models.random_forest import RandomForest
from src.models.res_catboost import ResidualCatBoost
from src.models.robust import RobustTwoStage, WeatherTable

MODELS = {
    "prior": PriorBaseline,
    "transition": TransitionBaseline,
    "logreg": LogReg,
    "xgboost": XGBoostModel,
    "random_forest": RandomForest,
    "mlp": BaggedMLP,
    "res_catboost": ResidualCatBoost,
    "ensemble": BlendEnsemble,
    "robust": RobustTwoStage,
    "weather_table": WeatherTable,
}


def build(name: str, **params):
    """Instantiate a registered model by name."""
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; available: {sorted(MODELS)}")
    return MODELS[name](**params)
