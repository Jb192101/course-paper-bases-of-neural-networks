from __future__ import annotations

from typing import Any, Callable

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

RANDOM_STATE = 42

def make_linear(**params: Any) -> LinearRegression:
    return LinearRegression(**params)


def make_ridge(**params: Any) -> Ridge:
    return Ridge(random_state=RANDOM_STATE, **params)


def make_lasso(**params: Any) -> Lasso:
    return Lasso(random_state=RANDOM_STATE, max_iter=10_000, **params)


def make_elasticnet(**params: Any) -> ElasticNet:
    return ElasticNet(random_state=RANDOM_STATE, max_iter=10_000, **params)


def make_knn(**params: Any) -> KNeighborsRegressor:
    return KNeighborsRegressor(**params)


def make_decision_tree(**params: Any) -> DecisionTreeRegressor:
    return DecisionTreeRegressor(random_state=RANDOM_STATE, **params)


def make_random_forest(**params: Any) -> RandomForestRegressor:
    return RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **params)


def make_catboost(**params: Any):
    from catboost import CatBoostRegressor
    defaults = dict(random_seed=RANDOM_STATE, verbose=0, allow_writing_files=False)
    defaults.update(params)
    return CatBoostRegressor(**defaults)


def make_lightgbm(**params: Any):
    from lightgbm import LGBMRegressor
    defaults = dict(random_state=RANDOM_STATE, verbose=-1)
    defaults.update(params)
    return LGBMRegressor(**defaults)


def make_xgboost(**params: Any):
    from xgboost import XGBRegressor
    defaults = dict(random_state=RANDOM_STATE, n_jobs=-1,
                    tree_method="hist", verbosity=0)
    defaults.update(params)
    return XGBRegressor(**defaults)


MODEL_REGISTRY: dict[str, Callable[..., Any]] = {
    "linear": make_linear,
    "ridge": make_ridge,
    "lasso": make_lasso,
    "elasticnet": make_elasticnet,
    "knn": make_knn,
    "decision_tree": make_decision_tree,
    "random_forest": make_random_forest,
    "catboost": make_catboost,
    "lightgbm": make_lightgbm,
    "xgboost": make_xgboost,
}


def build_model(name: str, **params: Any):
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Неизвестная модель: {name}. Доступные: {sorted(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[name](**params)


PARAM_GRIDS: dict[str, dict[str, list]] = {
    "linear": {},

    "ridge": {
        "model__alpha": [0.1, 1.0, 5.0, 10.0, 30.0, 100.0],
    },

    "lasso": {
        "model__alpha": [1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0],
    },

    "elasticnet": {
        "model__alpha": [1e-3, 1e-2, 0.1, 0.5],
        "model__l1_ratio": [0.2, 0.5, 0.8],
    },

    "knn": {
        "model__n_neighbors": [5, 9, 15, 25, 35],
        "model__weights": ["uniform", "distance"],
        "model__metric": ["euclidean", "manhattan"],
    },

    "decision_tree": {
        "model__max_depth": [5, 8, 12, None],
        "model__min_samples_leaf": [1, 3, 5, 10],
    },

    "random_forest": {
        "model__n_estimators": [300],
        "model__max_depth": [None, 15, 25],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", 0.3, 0.6],
    },

    "catboost": {
        "model__iterations": [500, 1000],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__depth": [4, 6, 8],
        "model__l2_leaf_reg": [3, 5, 10],
    },

    "lightgbm": {
        "model__n_estimators": [500, 1000],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__num_leaves": [15, 31, 63],
        "model__min_child_samples": [10, 20],
        "model__subsample": [0.8, 1.0],
    },

    "xgboost": {
        "model__n_estimators": [500, 1000],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__max_depth": [4, 6, 8],
        "model__min_child_weight": [1, 3, 5],
        "model__subsample": [0.8, 1.0],
    },
}


def get_param_grid(name: str) -> dict[str, list]:
    if name not in PARAM_GRIDS:
        raise ValueError(f"Нет сетки для модели: {name}")
    return PARAM_GRIDS[name]