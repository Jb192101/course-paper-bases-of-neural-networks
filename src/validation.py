from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold


def make_target_bins(y: pd.Series, n_bins: int = 10) -> pd.Series:
    bins = pd.qcut(y, q=n_bins, labels=False, duplicates="drop")
    return pd.Series(bins, index=y.index, name="target_bin")


@dataclass
class CVConfig:
    n_splits: int = 5
    shuffle: bool = True
    random_state: int = 42
    stratify: bool = True
    n_bins: int = 10


def make_cv(cfg: CVConfig, y: pd.Series):
    if cfg.stratify:
        groups = make_target_bins(y, n_bins=cfg.n_bins)
        splitter = StratifiedKFold(
            n_splits=cfg.n_splits,
            shuffle=cfg.shuffle,
            random_state=cfg.random_state,
        )
        return splitter, groups

    splitter = KFold(
        n_splits=cfg.n_splits,
        shuffle=cfg.shuffle,
        random_state=cfg.random_state,
    )
    return splitter, None


@dataclass
class CVResult:

    model_name: str

    fold_scores: list[float]

    mean_score: float

    std_score: float

    oof_preds: np.ndarray

    models: list


def cross_validate_regressor(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    cv_cfg: CVConfig,
    model_name: str = "model",
    metric: Callable[[np.ndarray, np.ndarray], float] = lambda yt, yp: float(
        np.sqrt(mean_squared_error(yt, yp))
    ),
    use_preprocessor: bool = False,
    preprocessor=None,
    verbose: bool = True,
) -> CVResult:
    splitter, groups = make_cv(cv_cfg, y)

    oof = np.zeros(len(X))
    fold_scores: list[float] = []
    fitted_models: list = []

    iterator = splitter.split(X, y, groups) if groups is not None else splitter.split(X, y)

    for fold, (tr_idx, va_idx) in enumerate(iterator, start=1):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

        if use_preprocessor:
            if preprocessor is None:
                raise ValueError("preprocessor обязателен при use_preprocessor=True")
            prep = clone(preprocessor)
            X_tr = prep.fit_transform(X_tr, y_tr)
            X_va = prep.transform(X_va)

        m = clone(model)
        m.fit(X_tr, y_tr)
        preds = m.predict(X_va)

        oof[va_idx] = preds
        score = metric(y_va.to_numpy(), np.asarray(preds))
        fold_scores.append(score)
        fitted_models.append(m)

        if verbose:
            print(f"[{model_name}] fold {fold}/{cv_cfg.n_splits}: {score:.5f}")

    mean_score = float(np.mean(fold_scores))
    std_score = float(np.std(fold_scores))
    if verbose:
        print(f"[{model_name}] mean={mean_score:.5f} ± {std_score:.5f}")

    return CVResult(
        model_name=model_name,
        fold_scores=fold_scores,
        mean_score=mean_score,
        std_score=std_score,
        oof_preds=oof,
        models=fitted_models,
    )


def cv_results_to_frame(results: list[CVResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        row = {
            "model": r.model_name,
            "mean": r.mean_score,
            "std": r.std_score,
        }
        for i, s in enumerate(r.fold_scores, start=1):
            row[f"fold_{i}"] = s
        rows.append(row)
    return pd.DataFrame(rows).sort_values("mean").reset_index(drop=True)