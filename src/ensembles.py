from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

RANDOM_STATE = 42


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mean_ensemble(
    oof_preds: dict[str, np.ndarray],
    y_log: np.ndarray,
    models: Iterable[str] | None = None,
) -> dict:
    names = list(models) if models is not None else list(oof_preds.keys())
    stack = np.stack([oof_preds[n] for n in names], axis=0)  # (n_models, n_samples)
    pred = stack.mean(axis=0)
    return {
        "pred": pred,
        "rmse_log": _rmse(y_log, pred),
        "rmse_usd": _rmse(np.expm1(y_log), np.expm1(pred)),
        "models": names,
        "weights": {n: 1.0 / len(names) for n in names},
    }


def weighted_ensemble(
    oof_preds: dict[str, np.ndarray],
    y_log: np.ndarray,
    models: Iterable[str] | None = None,
    eps: float = 1e-6,
) -> dict:
    names = list(models) if models is not None else list(oof_preds.keys())
    rmses = {n: _rmse(y_log, oof_preds[n]) for n in names}
    inv = {n: 1.0 / (rmses[n] + eps) for n in names}
    total = sum(inv.values())
    weights = {n: inv[n] / total for n in names}

    pred = sum(weights[n] * oof_preds[n] for n in names)
    return {
        "pred": pred,
        "rmse_log": _rmse(y_log, pred),
        "rmse_usd": _rmse(np.expm1(y_log), np.expm1(pred)),
        "models": names,
        "weights": weights,
    }


def stacking_ensemble(
    oof_preds: dict[str, np.ndarray],
    y_log: np.ndarray,
    models: Iterable[str] | None = None,
    meta_model=None,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> dict:
    names = list(models) if models is not None else list(oof_preds.keys())
    X_meta = np.stack([oof_preds[n] for n in names], axis=1)  # (n_samples, n_models)
    meta = meta_model if meta_model is not None else Ridge(alpha=1.0, random_state=random_state)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_meta = np.zeros(len(y_log))

    for tr_idx, va_idx in kf.split(X_meta):
        meta_fold = Ridge(alpha=1.0, random_state=random_state) if meta_model is None else meta_model
        meta_fold.fit(X_meta[tr_idx], y_log[tr_idx])
        oof_meta[va_idx] = meta_fold.predict(X_meta[va_idx])

    meta.fit(X_meta, y_log)

    return {
        "pred": oof_meta,
        "rmse_log": _rmse(y_log, oof_meta),
        "rmse_usd": _rmse(np.expm1(y_log), np.expm1(oof_meta)),
        "models": names,
        "weights": dict(zip(names, meta.coef_.tolist())),
        "meta_model": meta,
    }


@dataclass
class EnsembleResult:
    name: str
    strategy: str
    rmse_log: float
    rmse_usd: float
    models: list[str]
    weights: dict[str, float]


def build_ensemble_presets(
    oof_preds: dict[str, np.ndarray],
    y_log: np.ndarray,
    top_k: int = 5,
) -> list[EnsembleResult]:
    # ранжируем модели по их одиночному RMSE
    individual_rmse = {n: _rmse(y_log, p) for n, p in oof_preds.items()}
    ranked = sorted(individual_rmse, key=individual_rmse.get)
    top3 = ranked[:min(3, len(ranked))]
    top5 = ranked[:min(top_k, len(ranked))]

    presets: list[EnsembleResult] = []

    for name, models, fn in [
        ("mean_top3", top3, mean_ensemble),
        (f"mean_top{len(top5)}", top5, mean_ensemble),
        ("weighted_all", ranked, weighted_ensemble),
        (f"stacking_top{len(top5)}", top5, stacking_ensemble),
    ]:
        try:
            r = fn(oof_preds, y_log, models=models)
            presets.append(EnsembleResult(
                name=name,
                strategy=fn.__name__,
                rmse_log=r["rmse_log"],
                rmse_usd=r["rmse_usd"],
                models=r["models"],
                weights=r["weights"],
            ))
        except Exception as e:
            print(f"[ensembles] {name} failed: {e}")

    presets.sort(key=lambda x: x.rmse_log)
    return presets


def predict_test_ensemble(
    strategy: str,
    models: list[str],
    test_preds: dict[str, np.ndarray],
    oof_preds: dict[str, np.ndarray],
    y_log: np.ndarray,
) -> np.ndarray:
    if strategy == "mean_ensemble":
        return np.mean(np.stack([test_preds[m] for m in models], axis=0), axis=0)

    if strategy == "weighted_ensemble":
        r = weighted_ensemble(oof_preds, y_log, models=models)
        return sum(r["weights"][m] * test_preds[m] for m in models)

    if strategy == "stacking_ensemble":
        X_meta_train = np.stack([oof_preds[m] for m in models], axis=1)
        X_meta_test = np.stack([test_preds[m] for m in models], axis=1)
        meta = Ridge(alpha=1.0, random_state=RANDOM_STATE)
        meta.fit(X_meta_train, y_log)
        return meta.predict(X_meta_test)

    raise ValueError(f"Неизвестная стратегия: {strategy}")