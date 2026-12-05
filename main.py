from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from src.models import build_model
from src.mlp import MLPRegressor
from src.preprocessing import (
    TARGET,
    preprocess_dataframe,
    split_columns,
    build_preprocessor,
)
from src.ensembles import (
    build_ensemble_presets,
    predict_test_ensemble,
)


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_train(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def run_cv(model, X, y_log, n_splits: int, shuffle: bool, random_state: int):
    kf = KFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    oof = np.zeros(len(X))
    rmses_log, rmses_usd, times = [], [], []

    X = X.reset_index(drop=True)
    y_log = y_log.reset_index(drop=True)

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X)):
        t0 = time.time()
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y_log.iloc[tr_idx], y_log.iloc[va_idx]

        from sklearn.base import clone
        m = clone(model)
        m.fit(X_tr, y_tr)
        pred_log = m.predict(X_va)
        oof[va_idx] = pred_log

        rmses_log.append(_rmse(y_va.values, pred_log))
        rmses_usd.append(_rmse(np.expm1(y_va.values), np.expm1(pred_log)))
        times.append(time.time() - t0)

    return {
        "oof_preds": oof,
        "rmse_log_mean": float(np.mean(rmses_log)),
        "rmse_log_std": float(np.std(rmses_log)),
        "rmse_usd_mean": float(np.mean(rmses_usd)),
        "rmse_usd_std": float(np.std(rmses_usd)),
        "fold_times": times,
    }


def fit_full_and_predict_test(model, X_train, y_train_log, X_test):
    from sklearn.base import clone
    m = clone(model)
    m.fit(X_train, y_train_log)
    return m.predict(X_test)


def main(config_path: str, skip_mlp: bool = False) -> None:
    cfg = load_config(config_path)
    results_dir = Path(cfg["output"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Загрузка данных")
    print("=" * 80)
    df_train_raw = load_train(cfg["data"]["train_path"])
    print(f"Train: {df_train_raw.shape}")

    test_path = Path(cfg["data"]["train_path"]).parent / "test.csv"
    has_test = test_path.exists()
    df_test_raw = pd.read_csv(test_path) if has_test else None
    if has_test:
        print(f"Test: {df_test_raw.shape}")

    print("\n" + "=" * 80)
    print("Препроцессинг")
    print("=" * 80)
    target = cfg["data"]["target"]

    df_train = preprocess_dataframe(df_train_raw)
    y_train = df_train[target]
    y_log = np.log1p(y_train) if cfg["data"]["log_target"] else y_train
    X_train = df_train.drop(columns=[target])

    num_cols, cat_cols = split_columns(df_train)
    print(f"Признаков: {len(num_cols)} числовых, {len(cat_cols)} категориальных")

    if has_test:
        # сохраняем Id для сабмита
        test_ids = df_test_raw[cfg["data"]["id_column"]] if cfg["data"]["id_column"] in df_test_raw.columns else None
        df_test = preprocess_dataframe(df_test_raw.assign(**{target: np.nan}))
        # таргет-столбец в test не нужен
        df_test = df_test.drop(columns=[target], errors="ignore")
        # выравниваем колонки по train (после FE набор должен совпадать)
        df_test = df_test.reindex(columns=X_train.columns, fill_value=0)
        X_test = df_test
    else:
        test_ids = None
        X_test = None

    print("\n" + "=" * 80)
    print("Кросс-валидация")
    print("=" * 80)

    cv_cfg = cfg["cv"]
    rows = []
    best_model_name = None
    best_rmse_log = float("inf")
    best_test_preds = None

    oof_preds_all: dict[str, np.ndarray] = {}
    test_preds_all: dict[str, np.ndarray] = {}

    for spec in cfg["models"]:
        name = spec["name"]
        mtype = spec["type"]
        params = spec.get("params", {}) or {}

        if mtype == "mlp" and skip_mlp:
            print(f"[SKIP] {name} (mlp, --skip-mlp)")
            continue

        print(f"\n--- {name} ({mtype}) ---")

        try:
            if mtype == "mlp":
                base_model = MLPRegressor(**params)
            else:
                base_model = build_model(mtype, **params)

            preprocessor = build_preprocessor(num_cols, cat_cols)
            pipe = Pipeline([("prep", preprocessor), ("model", base_model)])

            cv_res = run_cv(
                pipe, X_train, y_log,
                n_splits=cv_cfg["n_splits"],
                shuffle=cv_cfg["shuffle"],
                random_state=cv_cfg["random_state"],
            )

            row = {
                "name": name,
                "type": mtype,
                "rmse_log_mean": cv_res["rmse_log_mean"],
                "rmse_log_std": cv_res["rmse_log_std"],
                "rmse_usd_mean": cv_res["rmse_usd_mean"],
                "rmse_usd_std": cv_res["rmse_usd_std"],
                "mean_fold_time_s": float(np.mean(cv_res["fold_times"])),
                "params": params,
            }
            rows.append(row)
            print(f"RMSE log = {cv_res['rmse_log_mean']:.4f} ± {cv_res['rmse_log_std']:.4f} | "
                  f"RMSE USD = {cv_res['rmse_usd_mean']:,.0f} ± {cv_res['rmse_usd_std']:,.0f}")

            oof_preds_all[name] = cv_res["oof_preds"]
            np.save(results_dir / f"oof_{name}.npy", cv_res["oof_preds"])

            if has_test:
                pred_test_log = fit_full_and_predict_test(pipe, X_train, y_log, X_test)
                test_preds_all[name] = pred_test_log
                np.save(results_dir / f"test_{name}.npy", pred_test_log)

                if cv_res["rmse_log_mean"] < best_rmse_log:
                    print(f"[BEST single] обновляем лучшую модель: {name}")
                    best_rmse_log = cv_res["rmse_log_mean"]
                    best_model_name = name
                    best_test_preds = np.expm1(pred_test_log)

        except Exception as e:
            print(f"[FAIL] {name}: {e}")
            traceback.print_exc()
            continue

    if len(oof_preds_all) >= 2:
        print("\n" + "=" * 80)
        print("Ансамбли")
        print("=" * 80)

        ensemble_results = build_ensemble_presets(oof_preds_all, y_log.values, top_k=5)

        if ensemble_results:
            ens_df = pd.DataFrame([{
                "name": r.name,
                "strategy": r.strategy,
                "rmse_log": r.rmse_log,
                "rmse_usd": r.rmse_usd,
                "models": ",".join(r.models),
                "weights": r.weights,
            } for r in ensemble_results])
            ens_path = results_dir / "ensembles_cv_results.csv"
            ens_df.to_csv(ens_path, index=False)
            print(f"Сохранено: {ens_path}")
            print(ens_df[["name", "strategy", "rmse_log", "rmse_usd"]].to_string(index=False))

            best_ens = ensemble_results[0]
            print(f"\nЛучший ансамбль: {best_ens.name} ({best_ens.strategy}) "
                  f"RMSE log = {best_ens.rmse_log:.4f}")
            if best_ens.rmse_log < best_rmse_log:
                print(f"[BEST overall] ансамбль лучше лучшей одиночной модели "
                      f"({best_ens.rmse_log:.4f} < {best_rmse_log:.4f})")

                if has_test:
                    test_preds_ens = predict_test_ensemble(
                        strategy=best_ens.strategy,
                        models=best_ens.models,
                        test_preds=test_preds_all,
                        oof_preds=oof_preds_all,
                        y_log=y_log.values,
                    )
                    submission = pd.DataFrame({
                        cfg["data"]["id_column"] if cfg["data"]["id_column"] else "Id": test_ids,
                        target: np.expm1(test_preds_ens),
                    })
                    sub_path = results_dir / "submission_ensemble.csv"
                    submission.to_csv(sub_path, index=False)
                    print(f"Сабмит ансамбля: {sub_path}")
    else:
        print("\n[ensembles] меньше двух успешно обученных моделей — ансамбли пропущены.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml", help="Путь к конфигу")
    parser.add_argument("--skip-mlp", action="store_true",
                        help="Не запускать модели типа 'mlp' (быстрее)")
    args = parser.parse_args()
    main(args.config, skip_mlp=args.skip_mlp)