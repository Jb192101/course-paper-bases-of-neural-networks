from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

@dataclass
class Dataset:
    X_train: pd.DataFrame

    y_train: pd.Series

    X_test: pd.DataFrame

    test_ids: pd.Series

    target_name: str = "SalePrice"
    
    id_name: str = "Id"


def load_raw(data_dir: str | Path = "data/raw") -> tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"

    for p in (train_path, test_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Не найден {p}. Скачай датасет: "
                f"kaggle competitions download -c "
                f"house-prices-advanced-regression-techniques -p {data_dir}"
            )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df


def clean_basic(df: pd.DataFrame, id_name: str = "Id") -> pd.DataFrame:
    return df.drop(columns=[id_name], errors="ignore")


def split_xy(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_name: str = "SalePrice",
    id_name: str = "Id",
) -> Dataset:
    if target_name not in train_df.columns:
        raise KeyError(f"В train нет колонки target='{target_name}'")

    test_ids = test_df[id_name].copy() if id_name in test_df.columns else pd.Series(
        range(len(test_df)), name=id_name
    )

    X_train = clean_basic(train_df.drop(columns=[target_name]), id_name)
    y_train = train_df[target_name].copy()
    X_test = clean_basic(test_df, id_name)

    X_test = X_test.reindex(columns=X_train.columns, fill_value=None)

    return Dataset(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        test_ids=test_ids,
        target_name=target_name,
        id_name=id_name,
    )


def load_dataset(
    data_dir: str | Path = "data/raw",
    target_name: str = "SalePrice",
    id_name: str = "Id",
) -> Dataset:
    train_df, test_df = load_raw(data_dir)
    return split_xy(train_df, test_df, target_name=target_name, id_name=id_name)