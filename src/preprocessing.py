from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET = "SalePrice"

# Категориальные колонки, где есть NA
NONE_CATEGORICAL_COLS = [
    "Alley", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
    "FireplaceQu", "GarageType", "GarageFinish", "GarageQual", "GarageCond",
    "PoolQC", "Fence", "MiscFeature", "MasVnrType",
]


ZERO_NUMERIC_COLS = [
    "GarageYrBlt", "GarageArea", "GarageCars",
    "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
    "BsmtFullBath", "BsmtHalfBath", "MasVnrArea",
]


ORDINAL_MAPS = {
    "ExterQual":    {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "ExterCond":    {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "BsmtQual":     {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "BsmtCond":     {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "HeatingQC":    {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "KitchenQual":  {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "FireplaceQu":  {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "GarageQual":   {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "GarageCond":   {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "PoolQC":       {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
    "BsmtExposure": {"None": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4},
    "BsmtFinType1": {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
    "BsmtFinType2": {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
    "GarageFinish": {"None": 0, "Unf": 1, "RFn": 2, "Fin": 3},
    "Functional":   {"Sal": 1, "Sev": 2, "Maj2": 3, "Maj1": 4, "Mod": 5,
                     "Min2": 6, "Min1": 7, "Typ": 8},
    "CentralAir":   {"N": 0, "Y": 1},
}


DROP_COLUMNS = ["Id", "Street", "Utilities", "PoolQC"]


def remove_known_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Удаляет известные выбросы Ames: дома с GrLivArea > 4000 sq ft,
    проданные ниже $300k (аномально дешёвые для такой площади).
    """
    mask = ~((df["GrLivArea"] > 4000) & (df[TARGET] < 300_000))
    return df.loc[mask].reset_index(drop=True).copy()


def drop_useless_columns(df: pd.DataFrame, drop_cols: list[str] | None = None) -> pd.DataFrame:
    """Удаляет константные и служебные колонки (не трогает таргет)."""
    cols = drop_cols if drop_cols is not None else DROP_COLUMNS
    cols = [c for c in cols if c in df.columns and c != TARGET]
    return df.drop(columns=cols).copy()


def fill_semantic_na(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in NONE_CATEGORICAL_COLS:
        if c in df.columns:
            df[c] = df[c].fillna("None")
    for c in ZERO_NUMERIC_COLS:
        if c in df.columns:
            df[c] = df[c].fillna(0)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
    df["TotalPorchSF"] = (
        df["OpenPorchSF"] + df["EnclosedPorch"] + df["3SsnPorch"]
        + df["ScreenPorch"] + df["WoodDeckSF"]
    )
    df["TotalBath"] = (
        df["FullBath"] + 0.5 * df["HalfBath"]
        + df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"]
    )
    df["AgeAtSale"] = df["YrSold"] - df["YearBuilt"]
    df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]
    df["IsRemodeled"] = (df["YearRemodAdd"] != df["YearBuilt"]).astype(int)
    df["IsNew"] = (df["YrSold"] == df["YearBuilt"]).astype(int)

    df["HasPool"] = (df["PoolArea"] > 0).astype(int)
    df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
    df["HasBasement"] = (df["TotalBsmtSF"] > 0).astype(int)
    df["HasFireplace"] = (df["Fireplaces"] > 0).astype(int)
    df["Has2ndFloor"] = (df["2ndFlrSF"] > 0).astype(int)

    df["QualArea"] = df["OverallQual"] * df["GrLivArea"]
    return df


def encode_ordinal(df: pd.DataFrame, maps: dict | None = None) -> pd.DataFrame:
    maps = maps if maps is not None else ORDINAL_MAPS
    df = df.copy()
    for col, mapping in maps.items():
        if col in df.columns:
            df[col] = df[col].fillna("None").map(mapping).fillna(0).astype(int)
    return df


def find_skewed_columns(df: pd.DataFrame, threshold: float = 0.75,
                        exclude: tuple[str, ...] = (TARGET,)) -> list[str]:
    num = df.select_dtypes(include=np.number).drop(columns=list(exclude), errors="ignore")
    skew = num.apply(lambda s: s.skew())
    return skew.loc[lambda s: s.abs() > threshold].index.tolist()


def log_transform_skewed(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    cols = cols if cols is not None else find_skewed_columns(df)
    df = df.copy()
    for c in cols:
        if c in df.columns and (df[c] >= 0).all():
            df[c] = np.log1p(df[c])
    return df


def preprocess_dataframe(df: pd.DataFrame, target: str = TARGET) -> pd.DataFrame:
    
    df = remove_known_outliers(df)
    df = drop_useless_columns(df)
    df = fill_semantic_na(df)
    df = add_features(df)
    df = encode_ordinal(df)
    df = log_transform_skewed(df)
    return df


def split_columns(df: pd.DataFrame, target: str = TARGET) -> tuple[list[str], list[str]]:
    """Возвращает (числовые, категориальные) имена признаков."""
    features = df.drop(columns=[target], errors="ignore")
    num_cols = features.select_dtypes(include=np.number).columns.tolist()
    cat_cols = features.select_dtypes(include="object").columns.tolist()
    return num_cols, cat_cols


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """
    ColumnTransformer:
    - числовые: медиана + StandardScaler;
    - категориальные: мода + OneHotEncoder.
    Все шаги обучаются только на train-фолде внутри Pipeline.
    """
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])