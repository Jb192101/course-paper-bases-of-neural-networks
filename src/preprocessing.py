from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

class DropConstantAndCorrelated(BaseEstimator, TransformerMixin):
    
    def __init__(self, corr_threshold: float = 0.95):
        self.corr_threshold = corr_threshold
        self.columns_to_keep_: list[str] | None = None
        self.dropped_: list[str] = []

    def fit(self, X: pd.DataFrame, y=None):
        nunique = X.nunique(dropna=False)
        constant_cols = nunique[nunique <= 1].index.tolist()

        num = X.drop(columns=constant_cols, errors="ignore").select_dtypes(
            include=[np.number]
        )
        corr = num.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        corr_cols = [c for c in upper.columns if (upper[c] > self.corr_threshold).any()]

        dropped = set(constant_cols) | set(corr_cols)
        self.dropped_ = sorted(dropped)
        self.columns_to_keep_ = [c for c in X.columns if c not in dropped]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.columns_to_keep_].copy()


class OutlierClipper(BaseEstimator, TransformerMixin):

    def __init__(self, lower_q: float = 0.01, upper_q: float = 0.99):
        self.lower_q = lower_q
        self.upper_q = upper_q
        self.bounds_: dict[str, tuple[float, float]] = {}

    def fit(self, X: pd.DataFrame, y=None):
        num = X.select_dtypes(include=[np.number])
        self.bounds_ = {
            col: (num[col].quantile(self.lower_q), num[col].quantile(self.upper_q))
            for col in num.columns
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col, (lo, hi) in self.bounds_.items():
            if col in X.columns:
                X[col] = X[col].clip(lo, hi)
        return X

@dataclass
class PreprocessConfig:

    cat_encoding: str = "onehot"

    scale_numeric: bool = True

    drop_constant_corr: bool = True

    corr_threshold: float = 0.95

    clip_outliers: bool = False

    lower_q: float = 0.01

    upper_q: float = 0.99

    extra_num_cols: list[str] = field(default_factory=list)


def _make_target_encoder() -> TransformerMixin:
    from sklearn.preprocessing import TargetEncoder

    return TargetEncoder(smooth="auto", random_state=42)


def build_preprocessor(cfg: PreprocessConfig) -> Pipeline:
    steps: list[tuple[str, TransformerMixin]] = []

    if cfg.drop_constant_corr:
        steps.append(("drop_const_corr", DropConstantAndCorrelated(cfg.corr_threshold)))
    if cfg.clip_outliers:
        steps.append(("clip_outliers", OutlierClipper(cfg.lower_q, cfg.upper_q)))

    class _ColumnBuilder(BaseEstimator, TransformerMixin):
        def __init__(self, cfg: PreprocessConfig):
            self.cfg = cfg
            self.ct_: ColumnTransformer | None = None

        def fit(self, X: pd.DataFrame, y=None):
            num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
            cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
            num_cols = num_cols + [c for c in self.cfg.extra_num_cols if c in X.columns]

            num_pipe_steps: list[tuple[str, TransformerMixin]] = [
                ("imputer", SimpleImputer(strategy="median")),
            ]
            if self.cfg.scale_numeric:
                num_pipe_steps.append(("scaler", StandardScaler()))
            num_pipe = Pipeline(num_pipe_steps)

            if self.cfg.cat_encoding == "onehot":
                cat_enc: TransformerMixin = OneHotEncoder(
                    handle_unknown="ignore", sparse_output=False
                )
            elif self.cfg.cat_encoding == "ordinal":
                cat_enc = OrdinalEncoder(
                    handle_unknown="use_encoded_value", unknown_value=-1
                )
            elif self.cfg.cat_encoding == "target":
                cat_enc = _make_target_encoder()
            else:
                raise ValueError(f"Неизвестный cat_encoding: {self.cfg.cat_encoding}")

            cat_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
                ("encoder", cat_enc),
            ])

            self.ct_ = ColumnTransformer(
                transformers=[
                    ("num", num_pipe, num_cols),
                    ("cat", cat_pipe, cat_cols),
                ],
                remainder="drop",
                verbose_feature_names_out=True,
            )
            self.ct_.fit(X, y)
            return self

        def transform(self, X: pd.DataFrame) -> np.ndarray:
            return self.ct_.transform(X)

        def get_feature_names_out(self, input_features=None):
            return self.ct_.get_feature_names_out(input_features)

    steps.append(("columns", _ColumnBuilder(cfg)))
    return Pipeline(steps)


def compare_before_after(
    X: pd.DataFrame,
    y: pd.Series,
    cfg: PreprocessConfig,
    model,
    cv,
    metric,
) -> dict[str, float]:
    
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import Pipeline as SkPipeline

    before = cross_val_score(model, X, y, cv=cv, scoring=metric).mean()

    pipe = SkPipeline([("prep", build_preprocessor(cfg)), ("model", model)])
    after = cross_val_score(pipe, X, y, cv=cv, scoring=metric).mean()
    return {"before": float(before), "after": float(after)}