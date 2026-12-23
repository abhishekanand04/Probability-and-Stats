from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def allowed_feature_columns(cfg: dict) -> list[str]:
    feats = cfg["features"]
    return list(feats["numeric"]) + list(feats["categorical"]) + list(feats["binary"])


def build_preprocessor(cfg: dict) -> ColumnTransformer:
    numeric = list(cfg["features"]["numeric"])
    categorical = list(cfg["features"]["categorical"])
    binary = list(cfg["features"]["binary"])
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical,
            ),
            ("bin", SimpleImputer(strategy="most_frequent"), binary),
        ]
    )


def split_xy(frame: pd.DataFrame, cfg: dict, split_name: str):
    target = cfg["split"]["target_column"]
    subset = frame[frame["split"] == split_name]
    x = subset[allowed_feature_columns(cfg)]
    y = subset[target].astype(int)
    return x, y, subset
