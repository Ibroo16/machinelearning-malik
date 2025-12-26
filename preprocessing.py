from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

@dataclass
class PreparedData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    preprocessor: ColumnTransformer
    label_encoder: LabelEncoder
    feature_cols: List[str]

def _level_labels(n_bins: int) -> List[str]:
    if n_bins == 2:
        return ["Low", "High"]
    if n_bins == 3:
        return ["Low", "Medium", "High"]
    if n_bins == 4:
        return ["Low", "Medium", "High", "Very High"]
    return [f"Level {i}" for i in range(1, n_bins + 1)]

def make_readiness_category(
    df: pd.DataFrame,
    score_col: str = "AI_Readiness_Score",
    n_bins: int = 3,
    out_col: str = "Readiness_Category",
) -> pd.DataFrame:
    """Create categorical label using quantile binning from a numeric score column."""
    if score_col not in df.columns:
        raise KeyError(f"Column not found: {score_col}")

    s = pd.to_numeric(df[score_col], errors="coerce")
    labels = _level_labels(int(n_bins))

    try:
        cats = pd.qcut(s, q=int(n_bins), labels=labels, duplicates="drop")
    except ValueError:
        r = s.rank(method="average", pct=True)
        cats = pd.cut(r, bins=int(n_bins), labels=labels, include_lowest=True)

    out = df.copy()
    out[out_col] = cats.astype(str)
    return out

def prepare_classification_data(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> PreparedData:
    if target_col not in df.columns:
        raise KeyError(f"Target column not found: {target_col}")

    work = df.copy().dropna(subset=[target_col])

    feature_cols = [c for c in work.columns if c != target_col]
    X = work[feature_cols]
    y_raw = work[target_col].astype(str).to_numpy()

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(X[c])]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=float(test_size),
        random_state=int(random_state),
        stratify=y if len(np.unique(y)) > 1 else None,
    )

    return PreparedData(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        preprocessor=preprocessor,
        label_encoder=le,
        feature_cols=feature_cols,
    )

def decode_labels(label_encoder: LabelEncoder, y_encoded: np.ndarray) -> List[str]:
    y_encoded = np.asarray(y_encoded)
    return label_encoder.inverse_transform(y_encoded.astype(int)).tolist()
