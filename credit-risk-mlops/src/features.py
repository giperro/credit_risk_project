from __future__ import annotations
import pandas as pd

TARGET = "default_next_month"
ID_COLS = ["id"]

def clean_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Validate target, remove exact duplicate rows, normalize documented codes."""
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    if TARGET not in out:
        raise ValueError(f"Missing target column: {TARGET}")
    out = out.drop_duplicates().copy()
    out[TARGET] = pd.to_numeric(out[TARGET], errors="coerce")
    if out[TARGET].isna().any():
        raise ValueError("Target contains missing/non-numeric values; investigate before training.")
    if not set(out[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Target must be binary 0/1.")
    # UCI documents education codes 1-4 and marital codes 1-3;
    # source files may contain 0/5/6/unknown codes.
    if "education" in out:
        out["education"] = out["education"].replace({0: 4, 5: 4, 6: 4})
    if "marriage" in out:
        out["marriage"] = out["marriage"].replace({0: 3})
    return out

def split_features_target(df: pd.DataFrame, exclude_sensitive: bool = False):
    drop_cols = [TARGET] + [c for c in ID_COLS if c in df.columns]
    if exclude_sensitive:
        drop_cols += [c for c in ["sex", "age", "marriage", "education"] if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df[TARGET].astype(int)
    return X, y
