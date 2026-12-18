from __future__ import annotations
import pandas as pd
from ucimlrepo import fetch_ucirepo

TARGET_CANDIDATES = [
    "Y", "default payment next month", "default.payment.next.month",
    "default_payment_next_month"
]

def load_uci_credit_default() -> pd.DataFrame:
    """Fetch UCI dataset 350 and return one canonical dataframe."""
    dataset = fetch_ucirepo(id=350)
    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()
    if y.shape[1] != 1:
        raise ValueError(f"Expected one target column; got {list(y.columns)}")
    df = X.copy()
    df["default_next_month"] = y.iloc[:, 0].to_numpy()
    df.columns = [str(c).strip().replace(" ", "_").replace(".", "_") for c in df.columns]
    # Canonicalize common source names.
    rename = {
        "LIMIT_BAL": "limit_bal", "SEX": "sex", "EDUCATION": "education",
        "MARRIAGE": "marriage", "AGE": "age", "PAY_0": "pay_1",
        # Fallback for API versions that expose generic X1...X23 names.
        "X1": "limit_bal", "X2": "sex", "X3": "education", "X4": "marriage",
        "X5": "age", "X6": "pay_1", "X7": "pay_2", "X8": "pay_3",
        "X9": "pay_4", "X10": "pay_5", "X11": "pay_6",
        "X12": "bill_amt1", "X13": "bill_amt2", "X14": "bill_amt3",
        "X15": "bill_amt4", "X16": "bill_amt5", "X17": "bill_amt6",
        "X18": "pay_amt1", "X19": "pay_amt2", "X20": "pay_amt3",
        "X21": "pay_amt4", "X22": "pay_amt5", "X23": "pay_amt6"
    }
    df = df.rename(columns=rename)
    df.columns = [c.lower() for c in df.columns]
    if "default_next_month" not in df:
        candidates = [c for c in df if c.lower() in [x.lower().replace(" ","_") for x in TARGET_CANDIDATES]]
        if candidates:
            df = df.rename(columns={candidates[0]: "default_next_month"})
    if "default_next_month" not in df:
        raise ValueError(f"Target not found. Columns: {df.columns.tolist()}")
    return df

def audit_data(df: pd.DataFrame) -> dict:
    """Return quality checks without silently deleting observations."""
    return {
        "shape": df.shape,
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
        "missing_by_column": df.isna().sum().sort_values(ascending=False),
        "duplicate_ids": int(df["id"].duplicated().sum()) if "id" in df else None,
        "target_values": sorted(df["default_next_month"].dropna().unique().tolist()),
    }
