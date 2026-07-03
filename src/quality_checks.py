"""
quality_checks.py
-------------------
The core rule-based audit engine. Each function inspects one dimension
of data quality and returns a structured result that the scorer and
AI-summary modules consume downstream.

Dimensions covered (the same ones data-audit teams at most companies,
including Amazon, actually check for):
    1. Completeness   -> missing values
    2. Uniqueness      -> duplicate rows / duplicate keys
    3. Validity        -> outliers, out-of-range values
    4. Consistency     -> mixed/incorrect data types within a column
    5. Schema drift     -> unexpected or missing columns vs. an expected schema
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional


def missing_value_report(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Completeness check: percentage of nulls per column.
    """
    total_rows = len(df)
    report = {}
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        report[col] = {
            "null_count": null_count,
            "null_percentage": round((null_count / total_rows) * 100, 2) if total_rows else 0.0,
        }
    return report


def duplicate_report(df: pd.DataFrame, subset: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Uniqueness check: full-row duplicates, and duplicates on a key
    subset if provided (e.g. an "employee_id" or "order_id" column).
    """
    full_dupes = int(df.duplicated().sum())
    result = {
        "full_row_duplicates": full_dupes,
        "full_row_duplicate_percentage": round((full_dupes / len(df)) * 100, 2) if len(df) else 0.0,
    }

    if subset:
        key_dupes = int(df.duplicated(subset=subset).sum())
        result["key_duplicates"] = key_dupes
        result["key_columns"] = subset

    return result


def outlier_report(df: pd.DataFrame, method: str = "iqr") -> Dict[str, Any]:
    """
    Validity check: flag statistical outliers in numeric columns.

    Args:
        method: "iqr" (Interquartile Range, robust to skew) or
                "zscore" (assumes roughly normal distribution).
    """
    report = {}
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        series = df[col].dropna()
        if series.empty:
            continue

        if method == "zscore":
            mean, std = series.mean(), series.std()
            if std == 0 or np.isnan(std):
                outlier_count = 0
            else:
                z_scores = (series - mean) / std
                outlier_count = int((z_scores.abs() > 3).sum())
        else:  # iqr (default)
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            outlier_count = int(((series < lower) | (series > upper)).sum())

        report[col] = {
            "method": method,
            "outlier_count": outlier_count,
            "outlier_percentage": round((outlier_count / len(series)) * 100, 2),
        }

    return report


def type_consistency_check(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Consistency check: for columns pandas reads as 'object' (i.e. mixed
    or string-like), check whether the values actually parse cleanly to
    a single type (numeric or datetime). Flags columns where the type
    is ambiguous — a common real-world data entry problem.
    """
    report = {}
    object_cols = df.select_dtypes(include=["object"]).columns

    for col in object_cols:
        series = df[col].dropna().astype(str)
        if series.empty:
            continue

        numeric_parse_rate = pd.to_numeric(series, errors="coerce").notna().mean()
        datetime_parse_rate = pd.to_datetime(series, errors="coerce").notna().mean()

        is_mixed = 0.05 < numeric_parse_rate < 0.95

        report[col] = {
            "numeric_parse_rate": round(float(numeric_parse_rate) * 100, 2),
            "datetime_parse_rate": round(float(datetime_parse_rate) * 100, 2),
            "likely_mixed_type": bool(is_mixed),
        }

    return report


def schema_validation(df: pd.DataFrame, expected_columns: List[str]) -> Dict[str, Any]:
    """
    Schema drift check: compare actual columns against an expected
    schema (e.g. what the data contract / source system promised).
    """
    actual = set(df.columns)
    expected = set(expected_columns)

    return {
        "missing_columns": sorted(expected - actual),
        "unexpected_columns": sorted(actual - expected),
        "schema_match": actual == expected,
    }


def run_full_audit(
    df: pd.DataFrame,
    key_columns: Optional[List[str]] = None,
    expected_columns: Optional[List[str]] = None,
    outlier_method: str = "iqr",
) -> Dict[str, Any]:
    """
    Convenience function that runs every check and bundles results into
    a single audit report dict. This is what app.py calls.
    """
    audit: Dict[str, Any] = {
        "row_count": len(df),
        "column_count": len(df.columns),
        "missing_values": missing_value_report(df),
        "duplicates": duplicate_report(df, subset=key_columns),
        "outliers": outlier_report(df, method=outlier_method),
        "type_consistency": type_consistency_check(df),
    }

    if expected_columns:
        audit["schema"] = schema_validation(df, expected_columns)

    return audit
