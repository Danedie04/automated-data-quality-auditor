"""
data_loader.py
----------------
Handles ingestion of CSV / Excel files and basic schema profiling.

Why this exists:
Before you can audit data quality, you need a consistent way to load
files of different formats and understand their basic shape (column
names, inferred types, row count). This module is the entry point
for every audit run.
"""

from __future__ import annotations

import pandas as pd
from pathlib import Path
from typing import Dict, Any


SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


def load_data(file_path: str | Path) -> pd.DataFrame:
    """
    Load a CSV or Excel file into a pandas DataFrame.

    Args:
        file_path: Path to the file (or a file-like object from Streamlit's
                    file_uploader, which also works with pandas readers).

    Returns:
        A pandas DataFrame with the raw, unmodified data.

    Raises:
        ValueError: If the file extension is not supported.
    """
    # Streamlit's UploadedFile object exposes a `.name` attribute,
    # while a plain string path does not — handle both cases.
    name = getattr(file_path, "name", str(file_path))
    suffix = Path(name).suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Supported types: {SUPPORTED_EXTENSIONS}"
        )

    if suffix == ".csv":
        df = pd.read_csv(file_path)
    else:
        df = pd.read_excel(file_path)

    return df


def infer_schema(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Build a lightweight schema profile for the dataset: column names,
    inferred pandas dtype, and a guessed "semantic type" (numeric,
    categorical, datetime, identifier, text) used later by the
    quality-check engine to decide which checks apply to each column.

    Args:
        df: The DataFrame to profile.

    Returns:
        A dict keyed by column name, each value containing dtype info
        and the guessed semantic type.
    """
    schema: Dict[str, Any] = {}

    for col in df.columns:
        series = df[col]
        dtype = str(series.dtype)

        # Heuristic semantic typing — good enough for an audit tool,
        # not meant to replace a full data-catalog system.
        if pd.api.types.is_numeric_dtype(series):
            semantic_type = "numeric"
        elif pd.api.types.is_datetime64_any_dtype(series):
            semantic_type = "datetime"
        elif _looks_like_datetime(series):
            semantic_type = "datetime"
        elif _looks_like_identifier(col, series):
            semantic_type = "identifier"
        elif series.nunique(dropna=True) <= max(20, int(0.05 * len(series))):
            semantic_type = "categorical"
        else:
            semantic_type = "text"

        schema[col] = {
            "dtype": dtype,
            "semantic_type": semantic_type,
            "null_count": int(series.isna().sum()),
            "unique_count": int(series.nunique(dropna=True)),
        }

    return schema


def _looks_like_datetime(series: pd.Series, sample_size: int = 20) -> bool:
    """Try parsing a sample of values as dates to catch string-typed dates."""
    sample = series.dropna().astype(str).head(sample_size)
    if sample.empty:
        return False
    try:
        parsed = pd.to_datetime(sample, errors="coerce")
        # If most of the sample parses successfully, treat as datetime.
        return parsed.notna().mean() > 0.8
    except Exception:
        return False


def _looks_like_identifier(col_name: str, series: pd.Series) -> bool:
    """Flag columns that are likely IDs (high cardinality + name hints)."""
    name_hint = any(k in col_name.lower() for k in ["id", "code", "key", "uuid"])
    high_cardinality = series.nunique(dropna=True) >= 0.9 * len(series)
    return name_hint and high_cardinality
