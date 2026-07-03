"""
test_quality_checks.py
------------------------
Basic unit tests for the audit engine. Run with: pytest

Having tests in a portfolio project signals to reviewers that you
write production-minded code, not just notebook scripts — this is
one of the small details that separates a resume-grade project from
a tutorial copy.
"""

import sys
import os
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.quality_checks import (
    missing_value_report,
    duplicate_report,
    outlier_report,
    type_consistency_check,
    schema_validation,
    run_full_audit,
)
from src.scorer import compute_quality_score


def make_test_df():
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "salary": [50000, 52000, 51000, 4000000, 49000],  # one extreme outlier
            "name": ["A", "B", None, "D", "D"],  # one null
            "mixed_col": ["10", "20", "abc", "40", "50"],  # mostly numeric
        }
    )


def test_missing_value_report():
    df = make_test_df()
    report = missing_value_report(df)
    assert report["name"]["null_count"] == 1
    assert report["id"]["null_count"] == 0


def test_duplicate_report_full_row():
    df = pd.DataFrame({"a": [1, 1, 2], "b": [1, 1, 2]})
    report = duplicate_report(df)
    assert report["full_row_duplicates"] == 1


def test_duplicate_report_key_subset():
    df = pd.DataFrame({"id": [1, 1, 2], "name": ["x", "y", "z"]})
    report = duplicate_report(df, subset=["id"])
    assert report["key_duplicates"] == 1


def test_outlier_report_detects_extreme_value():
    df = make_test_df()
    report = outlier_report(df, method="iqr")
    assert report["salary"]["outlier_count"] >= 1


def test_type_consistency_flags_mixed_column():
    df = make_test_df()
    report = type_consistency_check(df)
    assert report["mixed_col"]["likely_mixed_type"] is True


def test_schema_validation_detects_missing_and_extra_columns():
    df = pd.DataFrame({"a": [1], "b": [2]})
    result = schema_validation(df, expected_columns=["a", "c"])
    assert "c" in result["missing_columns"]
    assert "b" in result["unexpected_columns"]
    assert result["schema_match"] is False


def test_run_full_audit_returns_expected_keys():
    df = make_test_df()
    audit = run_full_audit(df)
    for key in ["row_count", "column_count", "missing_values", "duplicates", "outliers"]:
        assert key in audit


def test_score_is_between_0_and_100():
    df = make_test_df()
    audit = run_full_audit(df)
    score = compute_quality_score(audit)
    assert 0 <= score["overall_score"] <= 100
    assert score["grade"] in ["A", "B", "C", "D", "F"]
