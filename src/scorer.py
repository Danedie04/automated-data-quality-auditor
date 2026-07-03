"""
scorer.py
----------
Converts the raw audit results from quality_checks.py into a single,
human-readable "Data Quality Confidence Score" (0-100), plus a
per-column breakdown. This is the number a non-technical reviewer
(e.g. an HR panelist or a hiring manager) can glance at and understand
instantly — which is exactly the kind of "business impact" framing
that makes a project resume-worthy instead of just a tutorial exercise.

Scoring approach:
    Start at 100 and deduct weighted penalties per issue found.
    Weights are configurable so the tool can be tuned per use case
    (e.g. financial data audits may weight duplicates more heavily
    than a marketing dataset would).
"""

from __future__ import annotations

from typing import Dict, Any


DEFAULT_WEIGHTS = {
    "missing_values": 0.35,
    "duplicates": 0.25,
    "outliers": 0.20,
    "type_consistency": 0.20,
}


def compute_quality_score(audit: Dict[str, Any], weights: Dict[str, float] = None) -> Dict[str, Any]:
    """
    Compute an overall 0-100 quality score plus per-dimension sub-scores.

    Args:
        audit: The dict returned by quality_checks.run_full_audit().
        weights: Optional override for dimension weights. Must sum to 1.0.

    Returns:
        {
            "overall_score": float,
            "grade": str,            # A/B/C/D/F letter grade
            "dimension_scores": {...},
            "column_scores": {...}   # per-column 0-100 score
        }
    """
    weights = weights or DEFAULT_WEIGHTS
    row_count = max(audit.get("row_count", 1), 1)

    # --- Completeness sub-score ---
    missing = audit.get("missing_values", {})
    avg_null_pct = (
        sum(v["null_percentage"] for v in missing.values()) / len(missing)
        if missing else 0.0
    )
    completeness_score = max(0.0, 100 - avg_null_pct * 2)  # 2x penalty multiplier

    # --- Uniqueness sub-score ---
    dupes = audit.get("duplicates", {})
    dupe_pct = dupes.get("full_row_duplicate_percentage", 0.0)
    uniqueness_score = max(0.0, 100 - dupe_pct * 3)  # duplicates penalized harder

    # --- Validity sub-score (outliers) ---
    outliers = audit.get("outliers", {})
    avg_outlier_pct = (
        sum(v["outlier_percentage"] for v in outliers.values()) / len(outliers)
        if outliers else 0.0
    )
    validity_score = max(0.0, 100 - avg_outlier_pct * 1.5)

    # --- Consistency sub-score ---
    type_check = audit.get("type_consistency", {})
    mixed_type_cols = sum(1 for v in type_check.values() if v.get("likely_mixed_type"))
    total_object_cols = max(len(type_check), 1)
    consistency_score = max(0.0, 100 - (mixed_type_cols / total_object_cols) * 100)

    dimension_scores = {
        "completeness": round(completeness_score, 1),
        "uniqueness": round(uniqueness_score, 1),
        "validity": round(validity_score, 1),
        "consistency": round(consistency_score, 1),
    }

    overall = (
        dimension_scores["completeness"] * weights["missing_values"]
        + dimension_scores["uniqueness"] * weights["duplicates"]
        + dimension_scores["validity"] * weights["outliers"]
        + dimension_scores["consistency"] * weights["type_consistency"]
    )

    return {
        "overall_score": round(overall, 1),
        "grade": _score_to_grade(overall),
        "dimension_scores": dimension_scores,
        "column_scores": _per_column_scores(audit),
    }


def _score_to_grade(score: float) -> str:
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 60:
        return "D"
    return "F"


def _per_column_scores(audit: Dict[str, Any]) -> Dict[str, float]:
    """
    Roll up a simple per-column score from null percentage and outlier
    percentage (where applicable), so the dashboard can highlight the
    worst-offending columns to investigate first.
    """
    missing = audit.get("missing_values", {})
    outliers = audit.get("outliers", {})
    type_check = audit.get("type_consistency", {})

    all_cols = set(missing.keys()) | set(outliers.keys()) | set(type_check.keys())
    scores = {}

    for col in all_cols:
        penalty = 0.0
        if col in missing:
            penalty += missing[col]["null_percentage"] * 1.5
        if col in outliers:
            penalty += outliers[col]["outlier_percentage"] * 1.0
        if col in type_check and type_check[col].get("likely_mixed_type"):
            penalty += 20

        scores[col] = round(max(0.0, 100 - penalty), 1)

    return scores
