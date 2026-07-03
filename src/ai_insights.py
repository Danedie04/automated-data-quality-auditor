"""
ai_insights.py
-----------------
This is the "AI" layer that differentiates this project from a plain
pandas script. Instead of just dumping numbers, it asks Claude to read
the structured audit results and write a short, decision-ready summary
in plain English — the kind of write-up a data auditing analyst would
actually hand to a manager: what's wrong, how serious it is, and what
to fix first.

Design choice: the function is built to degrade gracefully. If no API
key is configured, it falls back to a rule-based summary generator so
the app still works end-to-end (important for a live demo / portfolio
piece where you can't always guarantee API credits are available).
"""

from __future__ import annotations

import os
from typing import Dict, Any, Optional


def generate_ai_summary(
    audit: Dict[str, Any],
    score: Dict[str, Any],
    api_key: Optional[str] = None,
    model: str = "claude-sonnet-4-6",
) -> str:
    """
    Generate a narrative audit summary using Claude. Falls back to a
    deterministic, rule-based summary if no API key is available so
    the app never breaks for a viewer without credentials.

    Args:
        audit: Raw audit results from quality_checks.run_full_audit().
        score: Output of scorer.compute_quality_score().
        api_key: Anthropic API key. Defaults to the ANTHROPIC_API_KEY
                 environment variable if not passed explicitly.
        model: Which Claude model to call.

    Returns:
        A markdown-formatted summary string.
    """
    api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")

    if not api_key:
        return _fallback_summary(audit, score)

    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)

        prompt = _build_prompt(audit, score)

        response = client.messages.create(
            model=model,
            max_tokens=600,
            messages=[{"role": "user", "content": prompt}],
        )

        # Extract text content from the response blocks.
        text_blocks = [block.text for block in response.content if block.type == "text"]
        return "\n".join(text_blocks).strip()

    except Exception as exc:
        # Never let an AI/API failure crash the audit — degrade gracefully.
        fallback = _fallback_summary(audit, score)
        return f"_(AI summary unavailable: {exc}. Showing rule-based summary instead.)_\n\n{fallback}"


def _build_prompt(audit: Dict[str, Any], score: Dict[str, Any]) -> str:
    worst_columns = sorted(score["column_scores"].items(), key=lambda kv: kv[1])[:5]

    return f"""You are a senior data auditor reviewing a dataset quality report.
Write a concise, plain-English summary (under 200 words) for a non-technical
stakeholder, covering:
1. Overall data health (use the grade and score below)
2. The 2-3 most serious issues and which columns they affect
3. One concrete, prioritized recommendation for what to fix first

Do not repeat raw numbers excessively — interpret them.

Overall score: {score['overall_score']}/100 (Grade {score['grade']})
Dimension scores: {score['dimension_scores']}
Row count: {audit['row_count']}, Column count: {audit['column_count']}
Worst-performing columns: {worst_columns}
Duplicate rows: {audit['duplicates'].get('full_row_duplicates', 0)}
"""


def _fallback_summary(audit: Dict[str, Any], score: Dict[str, Any]) -> str:
    """
    Deterministic, no-API-key-required summary so the tool is always
    demoable. Good engineering practice: external AI calls should
    never be a single point of failure for a portfolio project.
    """
    worst_columns = sorted(score["column_scores"].items(), key=lambda kv: kv[1])[:3]
    worst_list = ", ".join(f"`{c}` ({s}/100)" for c, s in worst_columns) or "none flagged"

    dupes = audit["duplicates"].get("full_row_duplicates", 0)

    lines = [
        f"**Overall Data Quality Score: {score['overall_score']}/100 (Grade {score['grade']})**",
        "",
        f"This dataset has {audit['row_count']} rows across {audit['column_count']} columns.",
        f"Lowest-confidence columns: {worst_list}.",
        f"Detected {dupes} fully duplicated row(s).",
        "",
        "**Recommendation:** Start remediation with the lowest-scoring columns above — "
        "they contribute the most to the overall score deduction. Re-run the audit after "
        "cleanup to confirm improvement.",
        "",
        "_(This is a rule-based summary. Set the ANTHROPIC_API_KEY environment variable "
        "to enable AI-generated narrative summaries.)_",
    ]
    return "\n".join(lines)
