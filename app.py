"""
app.py
-------
Streamlit front-end for the Automated Data Quality Auditor.

Run with:  streamlit run app.py

This is the file an HR reviewer or interviewer would interact with
directly — upload a dataset, get an instant data quality audit with
a confidence score, visual breakdown, and an AI-generated narrative
summary with remediation recommendations.
"""

import streamlit as st
import pandas as pd
import json
import sys
import os

sys.path.append(os.path.dirname(__file__))

from src.data_loader import load_data, infer_schema
from src.quality_checks import run_full_audit
from src.scorer import compute_quality_score
from src.ai_insights import generate_ai_summary


st.set_page_config(page_title="Automated Data Quality Auditor", page_icon="🔍", layout="wide")

st.title("🔍 Automated Data Quality Auditor")
st.caption(
    "Upload a dataset to get an instant, AI-assisted data quality audit — "
    "completeness, duplicates, outliers, type consistency, and a confidence score."
)

with st.sidebar:
    st.header("⚙️ Audit Settings")
    key_columns_input = st.text_input(
        "Key column(s) for duplicate check (comma-separated, optional)",
        placeholder="e.g. employee_id",
    )
    outlier_method = st.selectbox("Outlier detection method", ["iqr", "zscore"], index=0)
    api_key_input = st.text_input(
        "Anthropic API key (optional, enables AI narrative summary)",
        type="password",
        help="If left blank, a rule-based summary is shown instead. "
             "Get a key at https://console.anthropic.com",
    )
    st.markdown("---")
    st.markdown(
        "**Built by Dinesh Kumar**  \n"
        "[GitHub](https://github.com/Danedie04) · "
        "[LinkedIn](https://linkedin.com)"
    )

uploaded_file = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx", "xls"])

use_sample = st.button("Or try it with sample data →")

if use_sample:
    uploaded_file = "sample_data/sample_employees.csv"

if uploaded_file is not None:
    try:
        df = load_data(uploaded_file)
    except Exception as e:
        st.error(f"Could not read file: {e}")
        st.stop()

    st.success(f"Loaded dataset with **{len(df)} rows** and **{len(df.columns)} columns**.")

    with st.expander("📄 Preview raw data", expanded=False):
        st.dataframe(df.head(20), use_container_width=True)

    key_columns = (
        [c.strip() for c in key_columns_input.split(",") if c.strip()]
        if key_columns_input
        else None
    )

    with st.spinner("Running audit..."):
        audit = run_full_audit(df, key_columns=key_columns, outlier_method=outlier_method)
        score = compute_quality_score(audit)

    # ---- Top-level score ----
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Overall Score", f"{score['overall_score']}/100", score["grade"])
    col2.metric("Completeness", f"{score['dimension_scores']['completeness']}/100")
    col3.metric("Uniqueness", f"{score['dimension_scores']['uniqueness']}/100")
    col4.metric("Validity", f"{score['dimension_scores']['validity']}/100")

    st.markdown("---")

    # ---- Visual breakdown ----
    left, right = st.columns(2)

    with left:
        st.subheader("📊 Missing Values by Column")
        missing_df = pd.DataFrame(audit["missing_values"]).T
        missing_df = missing_df.sort_values("null_percentage", ascending=False)
        st.bar_chart(missing_df["null_percentage"])

    with right:
        st.subheader("🏆 Per-Column Confidence Score")
        col_scores = pd.Series(score["column_scores"]).sort_values()
        st.bar_chart(col_scores)

    st.subheader("🔁 Duplicate Records")
    st.json(audit["duplicates"])

    if audit["outliers"]:
        st.subheader("📈 Outliers (numeric columns)")
        st.dataframe(pd.DataFrame(audit["outliers"]).T, use_container_width=True)

    if audit["type_consistency"]:
        st.subheader("🧬 Type Consistency Issues")
        type_df = pd.DataFrame(audit["type_consistency"]).T
        flagged = type_df[type_df["likely_mixed_type"] == True]
        if not flagged.empty:
            st.warning(f"{len(flagged)} column(s) contain mixed/ambiguous data types.")
            st.dataframe(flagged, use_container_width=True)
        else:
            st.info("No mixed-type columns detected.")

    st.markdown("---")
    st.subheader("🤖 AI Audit Summary")
    with st.spinner("Generating summary..."):
        summary = generate_ai_summary(audit, score, api_key=api_key_input or None)
    st.markdown(summary)

    # ---- Downloadable report ----
    report = {"audit": audit, "score": score, "summary": summary}
    st.download_button(
        "⬇️ Download full report (JSON)",
        data=json.dumps(report, indent=2, default=str),
        file_name="data_quality_audit_report.json",
        mime="application/json",
    )
else:
    st.info("👆 Upload a file or click 'try it with sample data' to get started.")
