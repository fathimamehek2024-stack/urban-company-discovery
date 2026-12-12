"""Streamlit dashboard entrypoint for the Urban Company AI Discovery Engine."""

import sys
from pathlib import Path

import streamlit as st

# Ensure project root is importable when running `streamlit run app/dashboard.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402
from schemas import TABLE_SCHEMAS  # noqa: E402

st.set_page_config(
    page_title="Urban Company Discovery Engine",
    layout="wide",
)

st.title("Urban Company — 90-Day Repeat Booking Discovery Engine")
st.caption(f"Dataset version: `{config.DATASET_VERSION}` | Random seed: `{config.RANDOM_SEED}`")

st.info(
    "Project scaffold initialized. Connect ingestion, extraction, evaluation, and "
    "opportunity-sizing outputs under `data/` to populate this dashboard."
)

with st.expander("Configured Categories & Sources"):
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Categories")
        st.write(config.CATEGORIES)
    with col2:
        st.subheader("Sources")
        st.write(config.SOURCES)

with st.expander("Data Model Tables"):
    for name, cols in TABLE_SCHEMAS.items():
        st.markdown(f"**`{name}`**: {', '.join(cols.keys())}")
