"""DataTrust 2.0 — Self-Service Data Discovery, Quality & Knowledge Graph Workbench."""

import streamlit as st

st.set_page_config(
    page_title="DataTrust 2.0 — Intelligent Data Platform",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ DataTrust 2.0")
st.subheader("Intelligent Data Discovery, Quality & Knowledge Graph Platform")
st.info(
    "Repository scaffold initialized. Follow the incremental milestones in README.md to populate "
    "the Storage Engine, Metadata Graph, Anomaly Detector, and NL-to-SQL modules."
)
