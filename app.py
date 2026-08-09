from __future__ import annotations

import streamlit as st


st.set_page_config(
    page_title="Lendable Portfolio Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

portfolio_page = st.Page(
    "portfolio_app.py",
    title="Portfolio Intelligence",
    icon=":material/analytics:",
    default=True,
)
verification_page = st.Page(
    "verified_reports_app.py",
    title="Verified Reports",
    icon=":material/fact_check:",
    url_path="verified-reports",
    visibility="hidden",
)

navigation = st.navigation(
    [portfolio_page, verification_page],
    position="hidden",
)
navigation.run()
