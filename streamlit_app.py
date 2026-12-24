"""Entry point: streamlit run streamlit_app.py"""

import streamlit as st

from app import page_about, page_artifact_demo, page_explorer, page_overview, page_stats

st.set_page_config(page_title="SSVEP artifact bench", layout="wide")
st.navigation(
    [
        st.Page(page_overview.render, title="Overview", url_path="overview", default=True),
        st.Page(page_explorer.render, title="Explorer", url_path="explorer"),
        st.Page(page_artifact_demo.render, title="Break a trial", url_path="demo"),
        st.Page(page_stats.render, title="Statistics", url_path="statistics"),
        st.Page(page_about.render, title="About and limits", url_path="about"),
    ]
).run()
