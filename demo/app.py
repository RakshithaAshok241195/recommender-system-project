"""Interactive demo of the recommender. Start it with: streamlit run app.py"""
import streamlit as st

from build_page import build_page

st.set_page_config(page_title="Recommender system, TikTok inspired", layout="wide")
st.markdown(
    """<style>
    .stApp {background: #fafafa}
    header, footer, [data-testid="stToolbar"] {display: none !important}
    iframe {height: 100vh !important; display: block}
    [data-testid="stMain"] {overflow: hidden}
    [data-testid="stMarkdown"], [data-testid="stElementContainer"]:has(style) {display: none}
    .block-container {padding: 0 !important; max-width: 100% !important}
    </style>""",
    unsafe_allow_html=True,
)
st.iframe(build_page(), height=700)
