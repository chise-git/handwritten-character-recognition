"""Menampilkan web demo (docs/index.html) di Streamlit. Model berjalan di browser."""
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Tebak Tulisan Tangan", page_icon="✏️")
st.iframe(Path(__file__).parent / "docs" / "index.html", height=720)
