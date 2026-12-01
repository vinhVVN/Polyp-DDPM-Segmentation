"""PolypGen Research Studio — Main Streamlit Entrypoint."""

import streamlit as st

from components.layout import DISCLAIMER_TEXT, inject_studio_css
from polypgen.utils import detect_compute_device

st.set_page_config(
    page_title="Polyp-DDPM Research Studio",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_studio_css()

pages = [
    st.Page("pages/overview.py", title="Overview", icon="🏠", default=True),
    st.Page("pages/segmentation_lab.py", title="Segmentation Lab", icon="🩺"),
    st.Page("pages/generative_studio.py", title="Generative Studio", icon="🧬"),
    st.Page("pages/research_evidence.py", title="Research Evidence", icon="📊"),
    st.Page("pages/dataset_factory.py", title="Dataset Factory", icon="🗂️"),
    st.Page("pages/model_explorer.py", title="Model Explorer", icon="🧠"),
]

with st.sidebar:
    st.markdown("### Polyp-DDPM Research Studio")
    device, device_desc = detect_compute_device()
    mode_label = "LIVE_GPU" if device == "cuda" else "CPU SHOWCASE"
    st.caption(f"Runtime: **{mode_label}**")
    st.caption(device_desc)
    st.divider()
    st.caption(DISCLAIMER_TEXT)

nav = st.navigation(pages)
nav.run()
