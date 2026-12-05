"""PolypGen Research Studio — Main Streamlit Entrypoint."""

import logging

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from components.layout import DISCLAIMER_TEXT, inject_studio_css
from polypgen.cloud_assets import load_cloud_assets
from polypgen.utils import cloud_asset_root, detect_compute_device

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

@st.cache_resource(show_spinner="?ang chu?n b? d? li?u v? checkpoint cho demo...")
def _load_deployment_assets(repo_id: str, token: str, revision: str):
    return load_cloud_assets(repo_id, token, revision)


nav = st.navigation(pages)
asset_root = None
try:
    repo_id = st.secrets.get("POLYPGEN_ASSET_REPO", "")
except StreamlitSecretNotFoundError:
    repo_id = ""
if repo_id:
    try:
        asset_root = _load_deployment_assets(
            repo_id,
            st.secrets["POLYPGEN_ASSET_TOKEN"],
            st.secrets.get("POLYPGEN_ASSET_REVISION", "main"),
        )
    except Exception as exc:
        logging.getLogger(__name__).warning("Cloud asset bundle unavailable (%s)", type(exc).__name__)
        st.warning("Ch?a t?i ???c dataset v? checkpoint t? kho l?u tr? c?a demo.")

asset_context = cloud_asset_root.set(asset_root)
try:
    nav.run()
finally:
    cloud_asset_root.reset(asset_context)
