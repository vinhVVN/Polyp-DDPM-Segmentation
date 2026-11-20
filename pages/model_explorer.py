"""Model Explorer (P1): Cosine diffusion schedule, UNet 28.45M architecture & pipeline contracts."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.layout import render_disclaimer, render_hero
from polypgen.utils import ensure_src_on_path


def main() -> None:
    render_hero(
        "Model Explorer",
        "Polyp-DDPM Cosine Diffusion Schedule (T=250), 28.45M UNet Architecture & Tensor Contracts",
    )

    ensure_src_on_path()
    from polyp_ddpm.models.diffusion import cosine_beta_schedule

    betas = cosine_beta_schedule(250)
    alphas = 1.0 - betas
    alphas_cumprod = np.cumprod(alphas)
    timesteps = np.arange(len(betas))

    st.markdown("### 1. 250-Step Cosine Beta Schedule (`cosine_beta_schedule(250)`)")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=timesteps, y=alphas_cumprod, name="alpha_bar_t (signal retention)", line=dict(color="#0F766E", width=2.5)))
    fig.add_trace(go.Scatter(x=timesteps, y=np.sqrt(1.0 - alphas_cumprod), name="sqrt(1 - alpha_bar_t) (noise scale)", line=dict(color="#F59E0B", width=2.5)))
    fig.add_trace(go.Scatter(x=timesteps, y=betas, name="beta_t (step variance)", line=dict(color="#64748B", dash="dot")))
    fig.update_layout(
        xaxis_title="Diffusion Timestep t (0 → 249)",
        yaxis_title="Schedule Value",
        height=380,
        margin=dict(l=20, r=20, t=30, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 2. Model Architectures & Exact Tensor Contracts")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Component": "Polyp-DDPM UNetModel (49k EMA)",
                    "Parameters": "28,448,963",
                    "Input Contract": "(B, 6, 256, 256): 3-ch noisy RGB [-1, 1] + 3-ch binary mask {-1, +1}",
                    "Output Contract": "(B, 3, 256, 256): predicted noise epsilon",
                    "Key Hyperparameters": "num_channels=64, num_res_blocks=2, attention_resolutions='16', channel_mult=(1,1,2,2,4,4)",
                },
                {
                    "Component": "full_reverse Sampler",
                    "Parameters": "250 steps",
                    "Input Contract": "Condition mask {-1, +1} + Gaussian noise N(0, I)",
                    "Output Contract": "RGB image [0, 1] (optional real trace at t=250,199,149,99,49,0)",
                    "Key Hyperparameters": "supports_free_mask=True, requires_reference=False",
                },
                {
                    "Component": "protected_reverse Sampler",
                    "Parameters": "120 steps",
                    "Input Contract": "Reference RGB [0, 1] + condition mask {-1, +1}",
                    "Output Contract": "Refined RGB [0, 1] with CIELAB chroma shift",
                    "Key Hyperparameters": "requires_reference=True (blocked on mask-only inputs)",
                },
                {
                    "Component": "UNet++ (ResNet34)",
                    "Parameters": "~26.1M",
                    "Input Contract": "(B, 3, 256, 256): RGB [0, 1] ImageNet-normalized",
                    "Output Contract": "(B, 1, 256, 256) logits -> sigmoid -> threshold 0.5",
                    "Key Hyperparameters": "encoder='resnet34', bilinear RGB, nearest-neighbor mask",
                },
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )

    render_disclaimer()


main()
