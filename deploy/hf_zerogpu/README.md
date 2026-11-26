---
title: PolypGen ZeroGPU Inference
emoji: 🔬
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: "5.23.3"
python_version: "3.12"
app_file: app.py
pinned: false
---

# PolypGen ZeroGPU Inference Service

Lightweight Gradio + Hugging Face ZeroGPU inference backend for **Polyp-DDPM** (28.45M UNet, 250-step cosine diffusion).

- **Research & Educational Use Only** — Not for clinical diagnosis.
- **Required Space Variable / Secret:**
  - `HF_MODEL_REPO_ID`: Hugging Face Model Repository containing `polyp_ddpm_diffusion.pt`
  - `HF_TOKEN` (Secret, required if the model repository is private)
  - `HF_MODEL_REVISION` (optional, default `main`)
  - `HF_ZEROGPU_DURATION` (optional, default `90` seconds)
