"""Comprehensive unit & integration tests for UI/XAI/Trace/State contracts (Stage 7.1)."""

import io
import json
import zipfile
import numpy as np
import torch
import torch.nn as nn

from polypgen.core.generation import export_generation_zip
from polypgen.schemas import GenerationResult, ProvenanceMode, SegmentationResult
from polypgen.services.diffusion_trace import (
    compute_local_condition_sensitivity,
    inspect_condition_mask,
    tensor_to_display_rgb,
)
from polypgen.services.run_context import (
    CrossPageGenSample,
    build_gen_run_key,
    build_seg_run_key,
    display_to_model_coords,
    hash_array,
    model_to_orig_coords,
)
from polypgen.services.segmentation_trace import (
    build_seg_export_bundle,
    capture_feature_maps,
    inspect_pixel,
    inspect_preprocessing,
    suggest_boundary_zoom_roi,
)
from polypgen.services.segmentation_xai import (
    build_target_region_mask,
    compute_gradcam,
    compute_integrated_gradients,
)


class _TinySegModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU())
        self.decoder = nn.Sequential(nn.Conv2d(8, 4, 3, padding=1), nn.ReLU())
        self.head = nn.Conv2d(4, 1, 1)

    def forward(self, x):
        return self.head(self.decoder(self.encoder(x)))


class _TimedConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(6, 3, 3, padding=1)

    def forward(self, x, t):
        return self.conv(x)


class _TinyDiffusion(nn.Module):
    def __init__(self, image_size: int = 16, timesteps: int = 6):
        super().__init__()
        self.num_timesteps = timesteps
        self.image_size = image_size
        self.denoise_fn = _TimedConv()
        alphas = np.linspace(0.99, 0.85, timesteps, dtype=np.float32)
        alphas_cumprod = np.cumprod(alphas)
        alphas_cumprod_prev = np.append(1.0, alphas_cumprod[:-1]).astype(np.float32)
        betas = (1.0 - alphas).astype(np.float32)
        self.register_buffer("alphas_cumprod", torch.tensor(alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas_cumprod", torch.tensor(np.sqrt(1.0 / alphas_cumprod)))
        self.register_buffer("sqrt_recipm1_alphas_cumprod", torch.tensor(np.sqrt(1.0 / alphas_cumprod - 1.0)))
        self.register_buffer("posterior_mean_coef1", torch.tensor(betas * np.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)))
        self.register_buffer("posterior_mean_coef2", torch.tensor((1.0 - alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - alphas_cumprod)))
        pvar = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_log_variance_clipped", torch.tensor(np.log(np.maximum(pvar, 1e-20))))

    def q_sample(self, x_start, t, noise):
        a = self.alphas_cumprod[t].view(-1, 1, 1, 1)
        return a.sqrt() * x_start + (1.0 - a).sqrt() * noise

    def predict_start_from_noise(self, x_t, t, noise):
        c1 = self.sqrt_recip_alphas_cumprod[t].view(-1, 1, 1, 1)
        c2 = self.sqrt_recipm1_alphas_cumprod[t].view(-1, 1, 1, 1)
        return c1 * x_t - c2 * noise

    def q_posterior(self, x_start, x_t, t, c=None):
        m1 = self.posterior_mean_coef1[t].view(-1, 1, 1, 1)
        m2 = self.posterior_mean_coef2[t].view(-1, 1, 1, 1)
        lv = self.posterior_log_variance_clipped[t].view(-1, 1, 1, 1)
        return m1 * x_start + m2 * x_t, None, lv

    @torch.no_grad()
    def p_sample(self, x, t, condition_tensors=None, clip_denoised=True):
        eps = self.denoise_fn(torch.cat([x, condition_tensors], dim=1), t)
        x0 = self.predict_start_from_noise(x, t, eps)
        if clip_denoised:
            x0.clamp_(-1.0, 1.0)
        mean, _, lv = self.q_posterior(x0, x, t)
        noise = torch.randn_like(x)
        nz = (1 - (t == 0).float()).view(-1, 1, 1, 1)
        return mean + nz * (0.5 * lv).exp() * noise


class _TinyDiffusionTimed(_TinyDiffusion):
    pass


def test_content_hash_distinguishes_same_filename_and_ignores_threshold():
    img1 = np.zeros((32, 32, 3), dtype=np.uint8)
    img2 = np.ones((32, 32, 3), dtype=np.uint8) * 120
    k1 = build_seg_run_key(hash_array(img1), "unetpp_real_s42", "abc123")
    k2 = build_seg_run_key(hash_array(img2), "unetpp_real_s42", "abc123")
    assert k1 != k2
    # Threshold/alpha are not in seg run key -> no re-inference
    assert k1 == build_seg_run_key(hash_array(img1), "unetpp_real_s42", "abc123")


def test_generation_run_key_detects_mask_change():
    m1 = np.zeros((256, 256), dtype=np.uint8)
    m1[64:128, 64:128] = 255
    m2 = np.zeros((256, 256), dtype=np.uint8)
    m2[80:160, 80:160] = 255
    gk1 = build_gen_run_key(hash_array(m1), "polyp_ddpm_diffusion", "full_reverse_250", [42])
    gk2 = build_gen_run_key(hash_array(m2), "polyp_ddpm_diffusion", "full_reverse_250", [42])
    assert gk1 != gk2


def test_coordinate_mapping_desktop_mobile_letterbox():
    # Exact square 400x400 -> corners & center
    assert display_to_model_coords(0, 0, 400, 400, 256) == (0, 0)
    assert display_to_model_coords(399, 399, 400, 400, 256) == (255, 255)
    assert display_to_model_coords(200, 200, 400, 400, 256) == (128, 128)
    # Letterboxed 500x300 (scale=300/256, offset_x=100)
    assert display_to_model_coords(100, 0, 500, 300, 256) == (0, 0)
    assert display_to_model_coords(250, 150, 500, 300, 256) == (128, 128)
    # Map back to 512x512 original
    assert model_to_orig_coords(128, 128, 512, 512, 256) == (256, 256)


def test_pixel_inspector_matches_logits_and_sigmoid():
    logits = np.zeros((16, 16), dtype=np.float32)
    logits[4, 5] = 2.0
    prob = 1.0 / (1.0 + np.exp(-logits))
    res = SegmentationResult(
        prob_map=prob,
        pred_mask=(prob >= 0.5).astype(np.uint8),
        model_id="tiny",
        threshold=0.5,
        checkpoint_sha256="abc",
        input_sha256="def",
        latency_ms=1.0,
        device="cpu",
        logits=logits,
    )
    rgb = np.full((16, 16, 3), 100, dtype=np.uint8)
    info = inspect_pixel(res, 5, 4, rgb, threshold=0.5)
    assert abs(info["logit"] - 2.0) < 1e-6
    assert abs(info["prob"] - float(1.0 / (1.0 + np.exp(-2.0)))) < 1e-6
    assert info["pred_label"] == 1


def test_gradcam_ig_and_hook_cleanup():
    model = _TinySegModel()
    model.eval()
    w_before = [p.detach().clone() for p in model.parameters()]
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        logits_before = model(x).clone()

    pred_mask = np.zeros((32, 32), dtype=np.uint8)
    pred_mask[8:24, 8:24] = 1
    r_mask, r_desc = build_target_region_mask(pred_mask, "pred_polyp")

    g_res = compute_gradcam(model, x, "decoder", r_mask, r_desc, device="cpu")
    assert g_res.ok and g_res.cam_norm is not None
    assert len(model.decoder._forward_hooks) == 0
    assert len(model.decoder._backward_hooks) == 0

    # Empty R must fail gracefully without crashing
    empty_r = np.zeros((32, 32), dtype=np.uint8)
    r_empty, desc_empty = build_target_region_mask(empty_r, "pred_polyp")
    g_fail = compute_gradcam(model, x, "decoder", r_empty, desc_empty, device="cpu")
    assert not g_fail.ok

    # IG with blurred RGB baseline
    rgb = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
    ig_res = compute_integrated_gradients(model, rgb, x, r_mask, r_desc, steps=4, batch_size=2, device="cpu")
    assert ig_res.ok and ig_res.attr_signed is not None

    # Feature hooks cleanup
    caps = capture_feature_maps(model, x, "unetpp", layer_names=["encoder", "decoder"], max_channels=2)
    assert len(caps) == 2
    assert len(model.encoder._forward_hooks) == 0

    # Weights and logits unchanged
    for pb, pa in zip(w_before, model.parameters()):
        assert torch.allclose(pb, pa)
    with torch.no_grad():
        assert torch.allclose(logits_before, model(x))


def test_full_reverse_trace_preserves_output_and_x0_formula():
    from polyp_ddpm.generation.sampler import full_reverse

    diff = _TinyDiffusionTimed(image_size=16, timesteps=6)
    cond = torch.ones(1, 3, 16, 16)

    torch.manual_seed(999)
    out_plain, _ = full_reverse(diff, cond, seed=42, trace=False, return_trace_data=False)
    rng_after_plain = torch.rand(1).item()

    torch.manual_seed(999)
    out_trace, _, tdata = full_reverse(
        diff, cond, seed=42, trace=True, trace_timesteps=[5, 3, 0], return_trace_data=True
    )
    rng_after_trace = torch.rand(1).item()

    assert torch.allclose(out_plain, out_trace, atol=1e-5)
    assert abs(rng_after_plain - rng_after_trace) < 1e-7
    assert tdata["captured_timesteps"] == [5, 3, 0]
    assert len(tdata["all_previews"]) == 7  # 1 initial noise + 6 real updates
    assert tdata["all_previews"][0][1].startswith("Init")
    assert tdata["all_previews"][-1][1] == "t=0"

    rec0 = tdata["records"][0]
    abar = rec0["alpha_bar"]
    x0_check = (rec0["x_t"] - np.sqrt(1.0 - abar) * rec0["epsilon_pred"]) / np.sqrt(abar)
    assert np.allclose(rec0["x0_raw"], x0_check, atol=1e-5)
    assert rec0["x0_clipped"].min() >= -1.0 and rec0["x0_clipped"].max() <= 1.0


def test_protected_trace_and_condition_sensitivity():
    from polyp_ddpm.generation.sampler import protected_reverse

    diff = _TinyDiffusionTimed(image_size=32, timesteps=6)
    ref = torch.rand(1, 3, 32, 32)
    cond = torch.ones(1, 3, 32, 32) * -1.0
    cond[:, :, 8:24, 8:24] = 1.0

    out, ptrace = protected_reverse(
        diff, reference=ref, condition=cond, steps=4, seed=42, cfg={}, trace_timesteps=[3, 0], return_trace_data=True
    )
    assert out.shape == (1, 3, 32, 32)
    assert "protection_masks" in ptrace and "foreground" in ptrace["protection_masks"]
    assert len(ptrace["records"]) == 2
    assert len(ptrace["all_previews"]) == 5  # 1 partial init + 4 updates

    mask_u8 = np.zeros((32, 32), dtype=np.uint8)
    mask_u8[8:24, 8:24] = 255
    s_res = compute_local_condition_sensitivity(
        diff, ptrace["records"][0]["x_t"], 3, mask_u8, (8, 8, 24, 24), clamp_x0=False, device="cpu"
    )
    assert s_res.ok and s_res.signed_map is not None
    assert np.isfinite(s_res.signed_map).all()


def test_export_roundtrip_and_cross_page_contract():
    img = np.full((32, 32, 3), 128, dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:24, 8:24] = 255
    gen_res = GenerationResult(
        image=img,
        mask=mask,
        seed=42,
        model_id="polyp_ddpm_diffusion",
        checkpoint_sha256="deadbeef1234",
        input_sha256="cafebabe5678",
        latency_ms=100.0,
        device="cpu",
        provenance=ProvenanceMode.LIVE,
        run_id="run01",
    )
    zb, _ = export_generation_zip([gen_res], persist_to_disk=False, notes="demo note", summary_text="# Summary")
    with zipfile.ZipFile(io.BytesIO(zb), "r") as zf:
        names = set(zf.namelist())
        assert {"condition_mask.png", "synth_seed_42.png", "manifest.json", "run_summary.md"}.issubset(names)
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["notes"] == "demo note"
        assert "hf_" not in json.dumps(manifest)

    handoff = CrossPageGenSample(
        image=img,
        condition_mask=mask,
        seed=42,
        model_id="polyp_ddpm_diffusion",
        recipe_id="full_reverse_250",
        checkpoint_sha256="deadbeef1234",
        run_id="run01",
        provenance="LIVE",
        image_sha256=hash_array(img),
        mask_sha256=hash_array(mask),
    )
    assert handoff.condition_mask.shape == (32, 32)
    assert inspect_condition_mask(mask)["fg_pixels"] == 256
    assert tensor_to_display_rgb(np.zeros((3, 16, 16), dtype=np.float32), kind="noise")[0].shape == (16, 16, 3)
    assert suggest_boundary_zoom_roi((mask > 0).astype(np.uint8), box_size=16) is not None

    seg_res = SegmentationResult(
        prob_map=np.full((32, 32), 0.7, dtype=np.float32),
        pred_mask=np.ones((32, 32), dtype=np.uint8),
        model_id="unetpp_real_s42",
        threshold=0.5,
        checkpoint_sha256="abc",
        input_sha256="def",
        latency_ms=5.0,
        device="cpu",
    )
    szip, sjson, scsv = build_seg_export_bundle(img, seg_res, 0.5, img)
    assert len(szip) > 0 and "unetpp_real_s42" in sjson and "unetpp_real_s42" in scsv

    prep = inspect_preprocessing(img, image_size=256)
    assert prep["shape"] == (1, 3, 256, 256)
    assert prep["denormalized_rgb"].shape == (256, 256, 3)

    from components.image_viewer import make_signed_attribution_heatmap
    attr_outlier = np.full((32, 32), 0.05, dtype=np.float32)
    attr_outlier[0, 0] = 100.0
    hm_p99, p99_scale = make_signed_attribution_heatmap(attr_outlier, percentile_clip=99.0)
    assert p99_scale < 1.0
    assert hm_p99[16, 16, 0] > 200 and hm_p99[16, 16, 1] < 100  # clearly red, not washed out white
