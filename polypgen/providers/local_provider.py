"""Local CPU and Local CUDA inference providers."""

import time
from typing import Any, Optional
import torch

from ..core.generation import generate, load_diffusion_model
from ..registry import get_model_info
from ..schemas import GenerationRecipe, ModelStatus
from .base import (
    ALLOWED_RECIPES,
    CONTRACT_VERSION,
    GenerationBatchResponse,
    GenerationError,
    GenerationRequest,
    InferenceProvider,
    ProviderStatus,
    ProviderType,
    validate_generation_request,
)


class LocalInferenceProvider(InferenceProvider):
    """Runs Polyp-DDPM locally on CPU or CUDA."""

    def __init__(self, device_mode: str = "cpu", cached_model: Optional[Any] = None):
        if device_mode not in ("cpu", "cuda"):
            raise ValueError(f"Invalid device_mode: {device_mode}")
        self.device_mode = device_mode
        self.provider_type = ProviderType.LOCAL_CUDA if device_mode == "cuda" else ProviderType.LOCAL_CPU
        self._cached_model = cached_model

    def check_availability(self) -> ProviderStatus:
        if self.device_mode == "cuda" and not torch.cuda.is_available():
            return ProviderStatus(
                provider=self.provider_type,
                available=False,
                stage="NO_CUDA",
                message="Local CUDA is not available on this machine (torch.cuda.is_available() == False).",
                hardware="none",
            )
        info = get_model_info("polyp_ddpm_diffusion", verify_hashes=False)
        if info is None or info.status != ModelStatus.AVAILABLE:
            return ProviderStatus(
                provider=self.provider_type,
                available=False,
                stage="MISSING_CHECKPOINT",
                message=info.status_reason if info else "polyp_ddpm_diffusion not registered.",
                hardware=self.device_mode,
            )
        hw = torch.cuda.get_device_name(0) if self.device_mode == "cuda" else f"CPU (PyTorch {torch.__version__})"
        return ProviderStatus(
            provider=self.provider_type,
            available=True,
            stage="READY",
            message=f"Local {self.device_mode.upper()} ready.",
            hardware=hw,
        )

    def run(self, req: GenerationRequest) -> GenerationBatchResponse:
        try:
            validate_generation_request(req)
        except Exception as exc:
            return GenerationBatchResponse(
                contract_version=CONTRACT_VERSION,
                provider=self.provider_type.value,
                error=GenerationError(code="INVALID_REQUEST", message=str(exc), provider=self.provider_type.value),
            )

        status = self.check_availability()
        if not status.available:
            return GenerationBatchResponse(
                contract_version=CONTRACT_VERSION,
                provider=self.provider_type.value,
                error=GenerationError(code=status.stage, message=status.message, provider=self.provider_type.value),
            )

        info = get_model_info(req.model_id, verify_hashes=False)
        if info is None or info.status != ModelStatus.AVAILABLE:
            return GenerationBatchResponse(
                contract_version=CONTRACT_VERSION,
                provider=self.provider_type.value,
                error=GenerationError(
                    code="MODEL_UNAVAILABLE",
                    message=info.status_reason if info else f"Unknown model {req.model_id}",
                    provider=self.provider_type.value,
                ),
            )

        t_load0 = time.perf_counter()
        diff = self._cached_model or load_diffusion_model(info, device=self.device_mode)
        load_ms = (time.perf_counter() - t_load0) * 1000.0

        recipe_cfg = ALLOWED_RECIPES[req.recipe_id]
        mode = "protected_reverse" if req.recipe_id == "protected_reverse_120" else "full_reverse"
        results = []
        t_sample0 = time.perf_counter()
        for idx, seed in enumerate(req.seeds):
            recipe = GenerationRecipe(
                model_id=req.model_id,
                mode=mode,
                seed=seed,
                image_size=req.image_size,
                capture_trace=(req.capture_trace and idx == 0 and mode == "full_reverse"),
                steps=recipe_cfg["steps"],
                reference_image=req.reference_image,
            )
            results.append(generate(req.mask, recipe, model_info=info, loaded_model=diff))
        sample_ms = (time.perf_counter() - t_sample0) * 1000.0

        return GenerationBatchResponse(
            contract_version=CONTRACT_VERSION,
            provider=self.provider_type.value,
            results=results,
            stage_timings_ms={"model_load_ms": round(load_ms, 2), "sampling_ms": round(sample_ms, 2)},
        )
