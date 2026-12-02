"""Hugging Face ZeroGPU inference provider using official gradio_client."""

import io
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image

from ..core.generation import prepare_condition_mask
from ..schemas import GenerationResult, ProvenanceMode
from ..utils import compute_bytes_sha256
from .base import (
    CONTRACT_VERSION,
    GenerationBatchResponse,
    GenerationError,
    GenerationRequest,
    InferenceProvider,
    ProviderStatus,
    ProviderType,
    validate_generation_request,
)


class HFZeroGPUProvider(InferenceProvider):
    """Calls a remote Hugging Face ZeroGPU Gradio Space via gradio_client."""

    provider_type = ProviderType.HF_ZEROGPU

    def __init__(
        self,
        space_id: str,
        hf_token: Optional[str] = None,
        timeout_s: float = 180.0,
    ):
        self.space_id = (space_id or "").strip()
        self.hf_token = (hf_token or "").strip() or None
        self.timeout_s = float(timeout_s)

    def check_availability(self) -> ProviderStatus:
        if not self.space_id:
            return ProviderStatus(
                provider=self.provider_type,
                available=False,
                stage="NOT_CONFIGURED",
                message="HF_SPACE_ID is not configured. Enter your Space ID (e.g. username/polypgen-zerogpu).",
                hardware="none",
            )

        # 1. Check Space lifecycle via HfApi (lightweight, no GPU allocation)
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=self.hf_token)
            rt = api.get_space_runtime(repo_id=self.space_id)
            stage = str(getattr(rt, "stage", "UNKNOWN"))
            hw = str(getattr(rt, "hardware", "unknown"))
            if stage in ("PAUSED", "STOPPED", "SLEEPING"):
                return ProviderStatus(
                    provider=self.provider_type,
                    available=False,
                    stage=stage,
                    message=f"Space '{self.space_id}' is {stage}. Start it with scripts/hf_space_control.py start.",
                    hardware=hw,
                )
            if stage not in ("RUNNING", "RUNNING_APP_STARTING"):
                return ProviderStatus(
                    provider=self.provider_type,
                    available=False,
                    stage=stage,
                    message=f"Space '{self.space_id}' is in stage '{stage}' (not RUNNING).",
                    hardware=hw,
                )
        except Exception as exc:
            return ProviderStatus(
                provider=self.provider_type,
                available=False,
                stage="UNREACHABLE",
                message=f"Cannot query Space runtime '{self.space_id}': {exc}",
                hardware="unknown",
            )

        # 2. Check /health endpoint via gradio_client (no GPU allocation)
        try:
            import httpx
            from gradio_client import Client

            client = Client(
                self.space_id,
                token=self.hf_token,
                verbose=False,
                httpx_kwargs={"timeout": httpx.Timeout(60.0, connect=30.0)},
            )
            health = client.predict(api_name="/health")
            if isinstance(health, dict) and health.get("status") != "READY":
                return ProviderStatus(
                    provider=self.provider_type,
                    available=False,
                    stage="MODEL_UNAVAILABLE",
                    message=f"Space running but model not ready: {health.get('error', 'unknown')}",
                    hardware=hw,
                )
            return ProviderStatus(
                provider=self.provider_type,
                available=True,
                stage="RUNNING",
                message=f"Space '{self.space_id}' READY (ckpt={str(health.get('checkpoint_sha256', ''))[:10]}...).",
                hardware=hw,
            )
        except Exception as exc:
            return ProviderStatus(
                provider=self.provider_type,
                available=False,
                stage="API_ERROR",
                message=f"Space health check failed: {exc}",
                hardware=hw,
            )

    def _decode_image_ref(self, ref: Any) -> np.ndarray:
        """Decode gradio_client image output (local filepath str or dict with 'path'/'url')."""
        if isinstance(ref, dict):
            path = ref.get("path") or ref.get("url")
        else:
            path = ref
        if not path:
            raise ValueError(f"Empty image reference from Gradio: {ref}")
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"))

    def run(
        self,
        req: GenerationRequest,
        status_callback: Optional[Callable[[str], None]] = None,
    ) -> GenerationBatchResponse:
        try:
            validate_generation_request(req)
        except Exception as exc:
            return GenerationBatchResponse(
                contract_version=CONTRACT_VERSION,
                provider=self.provider_type.value,
                error=GenerationError(code="INVALID_REQUEST", message=str(exc), provider=self.provider_type.value),
            )

        if not self.space_id:
            return GenerationBatchResponse(
                contract_version=CONTRACT_VERSION,
                provider=self.provider_type.value,
                error=GenerationError(
                    code="NOT_CONFIGURED",
                    message="HF_SPACE_ID is not configured.",
                    provider=self.provider_type.value,
                ),
            )

        import httpx
        from gradio_client import Client, handle_file

        def _is_transient_err(exc: Exception) -> bool:
            msg = str(exc).lower()
            return any(
                k in msg
                for k in ("timed out", "handshake", "ssl", "timeout", "remoteprotocolerror", "connection reset", "eof")
            )

        def _make_client() -> Client:
            return Client(
                self.space_id,
                token=self.hf_token,
                verbose=False,
                httpx_kwargs={"timeout": httpx.Timeout(120.0, connect=30.0)},
            )

        binary_u8, _ = prepare_condition_mask(req.mask, image_size=req.image_size)
        buf = io.BytesIO()
        Image.fromarray(binary_u8).save(buf, format="PNG")
        input_sha = compute_bytes_sha256(buf.getvalue())

        results: List[GenerationResult] = []
        last_timings: Dict[str, float] = {}

        with tempfile.TemporaryDirectory(prefix="polypgen_hf_") as tmpdir:
            mask_path = Path(tmpdir) / "mask.png"
            Image.fromarray(binary_u8).save(mask_path, format="PNG")

            ref_path: Optional[Path] = None
            if req.reference_image is not None:
                ref_path = Path(tmpdir) / "reference.png"
                Image.fromarray(req.reference_image).convert("RGB").save(ref_path, format="PNG")

            try:
                client = _make_client()
            except Exception as exc:
                return GenerationBatchResponse(
                    contract_version=CONTRACT_VERSION,
                    provider=self.provider_type.value,
                    error=GenerationError(
                        code="CONNECTION_FAILED",
                        message=f"Could not connect to Space '{self.space_id}': {exc}",
                        provider=self.provider_type.value,
                        retryable=True,
                    ),
                )

            t_all0 = time.perf_counter()
            for idx, seed in enumerate(req.seeds):
                capture = bool(req.capture_trace and req.recipe_id == "full_reverse_250")
                max_attempts = 3
                out_img_ref = out_trace_refs = meta = None
                t_submit = time.perf_counter()

                for attempt in range(1, max_attempts + 1):
                    try:
                        job = client.submit(
                            mask_image=handle_file(str(mask_path)),
                            seed=int(seed),
                            recipe_id=req.recipe_id,
                            capture_trace=capture,
                            reference_image=handle_file(str(ref_path)) if ref_path else None,
                            api_name="/generate",
                        )

                        t_submit = time.perf_counter()
                        while not job.done():
                            elapsed = time.perf_counter() - t_submit
                            if elapsed > self.timeout_s:
                                try:
                                    job.cancel()
                                except Exception:
                                    pass
                                return GenerationBatchResponse(
                                    contract_version=CONTRACT_VERSION,
                                    provider=self.provider_type.value,
                                    error=GenerationError(
                                        code="TIMEOUT",
                                        message=f"Remote ZeroGPU job timed out after {self.timeout_s:.0f}s (seed={seed}).",
                                        provider=self.provider_type.value,
                                        retryable=True,
                                    ),
                                )
                            if status_callback:
                                st_info = job.status()
                                q_msg = f"seed={seed} ({idx + 1}/{len(req.seeds)}) | status={st_info.code.value}"
                                if getattr(st_info, "rank", None) is not None:
                                    q_msg += f" | queue_pos={st_info.rank}"
                                status_callback(q_msg)
                            time.sleep(0.75)

                        out_img_ref, out_trace_refs, meta = job.result()
                        rgb_out = self._decode_image_ref(out_img_ref)
                        break
                    except Exception as exc:
                        is_trans = _is_transient_err(exc)
                        if is_trans and attempt < max_attempts:
                            if status_callback:
                                status_callback(
                                    f"seed={seed} | TLS/Network timeout, đang thử lại ({attempt}/{max_attempts - 1})..."
                                )
                            time.sleep(1.5 * attempt)
                            try:
                                client = _make_client()
                            except Exception:
                                pass
                            continue
                        return GenerationBatchResponse(
                            contract_version=CONTRACT_VERSION,
                            provider=self.provider_type.value,
                            error=GenerationError(
                                code="REMOTE_INFERENCE_ERROR",
                                message=str(exc),
                                provider=self.provider_type.value,
                                retryable=is_trans,
                            ),
                        )

                trace_frames: List[Tuple[np.ndarray, str]] = []
                if isinstance(out_trace_refs, list):
                    for item in out_trace_refs:
                        if isinstance(item, (list, tuple)) and len(item) == 2:
                            trace_frames.append((self._decode_image_ref(item[0]), str(item[1])))
                        elif isinstance(item, dict) and "image" in item:
                            trace_frames.append((self._decode_image_ref(item["image"]), str(item.get("caption", ""))))

                meta = meta if isinstance(meta, dict) else {}
                last_timings = {
                    "remote_sampling_ms": float(meta.get("sampling_ms", 0.0)),
                    "remote_serialization_ms": float(meta.get("serialization_ms", 0.0)),
                    "remote_total_ms": float(meta.get("total_ms", 0.0)),
                }

                results.append(
                    GenerationResult(
                        image=rgb_out,
                        mask=binary_u8,
                        seed=int(seed),
                        model_id=str(meta.get("model_id", req.model_id)),
                        checkpoint_sha256=str(meta.get("checkpoint_sha256", "unknown")),
                        input_sha256=input_sha,
                        latency_ms=float(meta.get("total_ms", (time.perf_counter() - t_submit) * 1000.0)),
                        device=f"hf_zerogpu ({meta.get('device_used', 'cuda')})",
                        provenance=ProvenanceMode.LIVE,
                        trace_frames=trace_frames,
                    )
                )

            last_timings["end_to_end_ms"] = round((time.perf_counter() - t_all0) * 1000.0, 2)

        return GenerationBatchResponse(
            contract_version=CONTRACT_VERSION,
            provider=self.provider_type.value,
            results=results,
            stage_timings_ms=last_timings,
        )
