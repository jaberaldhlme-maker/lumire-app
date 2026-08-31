"""
Model loading and inference.

The pipeline is loaded exactly once (see `load_pipeline`, called from the
FastAPI lifespan handler in `main.py`) and reused across requests. LoRA
weights are applied on top of the base model at load time.
"""

import logging
import os
from typing import Optional

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
from PIL import Image

from .config import settings

logger = logging.getLogger("model")

_pipeline: Optional[StableDiffusionPipeline] = None
_device: Optional[str] = None


def get_device() -> str:
    """Resolve the compute device, honoring an explicit override first."""
    global _device
    if _device is not None:
        return _device

    if settings.device:
        _device = settings.device
    elif torch.cuda.is_available():
        _device = "cuda"
    else:
        logger.warning(
            "CUDA is not available - falling back to CPU. "
            "Image generation will be significantly slower."
        )
        _device = "cpu"
    return _device


def load_pipeline() -> StableDiffusionPipeline:
    """
    Load the base model once, apply LoRA weights on top, and move the
    pipeline to the appropriate device. Intended to run a single time at
    application startup.
    """
    global _pipeline

    device = get_device()
    dtype = torch.float16 if device == "cuda" else torch.float32

    logger.info("Loading base model '%s' on %s", settings.base_model_id, device)
    pipeline = StableDiffusionPipeline.from_pretrained(
        settings.base_model_id,
        torch_dtype=dtype,
        use_auth_token=settings.hf_token or None,
    )
    pipeline.scheduler = DPMSolverMultistepScheduler.from_config(pipeline.scheduler.config)

    if settings.lora_path and os.path.exists(settings.lora_path):
        logger.info("Applying LoRA weights from '%s'", settings.lora_path)
        pipeline.load_lora_weights(settings.lora_path)
        try:
            pipeline.fuse_lora(lora_scale=settings.lora_scale)
        except Exception as exc:  # pragma: no cover - depends on diffusers version
            logger.warning("Could not fuse LoRA weights (using them unfused): %s", exc)
    else:
        logger.warning(
            "No LoRA file found at '%s' - serving the base model only. "
            "Set LORA_PATH in .env to point at your .safetensors file.",
            settings.lora_path,
        )

    pipeline = pipeline.to(device)
    if device == "cuda":
        pipeline.enable_attention_slicing()

    _pipeline = pipeline
    logger.info("Pipeline ready.")
    return pipeline


def get_pipeline() -> Optional[StableDiffusionPipeline]:
    return _pipeline


def generate_image(
    prompt: str,
    negative_prompt: Optional[str] = None,
    num_inference_steps: int = 28,
    guidance_scale: float = 7.5,
    width: int = 512,
    height: int = 512,
    seed: Optional[int] = None,
) -> Image.Image:
    """Run a single text-to-image generation. Blocking / CPU-or-GPU bound -
    callers should run this in a thread executor, not on the event loop."""
    if _pipeline is None:
        raise RuntimeError("Model pipeline has not finished loading yet.")

    device = get_device()
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)

    result = _pipeline(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        width=width,
        height=height,
        generator=generator,
    )
    return result.images[0]
