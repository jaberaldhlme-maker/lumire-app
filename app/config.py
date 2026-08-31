"""
Centralized, environment-driven configuration.

All values can be overridden via a `.env` file (see `.env.example`) or real
environment variables. Nothing here is hardcoded so the base model and LoRA
weights can be swapped without touching application code.
"""

from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # --- Model configuration ---
    base_model_id: str = "runwayml/stable-diffusion-v1-5"
    lora_path: str = "./weights/lora.safetensors"
    lora_scale: float = 0.8
    hf_token: Optional[str] = None

    # "cuda", "cpu", or None to auto-detect at startup
    device: Optional[str] = None

    # --- Generation defaults (used when the client omits a field) ---
    default_steps: int = 28
    default_guidance: float = 7.5
    default_width: int = 512
    default_height: int = 512

    # --- Server ---
    port: int = 7860

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
