"""
FastAPI application entrypoint.

- Loads the model pipeline exactly once on startup (lifespan handler).
- Serves the single-page frontend from /static.
- Exposes POST /generate and GET /health.
- Uses an asyncio.Lock to serialize generation requests, since a single
  GPU with limited VRAM typically cannot handle concurrent generations.
"""

import asyncio
import base64
import io
import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import settings
from .model import generate_image, get_pipeline, load_pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("main")

# Serializes access to the GPU/pipeline across concurrent requests.
generation_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Startup: loading model pipeline (this can take a while)...")
    loop = asyncio.get_event_loop()
    # Loading is CPU/GPU-bound and blocking - keep it off the event loop.
    await loop.run_in_executor(None, load_pipeline)
    logger.info("Startup complete.")
    yield
    logger.info("Shutting down.")


app = FastAPI(title="LoRA Image Generation API", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Main text prompt")
    negative_prompt: Optional[str] = Field(default=None, description="What to avoid")
    num_inference_steps: int = Field(default=settings.default_steps, ge=1, le=150)
    guidance_scale: float = Field(default=settings.default_guidance, ge=0, le=30)
    width: int = Field(default=settings.default_width, ge=64, le=1536)
    height: int = Field(default=settings.default_height, ge=64, le=1536)
    seed: Optional[int] = Field(default=None, description="Set for reproducible output")


class GenerateResponse(BaseModel):
    image_base64: str
    seed: Optional[int] = None


@app.get("/")
async def root():
    return FileResponse("static/index.html")


@app.get("/health")
async def health():
    pipeline = get_pipeline()
    return {
        "status": "ok" if pipeline is not None else "loading",
        "model_loaded": pipeline is not None,
        "base_model_id": settings.base_model_id,
    }


@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest):
    if get_pipeline() is None:
        raise HTTPException(
            status_code=503,
            detail="Model is still loading. Please retry in a few seconds.",
        )

    if generation_lock.locked():
        raise HTTPException(
            status_code=429,
            detail="Another generation is already running. Please wait and retry.",
        )

    async with generation_lock:
        try:
            loop = asyncio.get_event_loop()
            image = await loop.run_in_executor(
                None,
                lambda: generate_image(
                    prompt=request.prompt,
                    negative_prompt=request.negative_prompt,
                    num_inference_steps=request.num_inference_steps,
                    guidance_scale=request.guidance_scale,
                    width=request.width,
                    height=request.height,
                    seed=request.seed,
                ),
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except Exception as exc:  # noqa: BLE001 - surface generation failures clearly
            logger.exception("Generation failed")
            raise HTTPException(status_code=500, detail=f"Generation failed: {exc}")

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return GenerateResponse(image_base64=encoded, seed=request.seed)
