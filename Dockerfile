# Hugging Face Spaces (Docker SDK) expects the container to listen on
# port 7860. This image works on both CPU and GPU Spaces — PyPI's default
# torch wheel ships with CUDA support and will use the GPU automatically
# when the Space's hardware provides one; app/model.py falls back to CPU
# otherwise (see get_device() in app/model.py).

FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

WORKDIR /code

# libgl1 is required by Pillow/opencv-style image codecs used transitively
# by diffusers on some platforms.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY static ./static

# LoRA weights are fetched at build or runtime — see README — rather than
# copied from the build context, to keep the image small.
RUN mkdir -p weights

EXPOSE 7860

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
