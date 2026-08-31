# Atelier — LoRA Image Generation

A small FastAPI app that serves a Stable Diffusion base model with a custom
LoRA style applied on top, plus a lightweight single-page UI for
prototyping designs before committing to production.

The included configuration is written generically; point `LORA_PATH` at
any `.safetensors` LoRA (for example, one trained on a fashion-design
dataset) to specialize the output — no code changes required.

## Project structure

```text
project/
├── app/
│   ├── main.py       # FastAPI app & endpoints
│   ├── model.py       # Model loader, LoRA applier, generation function
│   └── config.py       # Environment variable parsing (pydantic-settings)
├── static/
│   └── index.html     # Frontend interface
├── requirements.txt
├── Dockerfile
├── .env.example
└── README.md
```

## 1. Local development setup

**Requirements:** Python 3.10+, and ideally an NVIDIA GPU with CUDA
drivers (CPU works too, just much slower).

```bash
git clone <your-repo-url>
cd project

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# then edit .env — see the next section
```

Place your LoRA `.safetensors` file at the path you set in `LORA_PATH`
(default: `weights/lora.safetensors`), then run:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 7860
```

Open `http://localhost:7860` for the UI, or `http://localhost:7860/health`
to confirm the model loaded correctly.

## 2. Environment variable configuration

All configuration lives in `.env` (see `.env.example` for the full list
with defaults):

| Variable | Purpose |
|---|---|
| `BASE_MODEL_ID` | Hugging Face model id or local path for the base Stable Diffusion model |
| `LORA_PATH` | Path to the `.safetensors` LoRA file to fuse onto the base model |
| `LORA_SCALE` | Strength of the LoRA effect (typically `0.5`–`1.0`) |
| `DEVICE` | Force `cuda` or `cpu`; leave blank to auto-detect |
| `HF_TOKEN` | Only needed for gated/private Hugging Face repos |
| `DEFAULT_STEPS`, `DEFAULT_GUIDANCE`, `DEFAULT_WIDTH`, `DEFAULT_HEIGHT` | Defaults used when the client omits a field |
| `PORT` | Server port (`7860` matches Hugging Face Spaces' expectation) |

To swap in a different fine-tuned look, replace the file at `LORA_PATH`
(or point the variable at a new file) and restart the app — nothing else
needs to change.

### Fetching weights from the Hugging Face Hub

Large weight files (`.safetensors`, `.bin`, `.ckpt`) are excluded via
`.gitignore` — don't commit them. Instead, download them at setup or
container-build time:

```bash
pip install huggingface_hub
huggingface-cli download <your-username>/<your-lora-repo> \
  lora.safetensors --local-dir ./weights
```

Or, in Python:

```python
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id="<your-username>/<your-lora-repo>",
                 filename="lora.safetensors", local_dir="./weights")
```

## 3. API reference

**`POST /generate`**

```json
{
  "prompt": "an embroidered kaftan, flowing silhouette, studio lighting",
  "negative_prompt": "blurry, low quality",
  "num_inference_steps": 28,
  "guidance_scale": 7.5,
  "width": 512,
  "height": 512,
  "seed": 42
}
```

Returns `{"image_base64": "...", "seed": 42}`.

**`GET /health`** — returns whether the model has finished loading.

## 4. Deployment

### Primary target: Hugging Face Spaces (Docker SDK)

1. Create a new Space at huggingface.co/new-space, choosing **Docker** as
   the SDK, and pick GPU hardware if you need fast inference.
2. Add your Space as a git remote and push:

   ```bash
   git remote add space https://huggingface.co/spaces/<your-username>/<space-name>
   git push space main
   ```

   Alternatively, install the CLI and push weights or manage the repo
   directly:

   ```bash
   pip install huggingface_hub
   huggingface-cli login
   huggingface-cli upload <your-username>/<space-name> . . --repo-type=space
   ```

3. In the Space's **Settings → Variables and secrets**, set `BASE_MODEL_ID`,
   `LORA_PATH`, `LORA_SCALE`, and `HF_TOKEN` (if needed) to match your
   `.env`.
4. If your LoRA weights aren't baked into the image, either commit them to
   the Space repo via Git LFS or download them at container start (add a
   small fetch step to `Dockerfile` or an entrypoint script that calls
   `huggingface-cli download` before `uvicorn` starts).
5. The Space will build the `Dockerfile` and expose the app on port 7860
   automatically.

### Alternatives for higher throughput or persistent hosting

- **Modal** — good fit if you want serverless GPU functions with fast
  cold starts and pay-per-second billing; wrap `load_pipeline()` and
  `generate_image()` in a Modal `@app.function(gpu=...)`.
- **RunPod Serverless** — good fit for dedicated, always-warm GPU
  endpoints with more control over the underlying hardware.

Both can reuse `app/model.py` largely as-is — only the entrypoint changes.

### CPU fallback

`app/model.py` checks `torch.cuda.is_available()` at startup. If no GPU is
present, it logs a warning and runs on CPU automatically — no
configuration needed, though generation will take considerably longer.

## 5. Notes on concurrency

The `/generate` endpoint is guarded by an `asyncio.Lock`. A single GPU
with limited VRAM generally can't serve two generations at once; a
request that arrives while another is in flight receives an HTTP `429`
rather than silently queuing or crashing. For higher concurrency, run
multiple container replicas behind a load balancer instead of increasing
in-process parallelism.
