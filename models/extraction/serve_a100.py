"""Qwen2.5-14B-Instruct — invoice field extraction via vLLM on Modal (A100).

Text-only endpoint for structured JSON extraction from OCR output.
Larger model on A100-40GB for improved extraction quality.

Deploy:  modal deploy models/extraction/serve_a100.py
Dev:     modal serve models/extraction/serve_a100.py
Test:    modal run models/extraction/serve_a100.py
"""

from pathlib import Path

import modal

_DIR = Path(__file__).resolve().parent

MODEL_NAME = "Qwen/Qwen2.5-14B-Instruct"
VLLM_PORT = 8000
MINUTES = 60

# --- Container image (vLLM 0.14.1) ---
vllm_image = (
    modal.Image.from_dockerfile(str(_DIR / "Dockerfile"))
    .entrypoint([])
    .run_commands(
        # Modal's setup downgrades typing_extensions & protobuf — fix them
        "find / -name 'typing_extensions*' -not -path '*/src/*' 2>/dev/null -delete || true",
        "pip install --force-reinstall --no-deps 'typing_extensions==4.15.0' 'protobuf>=6.30.0,<7'",
        "python3 -c \"import typing_extensions; print(typing_extensions.__file__)\"",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

# --- Persistent volumes (model weights + compilation cache) ---
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)

app = modal.App("qwen-extraction-a100")


@app.function(
    image=vllm_image,
    gpu="A100-40GB",
    scaledown_window=5 * MINUTES,
    timeout=10 * MINUTES,
    volumes={
        "/root/.cache/huggingface": hf_cache,
        "/root/.cache/vllm": vllm_cache,
    },
)
@modal.concurrent(max_inputs=8)
@modal.web_server(port=VLLM_PORT, startup_timeout=10 * MINUTES, requires_proxy_auth=True)
def serve():
    import subprocess

    cmd = [
        "vllm",
        "serve",
        MODEL_NAME,
        "--dtype", "bfloat16",
        "--max-num-seqs", "8",
        "--max-model-len", "32768",
        "--host", "0.0.0.0",
        "--port", str(VLLM_PORT),
    ]

    print("Starting vLLM:", " ".join(cmd))
    subprocess.Popen(cmd)


@app.local_entrypoint()
async def test():
    """Quick health check after deploy."""
    import aiohttp

    url = await serve.get_web_url.aio()
    timeout = aiohttp.ClientTimeout(total=10 * MINUTES)

    async with aiohttp.ClientSession(base_url=url, timeout=timeout) as session:
        print(f"Waiting for server at {url} ...")
        async with session.get("/health") as resp:
            assert resp.status == 200
        print("Server is healthy.")

        async with session.get("/v1/models") as resp:
            data = await resp.json()
            print("Models:", [m["id"] for m in data["data"]])
