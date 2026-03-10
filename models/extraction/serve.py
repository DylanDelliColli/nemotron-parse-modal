"""Qwen2.5-7B-Instruct — invoice field extraction via vLLM on Modal.

Text-only endpoint for structured JSON extraction from OCR output.

Deploy:  modal deploy models/extraction/serve.py
Dev:     modal serve models/extraction/serve.py
Test:    modal run models/extraction/serve.py
"""

from pathlib import Path

import modal

_DIR = Path(__file__).resolve().parent

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
ADAPTER_NAME = "invoice-extraction-v1"
ADAPTER_PATH = f"/adapters/{ADAPTER_NAME}"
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

# --- Persistent volumes (model weights + compilation cache + LoRA adapters) ---
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)
adapter_vol = modal.Volume.from_name("lora-adapters", create_if_missing=True)

app = modal.App("qwen-extraction")


@app.function(
    image=vllm_image,
    gpu="A10G",
    scaledown_window=5 * MINUTES,
    timeout=10 * MINUTES,
    volumes={
        "/root/.cache/huggingface": hf_cache,
        "/root/.cache/vllm": vllm_cache,
        "/adapters": adapter_vol,
    },
)
@modal.concurrent(max_inputs=8)
@modal.web_server(port=VLLM_PORT, startup_timeout=10 * MINUTES, requires_proxy_auth=True)
def serve():
    import os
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

    # Enable LoRA if a trained adapter exists
    if os.path.exists(f"{ADAPTER_PATH}/adapter_config.json"):
        cmd += [
            "--enable-lora",
            "--lora-modules", f"{ADAPTER_NAME}={ADAPTER_PATH}",
            "--max-lora-rank", "16",
        ]
        print(f"LoRA adapter enabled: {ADAPTER_NAME}")
    else:
        print(f"No adapter found at {ADAPTER_PATH}, serving base model only")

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
