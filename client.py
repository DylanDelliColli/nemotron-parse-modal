"""Client for Nemotron Parse on Modal.

Usage:
    python client.py document.png
    python client.py document.pdf
    python client.py document.pdf -t markdown
"""

import base64
import os
import sys
from pathlib import Path

import httpx
import pymupdf
from dotenv import load_dotenv

load_dotenv()

# Modal endpoint URL — printed by `modal deploy serve.py`
BASE_URL = os.getenv("NEMOTRON_URL")

# Modal proxy auth (set these if you enable requires_proxy_auth)
MODAL_KEY = os.getenv("MODAL_KEY")
MODAL_SECRET = os.getenv("MODAL_SECRET")

# Task prompts from NVIDIA docs
TASKS = {
    # Full: bounding boxes + class labels + markdown + no-text detection
    "full": "</s><s><predict_bbox><predict_classes><output_markdown><predict_no_text_in_pic>",
    # Markdown only (faster, no spatial grounding)
    "markdown": "</s><s><output_markdown>",
}

MODEL_NAME = "nvidia/NVIDIA-Nemotron-Parse-v1.2"


def _parse_image(b64: str, mime: str, task: str, headers: dict[str, str]) -> str:
    """Send a single base64-encoded image to the endpoint and return the response text."""
    resp = httpx.post(
        f"{BASE_URL}/v1/chat/completions",
        json={
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": TASKS[task]},
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    ],
                }
            ],
            "max_tokens": 8994,
            "temperature": 0.0,
            "repetition_penalty": 1.1,
            "top_k": 1,
            "skip_special_tokens": False,
        },
        headers=headers,
        timeout=600,
        follow_redirects=True,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def parse_document(file_path: str, task: str = "full") -> str:
    if not BASE_URL:
        print("Set NEMOTRON_URL to your Modal endpoint URL.", file=sys.stderr)
        sys.exit(1)

    headers: dict[str, str] = {}
    if MODAL_KEY and MODAL_SECRET:
        headers["Modal-Key"] = MODAL_KEY
        headers["Modal-Secret"] = MODAL_SECRET

    ext = file_path.rsplit(".", 1)[-1].lower()

    if ext == "pdf":
        doc = pymupdf.open(file_path)
        pages = []
        for i, page in enumerate(doc):
            pix = page.get_pixmap()
            b64 = base64.b64encode(pix.tobytes("png")).decode()
            print(f"  Parsing page {i + 1}/{len(doc)}...")
            pages.append(_parse_image(b64, "image/png", task, headers))
        doc.close()
        return "\n\n---\n\n".join(pages)

    with open(file_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()

    mime_map = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "tiff": "image/tiff"}
    mime = mime_map.get(ext, "image/png")
    return _parse_image(b64, mime, task, headers)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Parse a document image via Nemotron Parse.")
    parser.add_argument("image", help="Path to the input image or PDF")
    parser.add_argument("-o", "--output", help="Output path (default: <image>.txt)")
    parser.add_argument("-t", "--task", choices=["full", "markdown"], default="full",
                        help="Parse mode (default: full)")
    args = parser.parse_args()

    result = parse_document(args.image, args.task)

    out_path = Path(args.output) if args.output else Path(args.image).with_suffix(".txt")
    out_path.write_text(result)
    print(f"Saved to {out_path}")
