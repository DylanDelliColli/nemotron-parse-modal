"""Client for Nemotron Parse / FireRed-OCR / Nanonets-OCR2 / PaddleOCR-VL / Chandra on Modal.

Usage:
    python client.py document.png
    python client.py document.pdf -m firered
    python client.py document.pdf -m nanonets --format md
    python client.py document.pdf -m paddleocr --task table --format md
    python client.py document.pdf -m chandra --format md
    python client.py document.pdf -m firered --format html
"""

import asyncio
import base64
import os
import sys
from pathlib import Path

import httpx
import pymupdf
from dotenv import load_dotenv

from models.firered.formatting import format_firered_output
from models.nanonets.formatting import format_nanonets_output
from models.nemotron.formatting import format_nemotron_output
from models.paddleocr.formatting import format_paddleocr_output
from models.chandra.formatting import format_chandra_output

load_dotenv()

MODAL_KEY = os.getenv("MODAL_KEY")
MODAL_SECRET = os.getenv("MODAL_SECRET")

MODELS = {
    "nemotron": {
        "url_env": "NEMOTRON_URL",
        "model_name": "nvidia/NVIDIA-Nemotron-Parse-v1.2",
        "tasks": {
            "full": "</s><s><predict_bbox><predict_classes><output_markdown><predict_no_text_in_pic>",
            "markdown": "</s><s><output_markdown>",
        },
        "default_task": "full",
        "max_tokens": 8994,
        "extra_body": {
            "repetition_penalty": 1.1,
            "top_k": 1,
            "skip_special_tokens": False,
        },
    },
    "firered": {
        "url_env": "FIRERED_URL",
        "model_name": "FireRedTeam/FireRed-OCR",
        "tasks": {
            "default": (
                "You are an AI assistant specialized in converting PDF images to Markdown format. "
                "Please follow these instructions for the conversion:\n\n"
                "1. Text Processing:\n"
                "- Accurately recognize all text content in the PDF image without guessing or inferring.\n"
                "- Convert the recognized text into Markdown format.\n"
                "- Maintain the original document structure, including headings, paragraphs, lists, etc.\n\n"
                "2. Mathematical Formula Processing:\n"
                "- Convert all mathematical formulas to LaTeX format.\n"
                "- Enclose inline formulas with \\( \\). For example: This is an inline formula \\( E = mc^2 \\)\n"
                "- Enclose block formulas with \\[ \\]. For example: \\[ \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a} \\]\n\n"
                "3. Table Processing:\n"
                "- Convert tables to HTML format.\n"
                "- Wrap the entire table with <table> and </table>.\n\n"
                "4. Figure Handling:\n"
                "- Ignore figures content in the PDF image. Do not attempt to describe or convert images.\n\n"
                "5. Output Format:\n"
                "- Ensure the output Markdown document has a clear structure with appropriate line breaks between elements.\n"
                "- For complex layouts, try to maintain the original document's structure and format as closely as possible.\n\n"
                "Please strictly follow these guidelines to ensure accuracy and consistency in the conversion. "
                "Your task is to accurately convert the content of the PDF image into Markdown format "
                "without adding any extra explanations or comments."
            ),
        },
        "default_task": "default",
        "max_tokens": 8192,
        "extra_body": {},
    },
    "nanonets": {
        "url_env": "NANONETS_URL",
        "model_name": "nanonets/Nanonets-OCR2-3B",
        "tasks": {
            "default": (
                "Extract the text from the above document as if you were reading it naturally. "
                "Return the tables in html format. Return the equations in LaTeX representation. "
                "If there is an image in the document and image caption is not present, add a small "
                "description of the image inside the <img></img> tag; otherwise, add the image caption "
                "inside <img></img>. Watermarks should be wrapped in brackets. "
                "Ex: <watermark>OFFICIAL COPY</watermark>. Page numbers should be wrapped in brackets. "
                "Ex: <page_number>14</page_number> or <page_number>9/22</page_number>. "
                "Prefer using \u2610 and \u2611 for check boxes."
            ),
            "financial": (
                "Extract the text from the above document as if you were reading it naturally. "
                "Return the tables in HTML format. Return the equations in LaTeX representation. "
                "If there is an image in the document and image caption is not present, add a small "
                "description of the image inside the <img></img> tag; otherwise, add the image caption "
                "inside <img></img>. Watermarks should be wrapped in brackets. "
                "Ex: <watermark>OFFICIAL COPY</watermark>. Page numbers should be wrapped in brackets. "
                "Ex: <page_number>14</page_number> or <page_number>9/22</page_number>. "
                "Prefer using \u2610 and \u2611 for check boxes. "
                "Only return HTML table within <table></table>."
            ),
        },
        "default_task": "default",
        "max_tokens": 4096,
        "extra_body": {},
        "image_first": True,
    },
    "paddleocr": {
        "url_env": "PADDLEOCR_URL",
        "model_name": "PaddlePaddle/PaddleOCR-VL-1.5",
        "tasks": {
            "ocr": "OCR:",
            "table": "Table Recognition:",
            "formula": "Formula Recognition:",
            "chart": "Chart Recognition:",
            "spotting": "Spotting:",
            "seal": "Seal Recognition:",
        },
        "default_task": "ocr",
        "max_tokens": 4096,
        "extra_body": {},
        "image_first": True,
    },
    "chandra": {
        "url_env": "CHANDRA_URL",
        "model_name": "datalab-to/chandra",
        "tasks": {
            "ocr_layout": (
                "OCR this image to HTML, arranged as layout blocks.  Each layout block should be a div "
                "with the data-bbox attribute representing the bounding box of the block in [x0, y0, x1, y1] "
                "format.  Bboxes are normalized 0-1024. The data-label attribute is the label for the block.\n\n"
                "Use the following labels:\n"
                "- Caption\n- Footnote\n- Equation-Block\n- List-Group\n- Page-Header\n- Page-Footer\n"
                "- Image\n- Section-Header\n- Table\n- Text\n- Complex-Block\n- Code-Block\n- Form\n"
                "- Table-Of-Contents\n- Figure\n\n"
                "Only use these tags ['math', 'br', 'i', 'b', 'u', 'del', 'sup', 'sub', 'table', 'tr', "
                "'td', 'p', 'th', 'div', 'pre', 'h1', 'h2', 'h3', 'h4', 'h5', 'ul', 'ol', 'li', 'input', "
                "'a', 'span', 'img', 'hr', 'tbody', 'small', 'caption', 'strong', 'thead', 'big', 'code'], "
                "and these attributes ['class', 'colspan', 'rowspan', 'display', 'checked', 'type', 'border', "
                "'value', 'style', 'href', 'alt', 'align'].\n\n"
                "Guidelines:\n"
                "* Inline math: Surround math with <math>...</math> tags. Math expressions should be rendered "
                "in KaTeX-compatible LaTeX. Use display for block math.\n"
                "* Tables: Use colspan and rowspan attributes to match table structure.\n"
                "* Formatting: Maintain consistent formatting with the image, including spacing, indentation, "
                "subscripts/superscripts, and special characters.\n"
                "* Images: Include a description of any images in the alt attribute of an <img> tag. "
                "Do not fill out the src property.\n"
                "* Forms: Mark checkboxes and radio buttons properly.\n"
                "* Text: join lines together properly into paragraphs using <p>...</p> tags.  Use <br> tags "
                "for line breaks within paragraphs, but only when absolutely necessary to maintain meaning.\n"
                "* Use the simplest possible HTML structure that accurately represents the content of the block.\n"
                "* Make sure the text is accurate and easy for a human to read and interpret.  "
                "Reading order should be correct and natural."
            ),
            "ocr": (
                "OCR this image to HTML.\n\n"
                "Only use these tags ['math', 'br', 'i', 'b', 'u', 'del', 'sup', 'sub', 'table', 'tr', "
                "'td', 'p', 'th', 'div', 'pre', 'h1', 'h2', 'h3', 'h4', 'h5', 'ul', 'ol', 'li', 'input', "
                "'a', 'span', 'img', 'hr', 'tbody', 'small', 'caption', 'strong', 'thead', 'big', 'code'], "
                "and these attributes ['class', 'colspan', 'rowspan', 'display', 'checked', 'type', 'border', "
                "'value', 'style', 'href', 'alt', 'align'].\n\n"
                "Guidelines:\n"
                "* Inline math: Surround math with <math>...</math> tags. Math expressions should be rendered "
                "in KaTeX-compatible LaTeX. Use display for block math.\n"
                "* Tables: Use colspan and rowspan attributes to match table structure.\n"
                "* Formatting: Maintain consistent formatting with the image, including spacing, indentation, "
                "subscripts/superscripts, and special characters.\n"
                "* Images: Include a description of any images in the alt attribute of an <img> tag. "
                "Do not fill out the src property.\n"
                "* Forms: Mark checkboxes and radio buttons properly.\n"
                "* Text: join lines together properly into paragraphs using <p>...</p> tags.  Use <br> tags "
                "for line breaks within paragraphs, but only when absolutely necessary to maintain meaning.\n"
                "* Use the simplest possible HTML structure that accurately represents the content of the block.\n"
                "* Make sure the text is accurate and easy for a human to read and interpret.  "
                "Reading order should be correct and natural."
            ),
        },
        "default_task": "ocr_layout",
        "max_tokens": 8192,
        "extra_body": {},
        "image_first": True,
    },
}


HTML_SHELL = (
    "<!DOCTYPE html>\n<html>\n<head>\n"
    '<meta charset="utf-8">\n'
    "<style>\n"
    "  body {{ font-family: system-ui, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1rem; }}\n"
    "  table {{ border-collapse: collapse; margin: 1rem 0; }}\n"
    "  th, td {{ border: 1px solid #ccc; padding: 0.4rem 0.8rem; text-align: left; }}\n"
    "  th {{ background: #f5f5f5; }}\n"
    "</style>\n</head>\n<body>\n"
    "{body}\n"
    "</body>\n</html>"
)


def to_html(md_text: str) -> str:
    """Convert markdown to a styled HTML document."""
    import markdown

    body = markdown.markdown(md_text, extensions=["tables"])
    return HTML_SHELL.format(body=body)


def to_html_raw(html_body: str) -> str:
    """Wrap raw HTML content in a styled HTML document (no markdown conversion)."""
    return HTML_SHELL.format(body=html_body)


def format_output(text: str, model: str, fmt: str | None) -> str:
    """Apply formatting pipeline based on model and requested format."""
    if fmt is None:
        return text

    if model == "nemotron":
        text = format_nemotron_output(text)
    elif model == "firered":
        text = format_firered_output(text)
    elif model == "nanonets":
        text = format_nanonets_output(text)
    elif model == "paddleocr":
        text = format_paddleocr_output(text)
    elif model == "chandra":
        if fmt == "html":
            # Chandra already outputs HTML — just wrap in document shell
            return to_html_raw(text)
        text = format_chandra_output(text)
        return text

    if fmt == "html":
        text = to_html(text)

    return text


# --- API client ---


def _parse_image(
    b64: str, mime: str, model_cfg: dict, task: str,
    headers: dict[str, str], base_url: str, extra_prompt: str | None = None,
) -> str:
    """Send a single base64-encoded image to the endpoint and return the response text."""
    prompt = model_cfg["tasks"][task]
    if extra_prompt:
        prompt = f"{prompt}\n\n{extra_prompt}"

    text_part = {"type": "text", "text": prompt}
    image_part = {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
    content = [image_part, text_part] if model_cfg.get("image_first") else [text_part, image_part]

    body = {
        "model": model_cfg["model_name"],
        "messages": [{"role": "user", "content": content}],
        "max_tokens": model_cfg["max_tokens"],
        "temperature": 0.0,
        **model_cfg["extra_body"],
    }
    resp = httpx.post(
        f"{base_url}/v1/chat/completions",
        json=body,
        headers=headers,
        timeout=600,
        follow_redirects=True,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def _build_request_body(
    b64: str, mime: str, model_cfg: dict, task: str,
    extra_prompt: str | None = None,
) -> dict:
    """Build the JSON request body for a single image parse request."""
    prompt = model_cfg["tasks"][task]
    if extra_prompt:
        prompt = f"{prompt}\n\n{extra_prompt}"

    text_part = {"type": "text", "text": prompt}
    image_part = {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
    content = [image_part, text_part] if model_cfg.get("image_first") else [text_part, image_part]

    return {
        "model": model_cfg["model_name"],
        "messages": [{"role": "user", "content": content}],
        "max_tokens": model_cfg["max_tokens"],
        "temperature": 0.0,
        **model_cfg["extra_body"],
    }


async def _parse_image_async(
    client: httpx.AsyncClient, b64: str, mime: str, model_cfg: dict, task: str,
    base_url: str, extra_prompt: str | None = None,
) -> str:
    """Send a single base64-encoded image to the endpoint asynchronously."""
    body = _build_request_body(b64, mime, model_cfg, task, extra_prompt)
    resp = await client.post(
        f"{base_url}/v1/chat/completions",
        json=body,
        timeout=600,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


async def _parse_pdf_parallel(
    file_path: str, model_cfg: dict, task: str, headers: dict[str, str],
    base_url: str, extra_prompt: str | None, max_workers: int = 8,
) -> str:
    """Parse all PDF pages in parallel with bounded concurrency."""
    doc = pymupdf.open(file_path)
    total = len(doc)

    # Render all pages to base64 upfront (fast local CPU work)
    page_images: list[str] = []
    for page in doc:
        pix = page.get_pixmap()
        page_images.append(base64.b64encode(pix.tobytes("png")).decode())
    doc.close()

    if total == 1:
        print("  Parsing 1 page...")
    else:
        print(f"  Parsing {total} pages ({min(max_workers, total)} concurrent)...")

    sem = asyncio.Semaphore(max_workers)
    done_count = 0

    async def _parse_page(idx: int, b64: str) -> str:
        nonlocal done_count
        async with sem:
            result = await _parse_image_async(
                client, b64, "image/png", model_cfg, task, base_url, extra_prompt,
            )
            done_count += 1
            print(f"  Page {idx + 1}/{total} done")
            return result

    async with httpx.AsyncClient(headers=headers, follow_redirects=True) as client:
        tasks = [_parse_page(i, b64) for i, b64 in enumerate(page_images)]
        pages = await asyncio.gather(*tasks)

    if total > 1:
        print(f"  All {total} pages complete")

    return "\n\n---\n\n".join(pages)


def parse_document(
    file_path: str, model: str = "nemotron", task: str | None = None,
    prompt_file: str | None = None, max_workers: int = 8,
) -> str:
    model_cfg = MODELS[model]
    base_url = os.getenv(model_cfg["url_env"])

    if not base_url:
        print(f"Set {model_cfg['url_env']} to your Modal endpoint URL.", file=sys.stderr)
        sys.exit(1)

    if task is None:
        task = model_cfg["default_task"]

    print(f"  Model: {model} | Task: {task} | max_tokens: {model_cfg['max_tokens']} | {model_cfg['extra_body']}")

    extra_prompt = None
    if prompt_file:
        extra_prompt = Path(prompt_file).read_text().strip()

    headers: dict[str, str] = {}
    if MODAL_KEY and MODAL_SECRET:
        headers["Modal-Key"] = MODAL_KEY
        headers["Modal-Secret"] = MODAL_SECRET

    ext = file_path.rsplit(".", 1)[-1].lower()

    if ext == "pdf":
        return asyncio.run(_parse_pdf_parallel(
            file_path, model_cfg, task, headers, base_url, extra_prompt, max_workers,
        ))

    with open(file_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()

    mime_map = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "tiff": "image/tiff"}
    mime = mime_map.get(ext, "image/png")
    return _parse_image(b64, mime, model_cfg, task, headers, base_url, extra_prompt)


EXT_MAP = {None: ".txt", "md": ".md", "html": ".html"}

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Parse a document via Nemotron Parse, FireRed-OCR, Nanonets-OCR2, or PaddleOCR-VL.")
    parser.add_argument("image", help="Path to the input image or PDF")
    parser.add_argument("-m", "--model", choices=list(MODELS.keys()), default="nemotron",
                        help="Model to use (default: nemotron)")
    parser.add_argument("-f", "--format", choices=["md", "html"], default=None, dest="fmt",
                        help="Output format: md (clean markdown) or html (styled HTML)")
    parser.add_argument("-t", "--task", default=None,
                        help="Task/mode (model-specific, see README for options)")
    parser.add_argument("-p", "--prompt-file", help="Path to a text file with extra instructions for the model")
    parser.add_argument("-w", "--workers", type=int, default=8,
                        help="Max concurrent page requests for PDFs (default: 8)")
    parser.add_argument("-o", "--output", help="Output path (default: <image>.<ext>)")
    args = parser.parse_args()

    model_tasks = MODELS[args.model]["tasks"]
    if args.task and args.task not in model_tasks:
        valid = ", ".join(model_tasks.keys())
        print(f"Error: unknown task '{args.task}' for {args.model}. Valid tasks: {valid}", file=sys.stderr)
        sys.exit(1)

    if args.prompt_file and args.model == "paddleocr":
        print("Warning: --prompt-file is ignored for paddleocr (uses fixed task keywords).", file=sys.stderr)
        args.prompt_file = None

    result = parse_document(args.image, args.model, args.task, args.prompt_file, args.workers)
    result = format_output(result, args.model, args.fmt)

    suffix = EXT_MAP[args.fmt]
    out_path = Path(args.output) if args.output else Path(args.image).with_suffix(suffix)
    out_path.write_text(result)
    print(f"Saved to {out_path}")
