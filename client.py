"""Client for Nemotron Parse / FireRed-OCR on Modal.

Usage:
    python client.py document.png
    python client.py document.pdf -m firered
    python client.py document.pdf -m firered --format md
    python client.py document.pdf -m firered --format html
"""

import base64
import os
import re
import sys
from pathlib import Path

import httpx
import pymupdf
from dotenv import load_dotenv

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
}

# --- Formatting utilities ---

_TAGS_RE = re.compile(r"<x_[\d.]+>|<y_[\d.]+>|<class_[^>]+>")
_TABULAR_RE = re.compile(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", re.DOTALL)
_MULTICOL_RE = re.compile(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*?)\}")
_MULTIROW_RE = re.compile(r"\\multirow\{(\d+)\}\{[^}]*\}\{(.*?)\}")
_HTML_TABLE_RE = re.compile(r"<table.*?>.*?</table>", re.DOTALL)


def strip_tags(text: str) -> str:
    """Remove Nemotron coordinate and class tags."""
    return _TAGS_RE.sub("", text)


def _convert_one_table(match: re.Match) -> str:
    """Convert a single LaTeX tabular to a markdown pipe table."""
    body = match.group(1)
    rows = [r.strip() for r in re.split(r"\\\\", body) if r.strip() and r.strip() != "\\hline"]
    rows = [r.replace("\\hline", "").strip() for r in rows]

    md_rows: list[list[str]] = []
    for row in rows:
        if not row:
            continue
        cells = re.split(r"(?<!\\)&", row)
        cleaned: list[str] = []
        for cell in cells:
            c = cell.strip()
            m = _MULTICOL_RE.match(c)
            if m:
                c = m.group(2).strip()
            m = _MULTIROW_RE.match(c)
            if m:
                c = m.group(2).strip()
            c = re.sub(r"\$([^$]*)\$", r"\1", c)
            c = re.sub(r"\\textbf\{([^}]*)\}", r"**\1**", c)
            c = re.sub(r"\\textit\{([^}]*)\}", r"*\1*", c)
            c = c.replace("\\%", "%").replace("\\$", "$").replace("\\&", "&")
            cleaned.append(c)
        md_rows.append(cleaned)

    if not md_rows:
        return match.group(0)

    ncols = max(len(r) for r in md_rows)
    for r in md_rows:
        while len(r) < ncols:
            r.append("")

    lines = []
    for i, row in enumerate(md_rows):
        lines.append("| " + " | ".join(row) + " |")
        if i == 0:
            lines.append("| " + " | ".join(["---"] * ncols) + " |")
    return "\n".join(lines)


def latex_tables_to_markdown(text: str) -> str:
    """Replace all LaTeX tabular environments with markdown pipe tables."""
    return _TABULAR_RE.sub(_convert_one_table, text)


def _html_table_to_markdown(match: re.Match) -> str:
    """Convert a single HTML table to a markdown pipe table."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(match.group(0), "html.parser")
    table = soup.find("table")
    if not table:
        return match.group(0)

    rows = table.find_all("tr")
    if not rows:
        return match.group(0)

    # Build a grid to handle rowspan/colspan
    grid: list[list[str]] = []
    for _ in rows:
        grid.append([])

    occupied: set[tuple[int, int]] = set()

    for r_idx, row in enumerate(rows):
        col_idx = 0
        for cell in row.find_all(["td", "th"]):
            while (r_idx, col_idx) in occupied:
                col_idx += 1

            for br in cell.find_all("br"):
                br.replace_with(" ")
            text = " ".join(cell.get_text().split())
            text = text.replace("|", "\\|")

            rowspan = int(cell.get("rowspan", 1))
            colspan = int(cell.get("colspan", 1))

            for dr in range(rowspan):
                for dc in range(colspan):
                    target_r = r_idx + dr
                    target_c = col_idx + dc
                    if target_r < len(grid):
                        while len(grid[target_r]) <= target_c:
                            grid[target_r].append("")
                        if dr == 0 and dc == 0:
                            grid[target_r][target_c] = text
                        occupied.add((target_r, target_c))

            col_idx += colspan

    if not grid or not any(grid):
        return match.group(0)

    ncols = max(len(r) for r in grid) if grid else 0
    for r in grid:
        while len(r) < ncols:
            r.append("")

    # Merge header rows: prefer the last (most detailed) row, fill gaps from earlier rows
    header_rows = 1
    if len(grid) > 1:
        for i in range(1, len(grid)):
            cells = [c.strip() for c in grid[i]]
            if all(c == "" or (not any(ch.isdigit() for ch in c)) for c in cells):
                header_rows = i + 1
            else:
                break

    if header_rows > 1:
        merged = [""] * ncols
        for col in range(ncols):
            for r in reversed(range(header_rows)):
                if r < len(grid) and col < len(grid[r]) and grid[r][col].strip():
                    if not merged[col]:
                        merged[col] = grid[r][col]
        final_grid = [merged] + grid[header_rows:]
    else:
        final_grid = grid

    lines = []
    for i, row in enumerate(final_grid):
        lines.append("| " + " | ".join(row) + " |")
        if i == 0:
            lines.append("| " + " | ".join(["---"] * ncols) + " |")
    return "\n".join(lines)


def html_tables_to_markdown(text: str) -> str:
    """Replace all HTML tables with markdown pipe tables."""
    return _HTML_TABLE_RE.sub(_html_table_to_markdown, text)


def to_html(md_text: str) -> str:
    """Wrap markdown text in a styled HTML document."""
    import markdown

    body = markdown.markdown(md_text, extensions=["tables"])
    return (
        "<!DOCTYPE html>\n<html>\n<head>\n"
        '<meta charset="utf-8">\n'
        "<style>\n"
        "  body { font-family: system-ui, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1rem; }\n"
        "  table { border-collapse: collapse; margin: 1rem 0; }\n"
        "  th, td { border: 1px solid #ccc; padding: 0.4rem 0.8rem; text-align: left; }\n"
        "  th { background: #f5f5f5; }\n"
        "</style>\n</head>\n<body>\n"
        f"{body}\n"
        "</body>\n</html>"
    )


def format_output(text: str, model: str, fmt: str | None) -> str:
    """Apply formatting pipeline based on model and requested format."""
    if fmt is None:
        return text

    if model == "nemotron":
        text = strip_tags(text)
        text = latex_tables_to_markdown(text)
    elif model == "firered":
        text = html_tables_to_markdown(text)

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

    body = {
        "model": model_cfg["model_name"],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            }
        ],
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


def parse_document(
    file_path: str, model: str = "nemotron", task: str | None = None,
    prompt_file: str | None = None,
) -> str:
    model_cfg = MODELS[model]
    base_url = os.getenv(model_cfg["url_env"])

    if not base_url:
        print(f"Set {model_cfg['url_env']} to your Modal endpoint URL.", file=sys.stderr)
        sys.exit(1)

    if task is None:
        task = model_cfg["default_task"]

    extra_prompt = None
    if prompt_file:
        extra_prompt = Path(prompt_file).read_text().strip()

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
            pages.append(_parse_image(b64, "image/png", model_cfg, task, headers, base_url, extra_prompt))
        doc.close()
        return "\n\n---\n\n".join(pages)

    with open(file_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()

    mime_map = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "tiff": "image/tiff"}
    mime = mime_map.get(ext, "image/png")
    return _parse_image(b64, mime, model_cfg, task, headers, base_url, extra_prompt)


EXT_MAP = {None: ".txt", "md": ".md", "html": ".html"}

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Parse a document via Nemotron Parse or FireRed-OCR.")
    parser.add_argument("image", help="Path to the input image or PDF")
    parser.add_argument("-m", "--model", choices=["nemotron", "firered"], default="nemotron",
                        help="Model to use (default: nemotron)")
    parser.add_argument("-f", "--format", choices=["md", "html"], default=None, dest="fmt",
                        help="Output format: md (clean markdown) or html (styled HTML)")
    parser.add_argument("-t", "--task", choices=["full", "markdown"], default=None,
                        help="Nemotron only: parse mode (default: full)")
    parser.add_argument("-p", "--prompt-file", help="Path to a text file with extra instructions for the model")
    parser.add_argument("-o", "--output", help="Output path (default: <image>.<ext>)")
    args = parser.parse_args()

    result = parse_document(args.image, args.model, args.task, args.prompt_file)
    result = format_output(result, args.model, args.fmt)

    suffix = EXT_MAP[args.fmt]
    out_path = Path(args.output) if args.output else Path(args.image).with_suffix(suffix)
    out_path.write_text(result)
    print(f"Saved to {out_path}")
