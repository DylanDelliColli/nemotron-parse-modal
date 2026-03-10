"""Extract structured invoice fields from OCR output using Qwen2.5-7B-Instruct.

Usage:
    python extract.py outputs/chandra/invoice_1.html
    python extract.py outputs/nanonets/invoice_1.md -o invoice_1.json
    python extract.py outputs/nanonets/invoice_1.md --prompt-file custom_fields.txt
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import httpx
from bs4 import BeautifulSoup
from dotenv import load_dotenv

load_dotenv()

MODAL_KEY = os.getenv("MODAL_KEY")
MODAL_SECRET = os.getenv("MODAL_SECRET")

MODELS = {
    "a10g": "Qwen/Qwen2.5-7B-Instruct",
    "a10g-ft": "invoice-extraction-v1",
    "a100": "Qwen/Qwen2.5-14B-Instruct",
    "nuextract": "numind/NuExtract-2.0-2B",
}

# NuExtract uses a JSON template instead of a system prompt.
# The template describes the shape of the output — the model fills in values.
NUEXTRACT_TEMPLATE = {
    "line_items": [
        {
            "vendor": "verbatim-string",
            "invoice_number": "verbatim-string",
            "invoice_date": "verbatim-string",
            "net": "verbatim-string",
            "tax": "verbatim-string",
            "tax2": "verbatim-string",
            "gross": "verbatim-string",
            "entity": "verbatim-string",
        }
    ],
}

EXTRACTION_FIELDS = {
    "vendor": "The company or person that issued/sent the invoice (the seller/provider, not the recipient)",
    "invoice_number": "Unique invoice identifier",
    "invoice_date": "Date the invoice was issued",
    "net": "Subtotal before tax",
    "tax": "Primary tax amount",
    "tax2": "Secondary tax amount (if applicable)",
    "gross": "Total amount including tax",
    "entity": "The entity the invoice is billed to or issued for — when a vendor breaks down costs across multiple partitions of a company (e.g. Business LP, Business Holdings Inc.), each partition is a separate entity",
}

SYSTEM_PROMPT = """You are a structured data extraction assistant. Your task is to extract invoice line items from OCR-processed document text and return them as JSON.

Extract the following fields for each line item:
{field_list}

Rules:
- Return a JSON object with a single key "line_items" containing an array of objects.
- Each object represents one line item.
- A single document may contain multiple line items — for example, separate months of service, different tax classifications, or distinct charges billed on the same invoice.
- If the document contains only one charge, return an array with one object.
- Each object must have exactly the keys listed above.
- Use null for any field not found for that line item.
- Every field value must be a short extracted value (a name, number, or date) or null. Never include explanations, reasoning, or commentary in field values.
- Return raw values as they appear — do not reformat dates, numbers, or currency. Tax values must be numeric amounts, not tax type labels.
- The document may contain both invoice pages and Schedule of Values (SoV) sections. Use information from all sections.
- Fields like vendor, invoice_number, invoice_date, and entity are typically shared across line items — repeat them in each object.
- Do not create separate line items for summary rows, subtotals, fees, or tax lines that aggregate other items. Only create line items for actual charges or entities being billed.
- Do not add any fields beyond those listed.
- Do not include any text outside the JSON object."""

USER_PROMPT_TEMPLATE = """Extract the invoice line items from the following OCR text:

---
{ocr_text}
---"""


def strip_chandra_layout(html: str) -> str:
    """Strip Chandra layout attributes (data-bbox, data-label) from HTML.

    Preserves semantic content (tables, headers, paragraphs) but removes
    layout metadata that adds noise for the extraction model.
    """
    soup = BeautifulSoup(html, "html.parser")
    for el in soup.find_all(attrs={"data-bbox": True}):
        el.attrs.pop("data-bbox", None)
        el.attrs.pop("data-label", None)
    return str(soup)


def build_field_list() -> str:
    """Format the field definitions for the system prompt."""
    lines = []
    for key, desc in EXTRACTION_FIELDS.items():
        lines.append(f"- {key}: {desc}")
    return "\n".join(lines)


def build_json_schema() -> dict:
    """Build a JSON schema for guided generation (object with line_items array)."""
    properties = {}
    for key in EXTRACTION_FIELDS:
        properties[key] = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    return {
        "type": "object",
        "properties": {
            "line_items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": properties,
                    "required": list(EXTRACTION_FIELDS.keys()),
                    "additionalProperties": False,
                },
            },
        },
        "required": ["line_items"],
        "additionalProperties": False,
    }


def extract_fields_nuextract(ocr_text: str, base_url: str, headers: dict[str, str],
                             model_name: str) -> list[dict]:
    """Call the NuExtract endpoint using its template-based API."""
    body = {
        "model": model_name,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": ocr_text}]},
        ],
        "temperature": 0.0,
        "max_tokens": 4096,
        "chat_template_kwargs": {
            "template": json.dumps(NUEXTRACT_TEMPLATE, indent=4),
        },
    }

    resp = httpx.post(
        f"{base_url}/v1/chat/completions",
        json=body,
        headers=headers,
        timeout=300,
        follow_redirects=True,
    )
    resp.raise_for_status()

    content = resp.json()["choices"][0]["message"]["content"]

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as e:
        print(f"Warning: NuExtract response was not valid JSON: {e}", file=sys.stderr)
        print(f"  Response preview: {repr(content[:300])}", file=sys.stderr)
        return [{"_raw": content}]

    if isinstance(parsed, dict) and "line_items" in parsed:
        return parsed["line_items"]
    if isinstance(parsed, dict):
        return [parsed]
    if isinstance(parsed, list):
        return parsed
    return [{"_raw": content}]


def extract_fields(ocr_text: str, base_url: str, headers: dict[str, str],
                   custom_prompt: str | None = None, model_name: str = "Qwen/Qwen2.5-7B-Instruct") -> list[dict]:
    """Call the extraction endpoint and return parsed JSON (array of line items)."""
    system_msg = custom_prompt if custom_prompt else SYSTEM_PROMPT.format(
        field_list=build_field_list()
    )

    body = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": USER_PROMPT_TEMPLATE.format(ocr_text=ocr_text)},
        ],
        "temperature": 0.0,
        "max_tokens": 4096,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "invoice_extraction",
                "schema": build_json_schema(),
            },
        },
    }

    resp = httpx.post(
        f"{base_url}/v1/chat/completions",
        json=body,
        headers=headers,
        timeout=300,
        follow_redirects=True,
    )
    resp.raise_for_status()

    content = resp.json()["choices"][0]["message"]["content"]

    # Strip thinking tags if present
    content = re.sub(r"<think>.*?</think>\s*", "", content.strip(), flags=re.DOTALL)
    # Strip markdown code fences if present
    content = re.sub(r"^```(?:json)?\s*\n?", "", content.strip())
    content = re.sub(r"\n?```\s*$", "", content.strip())

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as e:
        print(f"Note: initial JSON parse failed: {e}", file=sys.stderr)
        # Try to repair truncated JSON by closing open braces/brackets
        repaired = content.rstrip().rstrip(",")
        open_braces = repaired.count("{") - repaired.count("}")
        open_brackets = repaired.count("[") - repaired.count("]")
        repaired += "}" * open_braces + "]" * open_brackets
        try:
            parsed = json.loads(repaired)
            print("Note: repaired truncated JSON response", file=sys.stderr)
        except json.JSONDecodeError as e2:
            print(f"Warning: response was not valid JSON: {e2}", file=sys.stderr)
            print(f"  Response length: {len(content)} chars", file=sys.stderr)
            print(f"  First 300 chars: {repr(content[:300])}", file=sys.stderr)
            print(f"  Last 300 chars: {repr(content[-300:])}", file=sys.stderr)
            return [{"_raw": content}]

    # Normalize response shape to list[dict]
    if isinstance(parsed, dict) and "line_items" in parsed:
        return parsed["line_items"]
    if isinstance(parsed, dict):
        return [parsed]
    if isinstance(parsed, list):
        return parsed
    return [{"_raw": content}]


def main():
    parser = argparse.ArgumentParser(
        description="Extract structured invoice fields from OCR output."
    )
    parser.add_argument("input", help="Path to OCR output file (.md, .txt, or .html)")
    parser.add_argument("-o", "--output", help="Output JSON path (default: <input>.json)")
    parser.add_argument("-p", "--prompt-file",
                        help="Path to a text file with a custom system prompt")
    model_group = parser.add_mutually_exclusive_group()
    model_group.add_argument("--a100", action="store_true",
                             help="Use the A100 extraction endpoint (Qwen2.5-14B)")
    model_group.add_argument("--nuextract", action="store_true",
                             help="Use the NuExtract extraction endpoint")
    model_group.add_argument("--ft", "--finetune", action="store_true",
                             help="Use the fine-tuned LoRA adapter")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: {input_path} not found", file=sys.stderr)
        sys.exit(1)

    if args.nuextract:
        gpu_tier = "nuextract"
        env_var = "NUEXTRACT_URL"
        model_name = MODELS[gpu_tier]
        model_label = f"{model_name} (NuExtract)"
    elif args.a100:
        gpu_tier = "a100"
        env_var = "EXTRACTION_A100_URL"
        model_name = MODELS[gpu_tier]
        model_label = f"{model_name} (A100)"
    elif args.ft:
        gpu_tier = "a10g-ft"
        env_var = "EXTRACTION_URL"
        model_name = MODELS[gpu_tier]
        model_label = f"{model_name} (fine-tuned LoRA)"
    else:
        gpu_tier = "a10g"
        env_var = "EXTRACTION_URL"
        model_name = MODELS[gpu_tier]
        model_label = f"{model_name} (A10G)"

    base_url = os.getenv(env_var)
    if not base_url:
        print(f"Set {env_var} to your Modal endpoint URL.", file=sys.stderr)
        sys.exit(1)

    headers: dict[str, str] = {}
    if MODAL_KEY and MODAL_SECRET:
        headers["Modal-Key"] = MODAL_KEY
        headers["Modal-Secret"] = MODAL_SECRET

    ocr_text = input_path.read_text()
    if not ocr_text.strip():
        print(f"Error: {input_path} is empty", file=sys.stderr)
        sys.exit(1)

    # Strip Chandra layout noise from HTML inputs
    if input_path.suffix.lower() == ".html":
        ocr_text = strip_chandra_layout(ocr_text)

    custom_prompt = None
    if args.prompt_file:
        custom_prompt = Path(args.prompt_file).read_text().strip()

    print(f"Extracting fields from {input_path} using {model_label} ...")
    if args.nuextract:
        result = extract_fields_nuextract(ocr_text, base_url, headers, model_name)
    else:
        result = extract_fields(ocr_text, base_url, headers, custom_prompt, model_name)

    out_path = Path(args.output) if args.output else input_path.with_suffix(".json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

    # Summary
    n_items = len(result)
    fields_per_item = len(EXTRACTION_FIELDS)
    populated = sum(
        1 for item in result for v in item.values() if v is not None and v != ""
    )
    total = n_items * fields_per_item
    print(f"Saved to {out_path} ({n_items} line item{'s' if n_items != 1 else ''}, {populated}/{total} fields populated)")


if __name__ == "__main__":
    main()
