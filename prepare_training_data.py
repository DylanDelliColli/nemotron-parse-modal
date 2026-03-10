"""Prepare JSONL training data for LoRA fine-tuning of the extraction model.

Converts pairs of (OCR output, corrected JSON) into SFT conversation examples
that match the exact prompt format used at inference in extract.py.

Usage:
    # Create a single training example
    python prepare_training_data.py outputs/chandra/inv_001.html inv_001_corrected.json \
        -o training_data/examples/inv_001.jsonl

    # Combine all examples into one file
    python prepare_training_data.py --combine training_data/examples/ \
        -o training_data/combined.jsonl

    # Validate a training file
    python prepare_training_data.py --validate training_data/combined.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

from extract import (
    EXTRACTION_FIELDS,
    SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
    build_field_list,
    strip_chandra_layout,
)

EXPECTED_KEYS = set(EXTRACTION_FIELDS.keys())

# Rough token estimate: ~4 chars per token for English text
CHARS_PER_TOKEN = 4
MAX_TOKEN_WARNING = 4096


def build_example(ocr_path: Path, json_path: Path) -> dict:
    """Build a single SFT training example from an OCR file and corrected JSON."""
    ocr_text = ocr_path.read_text()
    if not ocr_text.strip():
        raise ValueError(f"OCR file is empty: {ocr_path}")

    # Apply same pre-processing as extract.py does at inference
    if ocr_path.suffix.lower() == ".html":
        ocr_text = strip_chandra_layout(ocr_text)

    corrected = json.loads(json_path.read_text())

    # Accept both {"line_items": [...]} and bare [...]
    if isinstance(corrected, dict) and "line_items" in corrected:
        line_items = corrected["line_items"]
    elif isinstance(corrected, list):
        line_items = corrected
    else:
        raise ValueError(
            f"Corrected JSON must be a list or {{\"line_items\": [...]}}: {json_path}"
        )

    if not line_items:
        raise ValueError(f"Corrected JSON has no line items: {json_path}")

    # Validate each line item
    for i, item in enumerate(line_items):
        keys = set(item.keys())
        missing = EXPECTED_KEYS - keys
        extra = keys - EXPECTED_KEYS
        if missing:
            raise ValueError(
                f"Line item {i} in {json_path} missing keys: {missing}"
            )
        if extra:
            raise ValueError(
                f"Line item {i} in {json_path} has unexpected keys: {extra}"
            )
        for k, v in item.items():
            if v is not None and not isinstance(v, str):
                raise ValueError(
                    f"Line item {i} key '{k}' must be string or null, got {type(v).__name__}: {json_path}"
                )

    system_content = SYSTEM_PROMPT.format(field_list=build_field_list())
    user_content = USER_PROMPT_TEMPLATE.format(ocr_text=ocr_text)
    assistant_content = json.dumps({"line_items": line_items}, ensure_ascii=False)

    return {
        "messages": [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ]
    }


def estimate_tokens(example: dict) -> int:
    """Rough token estimate for an example."""
    total_chars = sum(len(m["content"]) for m in example["messages"])
    return total_chars // CHARS_PER_TOKEN


def create_example(args):
    """Create a single training example."""
    ocr_path = Path(args.ocr_file)
    json_path = Path(args.json_file)

    if not ocr_path.exists():
        print(f"Error: {ocr_path} not found", file=sys.stderr)
        sys.exit(1)
    if not json_path.exists():
        print(f"Error: {json_path} not found", file=sys.stderr)
        sys.exit(1)

    example = build_example(ocr_path, json_path)
    tokens = estimate_tokens(example)

    out_path = Path(args.output) if args.output else ocr_path.with_suffix(".jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(example, ensure_ascii=False) + "\n")

    print(f"Created training example: {out_path} (~{tokens} tokens)")
    if tokens > MAX_TOKEN_WARNING:
        print(
            f"  Warning: example exceeds {MAX_TOKEN_WARNING} tokens — will be truncated during training",
            file=sys.stderr,
        )


def combine_examples(args):
    """Combine individual JSONL files into one."""
    source_dir = Path(args.combine)
    if not source_dir.is_dir():
        print(f"Error: {source_dir} is not a directory", file=sys.stderr)
        sys.exit(1)

    files = sorted(source_dir.glob("*.jsonl"))
    if not files:
        print(f"Error: no .jsonl files found in {source_dir}", file=sys.stderr)
        sys.exit(1)

    out_path = Path(args.output) if args.output else source_dir.parent / "combined.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    examples = []
    for f in files:
        for line in f.read_text().strip().splitlines():
            examples.append(line)

    out_path.write_text("\n".join(examples) + "\n")
    print(f"Combined {len(examples)} examples from {len(files)} files → {out_path}")


def validate_data(args):
    """Validate a training JSONL file."""
    data_path = Path(args.validate)
    if not data_path.exists():
        print(f"Error: {data_path} not found", file=sys.stderr)
        sys.exit(1)

    lines = data_path.read_text().strip().splitlines()
    if not lines:
        print(f"Error: {data_path} is empty", file=sys.stderr)
        sys.exit(1)

    errors = 0
    token_counts = []
    seen_user_hashes = set()
    duplicates = 0

    for i, line in enumerate(lines, 1):
        try:
            example = json.loads(line)
        except json.JSONDecodeError as e:
            print(f"  Line {i}: invalid JSON: {e}", file=sys.stderr)
            errors += 1
            continue

        msgs = example.get("messages", [])
        if len(msgs) != 3:
            print(f"  Line {i}: expected 3 messages, got {len(msgs)}", file=sys.stderr)
            errors += 1
            continue

        roles = [m["role"] for m in msgs]
        if roles != ["system", "user", "assistant"]:
            print(f"  Line {i}: unexpected roles: {roles}", file=sys.stderr)
            errors += 1
            continue

        # Validate assistant response
        try:
            parsed = json.loads(msgs[2]["content"])
            items = parsed.get("line_items", [])
            for j, item in enumerate(items):
                keys = set(item.keys())
                missing = EXPECTED_KEYS - keys
                if missing:
                    print(
                        f"  Line {i}, item {j}: missing keys: {missing}",
                        file=sys.stderr,
                    )
                    errors += 1
        except json.JSONDecodeError:
            print(f"  Line {i}: assistant content is not valid JSON", file=sys.stderr)
            errors += 1

        tokens = estimate_tokens(example)
        token_counts.append(tokens)

        # Duplicate detection (hash user message)
        user_hash = hash(msgs[1]["content"])
        if user_hash in seen_user_hashes:
            duplicates += 1
        seen_user_hashes.add(user_hash)

    # Report
    n = len(token_counts)
    if n > 0:
        avg_tokens = sum(token_counts) // n
        max_tokens = max(token_counts)
        over_limit = sum(1 for t in token_counts if t > MAX_TOKEN_WARNING)

        print(f"Validated {data_path}:")
        print(f"  Examples: {n}")
        print(f"  Tokens: avg ~{avg_tokens}, max ~{max_tokens}")
        if over_limit:
            print(f"  Warning: {over_limit} examples exceed {MAX_TOKEN_WARNING} tokens")
        if duplicates:
            print(f"  Warning: {duplicates} duplicate OCR inputs detected")
        if errors:
            print(f"  Errors: {errors}")
        else:
            print(f"  Status: OK")
    else:
        print(f"No valid examples found in {data_path}", file=sys.stderr)

    sys.exit(1 if errors else 0)


def main():
    parser = argparse.ArgumentParser(
        description="Prepare JSONL training data for extraction model fine-tuning."
    )
    parser.add_argument("ocr_file", nargs="?", help="Path to OCR output file")
    parser.add_argument("json_file", nargs="?", help="Path to corrected JSON file")
    parser.add_argument("-o", "--output", help="Output path")
    parser.add_argument("--combine", metavar="DIR",
                        help="Combine all .jsonl files in DIR into one file")
    parser.add_argument("--validate", metavar="FILE",
                        help="Validate a training JSONL file")
    args = parser.parse_args()

    if args.validate:
        validate_data(args)
    elif args.combine:
        combine_examples(args)
    elif args.ocr_file and args.json_file:
        create_example(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
