# Document Parsing on Modal

Serverless document parsing on [Modal](https://modal.com) with five OCR model options and a structured extraction pipeline:

**OCR Models:**
- **[NVIDIA Nemotron Parse v1.2](https://huggingface.co/nvidia/NVIDIA-Nemotron-Parse-v1.2)** — bounding boxes, region classes, and markdown with LaTeX tables
- **[FireRed-OCR-2B](https://github.com/FireRedTeam/FireRed-OCR)** — clean markdown with HTML tables, trained with GRPO to fix table structural hallucination
- **[Nanonets-OCR2-3B](https://huggingface.co/nanonets/Nanonets-OCR2-3B)** — Qwen2.5-VL fine-tune trained on 3M+ pages of invoices and financial documents, outputs separate HTML tables
- **[PaddleOCR-VL-1.5](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5)** — 0.9B multi-task VLM with SOTA table recognition (94.5% OmniDocBench), supports OCR, table, formula, chart, seal, and text spotting tasks
- **[Chandra (9B)](https://huggingface.co/datalab-to/chandra)** — Qwen3-VL fine-tune with 83.1 olmOCR score, excels at complex tables (88.0), handwriting, forms, and 40+ languages

**Extraction:**
- **[Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)** — extracts structured invoice fields (vendor, amounts, dates, entity) from OCR output into JSON with guided decoding

All OCR models are served via vLLM with auto-scaling, persistent weight caching, and proxy auth. Accepts images (PNG, JPEG, TIFF) and PDFs.

## Setup

```bash
git clone https://github.com/adriankpierce/nemotron-parse-serve.git
cd nemotron-parse-serve
pip install -r requirements.txt
modal setup
```

## Deploy

```bash
cp .env.example .env
```

Deploy one or more models:

```bash
modal deploy models/nemotron/serve.py    # Nemotron Parse (A10G)
modal deploy models/firered/serve.py     # FireRed-OCR (A10G)
modal deploy models/nanonets/serve.py    # Nanonets-OCR2 (A10G)
modal deploy models/paddleocr/serve.py   # PaddleOCR-VL (A10G)
modal deploy models/chandra/serve.py     # Chandra (A100-40GB)
modal deploy models/extraction/serve.py  # Qwen2.5-7B extraction (A10G)
```

Each deploy prints an endpoint URL. Add them to `.env` along with your Modal proxy auth credentials (generate these under **Settings > Proxy Auth Tokens** in the Modal dashboard):

```
NEMOTRON_URL=https://your-username--nemotron-parse-serve.modal.run
FIRERED_URL=https://your-username--firered-ocr-serve.modal.run
NANONETS_URL=https://your-username--nanonets-ocr-serve.modal.run
PADDLEOCR_URL=https://your-username--paddleocr-vl-serve.modal.run
CHANDRA_URL=https://your-username--chandra-ocr-serve.modal.run
EXTRACTION_URL=https://your-username--qwen-extraction-serve.modal.run
MODAL_KEY=...
MODAL_SECRET=...
```

## Usage

### OCR

```bash
# Basic usage (Nemotron, raw output)
python client.py document.jpeg

# PDF input
python client.py document.pdf

# Choose model
python client.py document.pdf -m firered
python client.py document.pdf -m nanonets
python client.py document.pdf -m paddleocr
python client.py document.pdf -m chandra

# Formatted output (converts tables to readable markdown)
python client.py document.pdf -m firered --format md
python client.py document.pdf -m nanonets --format md
python client.py document.pdf -m chandra --format md

# HTML output (styled, opens in browser)
python client.py document.pdf -m chandra --format html
python client.py document.pdf -m nanonets --format html

# Custom output path
python client.py document.pdf -m firered --format md -o report.md

# Custom prompt — append extra instructions from a file
python client.py document.pdf -m firered --format md -p prompt.txt

# PaddleOCR-VL — table recognition mode
python client.py document.pdf -m paddleocr --task table --format md

# Chandra — OCR without layout bounding boxes
python client.py document.pdf -m chandra --task ocr
```

### Extraction

Extract structured invoice fields from OCR output:

```bash
# Run OCR first
python client.py invoice.pdf -m chandra -f md -o outputs/chandra/invoice.md

# Extract fields to JSON
python extract.py outputs/chandra/invoice.md
python extract.py outputs/chandra/invoice.md -o invoice.json

# Custom extraction prompt
python extract.py outputs/chandra/invoice.md --prompt-file custom_fields.txt
```

Output is a JSON array of line items (one document may contain multiple):

```json
[
  {
    "vendor": "ABC Construction Inc.",
    "invoice_number": "INV-2024-0847",
    "invoice_date": "2024-11-15",
    "net": "45000.00",
    "tax": "3150.00",
    "tax2": null,
    "gross": "48150.00",
    "entity": "Business Holdings Inc."
  }
]
```

### Custom prompts

Use `-p` / `--prompt-file` to pass a text file with extra instructions that get appended to the model's base prompt. This is useful for correcting document-specific issues:

```text
# prompt.txt
Pay close attention to merged cells in tables.
Column headers span multiple sub-columns — preserve the hierarchy.
Use subscript notation (e.g. CO₂) where appropriate.
```

This works best with FireRed, Nanonets, and Chandra, which use natural language prompts. Nemotron uses special token prompts, so custom instructions have limited effect there. PaddleOCR-VL uses fixed task keywords and does not support custom prompts.

### Options

**client.py (OCR):**

| Flag | Description |
| --- | --- |
| `-m`, `--model` | `nemotron` (default), `firered`, `nanonets`, `paddleocr`, or `chandra` |
| `-f`, `--format` | `md` (clean markdown), `html` (styled HTML), or `csv` (tables only, firered) |
| `-t`, `--task` | Model-specific task (see table below) |
| `-p`, `--prompt-file` | Path to a text file with extra instructions for the model |
| `-w`, `--workers` | Max concurrent page requests for PDFs (default: 8) |
| `-o`, `--output` | Output path (default: `<input>.<ext>`) |

**extract.py (Extraction):**

| Flag | Description |
| --- | --- |
| `-o`, `--output` | Output JSON path (default: `<input>.json`) |
| `-p`, `--prompt-file` | Path to a text file with a custom system prompt |

### Tasks

| Model | Available tasks |
| --- | --- |
| `nemotron` | `full` (default), `markdown` |
| `firered` | `default`, `invoice` |
| `nanonets` | `default`, `financial` |
| `paddleocr` | `ocr` (default), `table`, `formula`, `chart`, `spotting`, `seal` |
| `chandra` | `ocr_layout` (default — HTML with bounding boxes), `ocr` (HTML without layout) |

### Output formats

| `--format` | Extension | Nemotron | FireRed | Nanonets | PaddleOCR-VL | Chandra |
| --- | --- | --- | --- | --- | --- | --- |
| *(none)* | `.txt` | Raw with coordinate tags + LaTeX tables | Raw with HTML tables | Raw with HTML tables | Raw with HTML tables | Native HTML with layout divs |
| `md` | `.md` | Tags stripped, LaTeX → markdown tables | HTML → markdown tables | HTML → markdown tables | HTML → markdown tables | HTML → markdown tables |
| `html` | `.html` | Above + styled wrapper | Above + styled wrapper | Above + styled wrapper | Above + styled wrapper | Native HTML in styled wrapper |
| `csv` | `.csv` | Not supported | HTML tables → CSV | Not supported | Not supported | Not supported |

## Model comparison

| | Nemotron Parse v1.2 | FireRed-OCR-2B | Nanonets-OCR2-3B | PaddleOCR-VL-1.5 | Chandra |
| --- | --- | --- | --- | --- | --- |
| Parameters | <1B | 2B | 3B | 0.9B | 9B |
| Base | Custom | Qwen | Qwen2.5-VL | Custom | Qwen3-VL |
| GPU | A10G | A10G | A10G | A10G | A100-40GB |
| Table output | LaTeX `\begin{tabular}` | HTML `<table>` | HTML `<table>` | HTML `<table>` | HTML `<table>` with layout |
| Spatial grounding | Yes (bbox + classes) | No | No | Yes (spotting task) | Yes (bbox per block) |
| Prompt style | Special tokens | Natural language | Natural language | Fixed task keywords | Natural language |
| Custom prompts | Limited | Yes (`-p` flag) | Yes (`-p` flag) | No | Yes (`-p` flag) |
| Table accuracy | Good | GRPO-trained | Trained on 3M+ pages | SOTA (94.5% OmniDocBench) | 88.0 olmOCR |
| Best for | Layout analysis, bbox extraction | Flexible document parsing | Invoices, financial documents | Table-heavy documents, multi-task OCR | Complex layouts, handwriting, forms |

## Files

| File | Purpose |
| --- | --- |
| `client.py` | Unified OCR client with model selection and formatting |
| `extract.py` | Invoice field extraction from OCR output to JSON |
| `models/nemotron/serve.py` | Modal app — Nemotron Parse via vLLM on A10G |
| `models/nemotron/Dockerfile` | vLLM 0.14.1 base image with Nemotron dependencies |
| `models/nemotron/chat_template.jinja` | Chat template for Nemotron vLLM serving |
| `models/nemotron/formatting.py` | LaTeX table to HTML/markdown conversion + tag stripping |
| `models/nemotron/postprocessing.py` | Bbox extraction, coordinate transform, text cleanup |
| `models/firered/serve.py` | Modal app — FireRed-OCR via vLLM on A10G |
| `models/firered/Dockerfile` | vLLM 0.14.1 base image for FireRed-OCR |
| `models/firered/formatting.py` | HTML table to markdown conversion |
| `models/nanonets/serve.py` | Modal app — Nanonets-OCR2 via vLLM on A10G |
| `models/nanonets/Dockerfile` | vLLM 0.14.1 base image for Nanonets-OCR2 |
| `models/nanonets/formatting.py` | HTML table to markdown conversion (reuses FireRed pipeline) |
| `models/paddleocr/serve.py` | Modal app — PaddleOCR-VL via vLLM on A10G |
| `models/paddleocr/Dockerfile` | vLLM 0.14.1 base image for PaddleOCR-VL |
| `models/paddleocr/formatting.py` | HTML table to markdown conversion (reuses FireRed pipeline) |
| `models/chandra/serve.py` | Modal app — Chandra via vLLM on A100-40GB |
| `models/chandra/Dockerfile` | vLLM 0.14.1 base image for Chandra |
| `models/chandra/formatting.py` | HTML table to markdown conversion (reuses FireRed pipeline) |
| `models/extraction/serve.py` | Modal app — Qwen2.5-7B-Instruct via vLLM on A10G |
| `models/extraction/Dockerfile` | vLLM 0.14.1 base image for extraction model |
