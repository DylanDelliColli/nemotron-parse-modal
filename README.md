# Document Parsing on Modal

Serverless document parsing on [Modal](https://modal.com) with two model options:

- **[NVIDIA Nemotron Parse v1.2](https://huggingface.co/nvidia/NVIDIA-Nemotron-Parse-v1.2)** — bounding boxes, region classes, and markdown with LaTeX tables
- **[FireRed-OCR-2B](https://github.com/FireRedTeam/FireRed-OCR)** — clean markdown with HTML tables, trained with GRPO to fix table structural hallucination

Both models are served via vLLM on A10G GPUs with auto-scaling, persistent weight caching, and proxy auth. Accepts images (PNG, JPEG, TIFF) and PDFs.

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

Deploy one or both models:

```bash
modal deploy serve.py            # Nemotron Parse
modal deploy serve_firered.py    # FireRed-OCR
```

Each deploy prints an endpoint URL. Add them to `.env` along with your Modal proxy auth credentials (generate these under **Settings > Proxy Auth Tokens** in the Modal dashboard):

```
NEMOTRON_URL=https://your-username--nemotron-parse-serve.modal.run
FIRERED_URL=https://your-username--firered-ocr-serve.modal.run
MODAL_KEY=...
MODAL_SECRET=...
```

## Usage

```bash
# Basic usage (Nemotron, raw output)
python client.py document.jpeg

# PDF input
python client.py document.pdf

# Choose model
python client.py document.pdf -m firered

# Formatted output (converts tables to readable markdown)
python client.py document.pdf -m firered --format md

# HTML output (styled, opens in browser)
python client.py document.pdf -m firered --format html

# Custom output path
python client.py document.pdf -m firered --format md -o report.md
```

### Options

| Flag | Description |
| --- | --- |
| `-m`, `--model` | `nemotron` (default) or `firered` |
| `-f`, `--format` | `md` (clean markdown) or `html` (styled HTML) |
| `-t`, `--task` | Nemotron only: `full` (default) or `markdown` |
| `-o`, `--output` | Output path (default: `<input>.<ext>`) |

### Output formats

| `--format` | Extension | Nemotron | FireRed |
| --- | --- | --- | --- |
| *(none)* | `.txt` | Raw output with coordinate tags + LaTeX tables | Raw output with HTML tables |
| `md` | `.md` | Stripped tags, LaTeX tables → markdown pipe tables | HTML tables → markdown pipe tables |
| `html` | `.html` | Above + styled HTML wrapper | Above + styled HTML wrapper |

## Model comparison

| | Nemotron Parse v1.2 | FireRed-OCR-2B |
| --- | --- | --- |
| Parameters | <1B | 2B |
| Table output | LaTeX `\begin{tabular}` | HTML `<table>` |
| Spatial grounding | Yes (bbox + classes) | No |
| Table accuracy | Good | SOTA (GRPO-trained) |
| Best for | Layout analysis, bbox extraction | Clean document parsing, tables |

## Files

| File | Purpose |
| --- | --- |
| `serve.py` | Modal app — Nemotron Parse via vLLM on A10G |
| `serve_firered.py` | Modal app — FireRed-OCR via vLLM on A10G |
| `client.py` | Unified client with model selection and formatting |
| `Dockerfile` | vLLM 0.14.1 base image with Nemotron dependencies |
| `Dockerfile.firered` | vLLM 0.14.1 base image for FireRed-OCR |
| `chat_template.jinja` | Chat template for Nemotron vLLM serving |
| `postprocessing.py` | Bbox extraction, coordinate transform, text cleanup |
| `latex2html.py` | LaTeX table to HTML/markdown conversion |
