import json
import re
import sys
from pathlib import Path

from .formatting import convert_html_tables_to_markdown, latex_table_to_html

def extract_classes_bboxes(text: str):
    _re_extract_class_bbox = re.compile(r'<x_(\d+(?:\.\d+)?)><y_(\d+(?:\.\d+)?)>(.*?)<x_(\d+(?:\.\d+)?)><y_(\d+(?:\.\d+)?)><class_([^>]+)>', re.DOTALL)
    classes = []
    bboxes = []
    texts = []
    for m in _re_extract_class_bbox.finditer(text):
        x1, y1, text, x2, y2, cls = m.groups()
        classes.append(cls)
        bboxes.append((float(x1), float(y1), float(x2), float(y2)))
        texts.append(text)

    # TODO: Remove when fixed
    classes = [
        "Formula" if cls == "Inline-formula" else cls for cls in classes
    ]
    assert "Page-number" not in classes

    return classes, bboxes, texts

def transform_bbox_to_original(bbox, original_width, original_height, target_w=1664, target_h=2048):
    # Replicate exact resize logic
    aspect_ratio = original_width / original_height
    new_height = original_height
    new_width = original_width

    if original_height > target_h:
        new_height = target_h
        new_width = int(new_height * aspect_ratio)

    if new_width > target_w:
        new_width = target_w
        new_height = int(new_width / aspect_ratio)

    resized_width = new_width
    resized_height = new_height

    # Calculate padding
    pad_left = (target_w - resized_width) // 2
    pad_top = (target_h - resized_height) // 2

    # Transform: use the ACTUAL resized dimensions, not the scale
    # X coords
    left = ((bbox[0] * target_w) - pad_left) * original_width / resized_width
    right = ((bbox[2] * target_w) - pad_left) * original_width / resized_width

    # Y coords - using original_height / resized_height directly
    top = ((bbox[1] * target_h) - pad_top) * original_height / resized_height
    bottom = ((bbox[3] * target_h) - pad_top) * original_height / resized_height

    return left, top, right, bottom

def postprocess_text(text, cls = 'Text', text_format='markdown', table_format='latex', blank_text_in_figures=False):
    assert text_format in ['markdown', 'plain'], 'Unknown text format. Supported: markdown | plain'
    assert table_format in ['latex', 'HTML', 'markdown'], 'Unknown table format. Supported: latex | HTML | markdown'
    if cls != 'Table':
        if text_format == 'plain':
            text = convert_mmd_to_plain_text_ours(text)
    elif table_format == 'HTML':
        text = latex_table_to_html(text)
    elif table_format == 'markdown':
        text = convert_html_tables_to_markdown(latex_table_to_html(text))
    if blank_text_in_figures and cls == 'Picture':
        text = ''
    return text

def remove_nemotron_formatting(text):
   text = text.replace('<tbc>', '')
   text = text.replace('\\<|unk|\\>', '')
   text = text.replace('\\unknown', '')
   return text

def convert_mmd_to_plain_text_ours(mmd_text):
    mmd_text = re.sub(r'<sup>(.*?)</sup>', r'^{\\1}', mmd_text, flags=re.DOTALL)
    mmd_text = re.sub(r'<sub>(.*?)</sub>', r'_{\\1}', mmd_text, flags=re.DOTALL)
    mmd_text = mmd_text.replace('<br>', '\n')

    # Remove headers (e.g., ##)
    mmd_text = re.sub(r'#+\s', '', mmd_text)

    # Remove bold (e.g., **)
    mmd_text = re.sub(r'\*\*(.*?)\*\*', r'\1', mmd_text)
    # Remove italic (e.g., *)
    mmd_text = re.sub(r'\*(.*?)\*', r'\1', mmd_text)
    # Remove emphasized text formatting (e.g., _)
    mmd_text = re.sub(r'(?<!\w)_([^_]+)_', r'\1', mmd_text)

    return mmd_text.strip()


if __name__ == "__main__":
    import argparse

    from PIL import Image

    parser = argparse.ArgumentParser(description="Postprocess raw Nemotron Parse output into structured JSON.")
    parser.add_argument("raw", help="Path to raw model output (.txt)")
    parser.add_argument("image", help="Path to the source image (for bbox coordinate transform)")
    parser.add_argument("-o", "--output", help="Output path (default: <raw>.json)")
    parser.add_argument("--table-format", choices=["markdown", "HTML", "latex"], default="markdown",
                        help="Table output format (default: markdown)")
    args = parser.parse_args()

    raw = Path(args.raw).read_text()
    image = Image.open(args.image)

    classes, bboxes, texts = extract_classes_bboxes(raw)
    bboxes = [transform_bbox_to_original(bbox, image.width, image.height) for bbox in bboxes]
    texts = [postprocess_text(text, cls=cls, table_format=args.table_format) for text, cls in zip(texts, classes)]

    regions = [
        {"class": cls, "bbox": list(bbox), "text": txt}
        for cls, bbox, txt in zip(classes, bboxes, texts)
    ]

    stem = Path(args.output) if args.output else Path(args.raw).with_suffix("")

    # JSON
    json_path = stem.with_suffix(".json")
    json_path.write_text(json.dumps(regions, indent=2))

    # Markdown
    md_path = stem.with_suffix(".md")
    md_lines = []
    for cls, txt in zip(classes, texts):
        md_lines.append(f"<!-- {cls} -->\n{txt}\n")
    md_path.write_text("\n".join(md_lines))

    # Annotated image
    from PIL import ImageDraw
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    for bbox in bboxes:
        draw.rectangle((bbox[0], bbox[1], max(bbox[0], bbox[2]), max(bbox[1], bbox[3])), outline="red", width=2)
    ann_path = stem.with_name(stem.name + "_annotated").with_suffix(Path(args.image).suffix)
    annotated.save(ann_path, quality=85)

    print(f"Saved to {json_path}, {md_path}, {ann_path}")
