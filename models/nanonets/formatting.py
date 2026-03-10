from models.firered.formatting import html_tables_to_markdown


def format_nanonets_output(text: str) -> str:
    """Full Nanonets formatting pipeline: HTML tables -> markdown pipe tables."""
    return html_tables_to_markdown(text)
