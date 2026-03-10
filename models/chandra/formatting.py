import re

from bs4 import BeautifulSoup

from models.firered.formatting import html_tables_to_markdown


def _html_to_markdown(html: str) -> str:
    """Convert Chandra HTML output to clean markdown.

    Handles headings, paragraphs, lists, and tables. Strips layout divs
    and data-bbox/data-label attributes.
    """
    # Convert HTML tables to markdown pipe tables (regex on raw string)
    html = html_tables_to_markdown(html)

    soup = BeautifulSoup(html, "html.parser")

    # Convert headings to markdown syntax
    for tag in soup.find_all(["h1", "h2", "h3", "h4", "h5"]):
        level = int(tag.name[1])
        text = tag.get_text(strip=True)
        tag.replace_with(f"\n{'#' * level} {text}\n")

    # Convert <hr> to markdown
    for hr in soup.find_all("hr"):
        hr.replace_with("\n---\n")

    # Convert <br> to newlines
    for br in soup.find_all("br"):
        br.replace_with("\n")

    # Extract all text with newline separation between elements
    result = soup.get_text(separator="\n")

    # Clean up: collapse multiple blank lines
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def format_chandra_output(text: str) -> str:
    """Chandra outputs HTML natively. Convert to clean markdown."""
    return _html_to_markdown(text)
