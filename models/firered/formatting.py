import re

from bs4 import BeautifulSoup

_HTML_TABLE_RE = re.compile(r"<table.*?>.*?</table>", re.DOTALL)


def _html_table_to_markdown(match: re.Match) -> str:
    """Convert a single HTML table to a markdown pipe table."""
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

    # First row is always the header (no multi-row merge heuristic)
    lines = []
    for i, row in enumerate(grid):
        lines.append("| " + " | ".join(row) + " |")
        if i == 0:
            lines.append("| " + " | ".join(["---"] * ncols) + " |")
    return "\n" + "\n".join(lines) + "\n"


def html_tables_to_markdown(text: str) -> str:
    """Replace all HTML tables with markdown pipe tables."""
    return _HTML_TABLE_RE.sub(_html_table_to_markdown, text)


def format_firered_output(text: str) -> str:
    """Full FireRed formatting pipeline: HTML tables -> markdown pipe tables."""
    return html_tables_to_markdown(text)
