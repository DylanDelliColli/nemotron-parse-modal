import re


_CELL_TOKEN = re.compile(r"<(fcel|lcel|ecel)>")


def _parse_token_table(text: str) -> list[list[str]]:
    """Parse PaddleOCR-VL cell/row tokens into a 2D grid.

    Token format:
      <fcel>content  — cell with content
      <lcel>         — empty/continuation cell
      <ecel>         — end cell (may have trailing content)
      <nl>           — row separator

    Cell content can span multiple real newlines (e.g. multi-line addresses).
    """
    # Split into rows on <nl>
    rows = text.split("<nl>")
    grid: list[list[str]] = []

    for row in rows:
        # Find all cell tokens and extract content between them
        tokens = list(_CELL_TOKEN.finditer(row))
        if not tokens:
            continue

        cells: list[str] = []
        for i, tok in enumerate(tokens):
            # Content runs from end of this token to start of next token (or end of string)
            start = tok.end()
            end = tokens[i + 1].start() if i + 1 < len(tokens) else len(row)
            content = row[start:end].strip()
            # Collapse internal newlines to spaces for table cells
            content = " ".join(content.split())
            cells.append(content)

        if cells:
            grid.append(cells)

    return grid


def _grid_to_markdown(grid: list[list[str]]) -> str:
    """Convert a 2D grid to a markdown pipe table."""
    if not grid:
        return ""

    ncols = max(len(r) for r in grid)
    for row in grid:
        while len(row) < ncols:
            row.append("")

    # Strip trailing empty columns
    while ncols > 1 and all(row[ncols - 1] == "" for row in grid):
        ncols -= 1
        for row in grid:
            row.pop()

    for row in grid:
        for i, cell in enumerate(row):
            row[i] = cell.replace("|", "\\|")

    lines = []
    for i, row in enumerate(grid):
        lines.append("| " + " | ".join(row) + " |")
        if i == 0:
            lines.append("| " + " | ".join(["---"] * ncols) + " |")
    return "\n".join(lines)


def format_paddleocr_output(text: str) -> str:
    """Full PaddleOCR-VL formatting pipeline: token tables -> markdown pipe tables."""
    # Check if the text contains any cell tokens at all
    if not _CELL_TOKEN.search(text):
        return text

    grid = _parse_token_table(text)
    if not grid:
        return text

    return _grid_to_markdown(grid)
