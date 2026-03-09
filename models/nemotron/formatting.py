import re
from bs4 import BeautifulSoup

_TAGS_RE = re.compile(r"<x_[\d.]+>|<y_[\d.]+>|<class_[^>]+>")

def skip_whitespace(text, i):
    """Advance index i past any whitespace."""
    while i < len(text) and text[i].isspace():
        i += 1
    return i

def parse_braced_argument(text, i):
    """
    Given text and an index i that should point at an opening '{',
    return a tuple (argument_content, new_index) where argument_content is the full
    string inside the balanced braces and new_index is the position just after the matching '}'.
    """
    if i >= len(text) or text[i] != '{':
        raise ValueError("Expected '{' at position {}".format(i))
    i += 1  # skip the opening brace
    start = i
    level = 1
    while i < len(text) and level > 0:
        if text[i] == '{':
            level += 1
        elif text[i] == '}':
            level -= 1
        i += 1
    if level != 0:
        raise ValueError("Unbalanced braces starting at position {}".format(start-1))
    # The argument content is from start to i-1 (excluding the closing brace)
    return text[start:i-1], i

def parse_command(text, i):
    """
    Parse a \\multirow or \\multicolumn command starting at index i.
    """
    if text.startswith(r"\multirow", i):
        command_name = r"\multirow"
        i += len(r"\multirow")
    elif text.startswith(r"\multicolumn", i):
        command_name = r"\multicolumn"
        i += len(r"\multicolumn")
    else:
        raise ValueError("Expected \\multirow or \\multicolumn at position {}".format(i))

    i = skip_whitespace(text, i)
    args = []
    for arg_index in range(3):
        if i >= len(text) or text[i] != '{':
            raise ValueError("Expected '{' for argument {} at position {}".format(arg_index+1, i))
        arg_content, i = parse_braced_argument(text, i)
        processed_arg = clean_multi_cells(arg_content)
        if arg_index == 2:
            processed_arg = re.sub(r'(?<!\\)&', r'\\&', processed_arg)
        args.append(processed_arg)
        if arg_index < 2:
            i = skip_whitespace(text, i)
    command_text = f"{command_name}{{{args[0]}}}{{{args[1]}}}{{{args[2]}}}"
    return command_text, i

def clean_multi_cells(text):
    """
    Process an arbitrary LaTeX text string and look for occurrences of \\multirow or \\multicolumn commands.
    """
    result = []
    i = 0
    while i < len(text):
        idx_multi = text.find(r"\multirow", i)
        idx_multiC = text.find(r"\multicolumn", i)

        if idx_multi == -1 and idx_multiC == -1:
            result.append(text[i:])
            break
        if idx_multi == -1:
            next_idx = idx_multiC
        elif idx_multiC == -1:
            next_idx = idx_multi
        else:
            next_idx = min(idx_multi, idx_multiC)

        result.append(text[i:next_idx])
        command_text, new_index = parse_command(text, next_idx)
        result.append(command_text)
        i = new_index
    return ''.join(result)

def parse_brace(s, pos):
    if pos >= len(s) or s[pos] != '{':
        raise ValueError("Expected '{' at position %d" % pos)
    pos += 1
    content = ""
    depth = 1
    while pos < len(s) and depth:
        char = s[pos]
        if char == '{':
            depth += 1
            content += char
        elif char == '}':
            depth -= 1
            if depth:
                content += char
        else:
            content += char
        pos += 1
    if depth != 0:
        raise ValueError("Unmatched '{' in string.")
    return content, pos

def parse_command_merge(s, pos):
    if s.startswith(r"\multirow", pos):
        newpos = pos + len(r"\multirow")
        rowspan, newpos = parse_brace(s, newpos)
        width, newpos = parse_brace(s, newpos)
        content, newpos = parse_brace(s, newpos)
        index_mr = content.find(r"\multirow")
        index_mc = content.find(r"\multicolumn")
        if index_mr == -1 and index_mc == -1:
            return {"rowspan": rowspan.strip(), "width": width.strip(), "content": content.strip()}, newpos
        else:
            indices = [i for i in (index_mr, index_mc) if i != -1]
            first_index = min(indices)
            inner, _ = parse_command_merge(content, first_index)
            merged = {"rowspan": rowspan.strip(), "width": width.strip()}
            merged.update(inner)
            return merged, newpos

    elif s.startswith(r"\multicolumn", pos):
        newpos = pos + len(r"\multicolumn")
        colspan, newpos = parse_brace(s, newpos)
        alignment, newpos = parse_brace(s, newpos)
        content, newpos = parse_brace(s, newpos)
        index_mr = content.find(r"\multirow")
        index_mc = content.find(r"\multicolumn")
        if index_mr == -1 and index_mc == -1:
            return {"colspan": colspan.strip(), "alignment": alignment.strip(), "content": content.strip()}, newpos
        else:
            indices = [i for i in (index_mr, index_mc) if i != -1]
            first_index = min(indices)
            inner, _ = parse_command_merge(content, first_index)
            merged = {"colspan": colspan.strip(), "alignment": alignment.strip()}
            merged.update(inner)
            return merged, newpos

    return None, pos

def extract_merged_commands(s):
    pos = 0
    results = []
    while pos < len(s):
        if s[pos] == '\\':
            res, newpos = parse_command_merge(s, pos)
            if res is not None:
                results.append(res)
                pos = newpos
                continue
        pos += 1
    return results

def remove_tags(html, tags_to_remove):
    soup = BeautifulSoup(html, "html.parser")
    for tag_name in tags_to_remove:
        for tag in soup.find_all(tag_name):
            tag.unwrap()
    return str(soup)

def convert_th_to_td(html):
    soup = BeautifulSoup(html)
    for th_tag in soup.find_all('th'):
        th_tag.name = 'td'
    return str(soup)

def replace_italic(text):
    pattern = re.compile(r'(?<!\\)_(.*?)(?<!\\)_')

    def italic_replacer(match):
        content = match.group(1)
        content = content.replace(r'\_', '_')
        return f"<i>{content}</i>"

    return pattern.sub(italic_replacer, text)


def replace_bold(text):
    pattern = re.compile(r'(?<!\\)\*\*(.*?)(?<!\\)\*\*')

    def bold_replacer(match):
        content = match.group(1)
        content = content.replace(r'\*', '*')
        return f"<b>{content}</b>"

    return pattern.sub(bold_replacer, text)

def latex_table_to_html(latex_str, add_head_body = False):
    table_pattern = r'\\begin{tabular}{([^}]*)}\s*(.*?)\\end{tabular}'

    def process_cell(cell):
        cell = cell.strip()

        out = extract_merged_commands(cell)
        if len(out) > 0:
            cell = process_cell(out[0]["content"])["content"]
            rowspan = int(out[0].get("rowspan", "1"))
            colspan = int(out[0].get("colspan", "1"))
            return {
                "content": cell,
                "colspan": colspan,
                "rowspan": rowspan
            }

        cell = re.sub(r'\$([^$]*)\$', r'\1', cell)
        cell = re.sub(r'\\textbf{([^}]*)}', r'<b>\1</b>', cell)
        cell = re.sub(r'\\textit{([^}]*)}', r'<i>\1</i>', cell)
        cell = replace_italic(cell)
        cell = replace_bold(cell)
        cell = cell.replace("\\$", "$").replace("\\%", "%").replace("\\newline", "\n").replace("\\textless", "<").replace("\\textgreater", ">").replace("\\*", "*").replace("\\_", "_").replace("\\backslash", "\\")

        cell = cell.replace(r'\&', '&')
        cell = cell.replace('<tbc>', '')
        cell = cell.replace('\\unknown', '').replace('\\<|unk|\\>', '').replace('<u>', '<underline>').replace('</u>', '</underline>')
        return {
            'content': cell,
            'colspan': 1,
            'rowspan': 1
        }

    def split_row(input_string):
        return re.split(r'(?<!\\)&', input_string)

    def convert_table(match):
        format_spec, content = match.groups()

        html = ['<table>']

        multirow_tracker = set()

        rows = re.split(r'\\\\', content)
        current_row = 0

        for row in rows:
            if not row.strip():
                continue

            row = row.strip()

            if '\\hline' in row:
                row = row.replace('\\hline', '')
                if not row.strip():
                    continue

            row = clean_multi_cells(row)

            cells = split_row(row)
            processed_cells = [process_cell(cell) for cell in cells]

            def split_lines(text):
                parts = re.split(r'(?:\n|<br\s*/?>)+', text)
                return parts if parts is not None else ['']

            line_lists = [split_lines(cell['content']) for cell in processed_cells]
            max_lines = max(len(lst) for lst in line_lists) if line_lists else 1

            for line_idx in range(max_lines):
                if add_head_body:
                    if current_row == 0:
                        html.append(' <thead>')
                    if current_row == 1:
                        html.append(' <tbody>')
                html.append('  <tr>')
                current_col = 0

                for col_idx, cell in enumerate(processed_cells):
                    content_segment = line_lists[col_idx][line_idx] if line_idx < len(line_lists[col_idx]) else ''

                    attrs = []
                    if cell['colspan'] > 1:
                        attrs.append(f'colspan="{cell["colspan"]}"')
                    if cell['rowspan'] > 1 and line_idx == 0:
                        attrs.append(f'rowspan="{cell["rowspan"]}"')
                        for r in range(current_row + 1, current_row + cell['rowspan']):
                            for c in range(current_col, current_col + cell['colspan']):
                                multirow_tracker.add((r, c))

                    if cell['rowspan'] > 1 and line_idx > 0:
                        current_col += cell['colspan']
                        continue

                    if (current_row, current_col) in multirow_tracker and content_segment == '' and cell["colspan"] == 1 and cell["rowspan"] == 1:
                        current_col += cell['colspan']
                        continue

                    attr_str = ' ' + ' '.join(attrs) if attrs else ''
                    cell_tag = 'td'
                    html.append(f'    <{cell_tag}{attr_str}>{content_segment}</{cell_tag}>')
                    current_col += cell['colspan']

                if add_head_body and current_row == 0:
                    html.append(' </thead>')
                html.append('  </tr>')
                current_row += 1
        if add_head_body:
            html.append(' </tbody>')
        html.append('</table>')
        return '\n'.join(html)

    return re.sub(table_pattern, convert_table, latex_str, flags=re.DOTALL)

def convert_single_table(table):
    markdown_lines = []
    rows = table.find_all('tr')

    for i, row in enumerate(rows):
        cells = row.find_all(['td', 'th'])
        if not cells:
            continue

        row_data = []
        for cell in cells:
            cell_text = cell.get_text(separator=' ', strip=True)
            cell_text = cell_text.replace('|', '\\|')
            row_data.append(cell_text)

        markdown_lines.append('| ' + ' | '.join(row_data) + ' |')

        if i == 0:
            separator = '| ' + ' | '.join(['---'] * len(cells)) + ' |'
            markdown_lines.append(separator)

    return '\n'.join(markdown_lines)

def convert_html_tables_to_markdown(html_content):
    soup = BeautifulSoup(html_content, 'html.parser')

    tables = soup.find_all('table')

    if not tables:
        return html_content

    for table in tables:
        markdown_table = convert_single_table(table)

        replacement = soup.new_string('\n' + markdown_table + '\n')
        table.replace_with(replacement)

    return str(soup)


def strip_tags(text: str) -> str:
    """Remove Nemotron coordinate and class tags."""
    return _TAGS_RE.sub("", text)


def format_nemotron_output(text: str) -> str:
    """Full Nemotron formatting pipeline: strip tags -> LaTeX->HTML -> HTML->markdown."""
    text = strip_tags(text)
    text = latex_table_to_html(text)
    text = convert_html_tables_to_markdown(text)
    return text
