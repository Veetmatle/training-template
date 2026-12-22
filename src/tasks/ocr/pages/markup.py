import re
from html import unescape

from tasks.ocr.text import normalize_text

TABLE = re.compile(
    r"^(?P<header>.*\|.*)\n"
    r"[ \t]*\|?(?:[ \t]*:?-+:?[ \t]*\|)+(?:[ \t]*:?-+:?)?[ \t]*$"
    r"(?P<rows>(?:\n.*\|.*)*)",
    re.MULTILINE,
)
CODE_FENCE = re.compile(r"^[ \t]*(```|~~~)[\w+-]*[ \t]*$", re.MULTILINE)
HEADING_MARKER = re.compile(r"^[ \t]*#{1,6}[ \t]+", re.MULTILINE)
TAG_END = r"(?:\s+[a-z-]+=(?:\"[^\"<>]*\"|\d+))*\s*/?>"
BLOCK_TAG = re.compile(rf"</?(table|thead|tbody|tr|th|td|br){TAG_END}")
INLINE_TAG = re.compile(rf"</?(b|i|u|sup|sub){TAG_END}")
BOLD_OR_CODE = re.compile(r"(?<![\w*`])(\*\*|`)(?![\s*`])(.+?)(?<![\s*`])\1(?![\w*`])")
ITALIC = re.compile(r"(?<![\w*])\*(?=\w)([^*\n]+)(?<=\w)\*(?![\w*])")
TABLE_EDGE = re.compile(r"(?=<table[\s>])|</table>")
HTML_ROW = re.compile(r"<tr(?:\s[^>]*)?>(.*?)(?=</tr>|<tr[\s>]|\Z)", re.DOTALL)
HTML_CELL = re.compile(r"<t[dh](\s[^>]*)?>(.*?)(?=</t[dh]>|<t[dh][\s>]|\Z)", re.DOTALL)
CELL_SPAN = re.compile(r"(col|row)span\s*=\W*(\d+)")

type Cell = tuple[str, str, str]
type Table = list[list[Cell]]


def strip_markdown(text: str) -> str:
    text = TABLE.sub(lambda table: (table["header"] + table["rows"]).replace("|", " "), text)
    text = CODE_FENCE.sub("", text)
    text = HEADING_MARKER.sub("", text)
    text = BLOCK_TAG.sub(" ", text)
    text = INLINE_TAG.sub("", text)
    text = BOLD_OR_CODE.sub(r"\2", text)
    return ITALIC.sub(r"\1", text)


def table_cell(content: str, columns: str = "1", rows: str = "1") -> Cell:
    return columns, rows, normalize_text(strip_markdown(unescape(content)))


def html_row(content: str) -> list[Cell]:
    cells = []
    for attributes, cell in HTML_CELL.findall(content):
        spans = dict(CELL_SPAN.findall(attributes))
        cells.append(table_cell(cell, spans.get("col", "1"), spans.get("row", "1")))
    return cells


def tables(text: str) -> list[Table]:
    found: list[Table] = []
    for part in TABLE_EDGE.split(text):
        if rows := HTML_ROW.findall(part):
            found.append(list(map(html_row, rows)))
        for table in TABLE.finditer(part):
            lines = (table["header"], *table["rows"].splitlines()[1:])
            found.append(
                [list(map(table_cell, line.strip().strip("|").split("|"))) for line in lines]
            )
    return found
