import re
from dataclasses import dataclass

from pdfplumber.page import Page
from pdfplumber.table import Table
from pdfplumber.utils import cluster_objects

from .markdown import Section

LINE_TOLERANCE = 2.8
GUTTER_MIN_WIDTH = 16
ALIGNMENT_TOLERANCE = 3
MAX_TABLE_EDGES_PER_PAGE = 600
MAX_LAYOUT_WORDS_PER_PAGE = 5000
CONTINUED = re.compile(r"(?:\bcontinued\b|\bcont\.|续表|接上页)", re.IGNORECASE)
BOLD_FONT = re.compile(r"bold|semibold|demi|black|heavy", re.IGNORECASE)


@dataclass(frozen=True)
class TableHeader:
    names: tuple[str, ...]
    edges: tuple[float, ...]
    header_page: int
    last_page: int
    reaches_page_end: bool


def text_lines(words: list[dict]) -> list[list[dict]]:
    return [sorted(row, key=lambda word: word["x0"])
            for row in cluster_objects(words, "top", tolerance=LINE_TOLERANCE)]


def line_text(row: list[dict]) -> str:
    return " ".join(word["text"] for word in row)


def column_gutter(rows: list[list[dict]], page: Page) -> float | None:
    center = page.bbox[0] + page.width / 2
    margin = page.width * 0.14
    intervals = [
        (left["x1"], right["x0"])
        for row in rows for left, right in zip(row, row[1:])
        if right["x0"] - left["x1"] >= GUTTER_MIN_WIDTH
        and left["x1"] < center + margin and right["x0"] > center - margin
    ]
    guesses = {center, *(max(center - margin, min(center + margin, (start + end) / 2)) for start, end in intervals)}
    spans = [(row[0]["x0"], row[-1]["x1"]) for row in rows]
    scores = []
    for point in guesses:
        supporting = sum(start + 5 < point < end - 5 for start, end in intervals)
        crossing = sum(start < point < end for start, end in spans) - supporting
        if supporting >= 3 and supporting > crossing:
            scores.append((supporting - crossing, -abs(point - center), point))
    return max(scores)[2] if scores else None


def prose_sections(rows: list[list[dict]], page: Page, path: list[str], number: int) -> tuple[list[Section], bool]:
    if not rows:
        return [], False
    gutter = column_gutter(rows, page)
    if gutter is None:
        return [Section(path, "\n".join(map(line_text, rows)), page=number)], False

    sections = []
    left: list[str] = []
    right: list[str] = []

    def flush_columns() -> None:
        if left:
            sections.append(Section([*path, "左栏"], "\n".join(left), page=number))
            left.clear()
        if right:
            sections.append(Section([*path, "右栏"], "\n".join(right), page=number))
            right.clear()

    for row in rows:
        left_words = [word for word in row if word["x1"] <= gutter]
        right_words = [word for word in row if word["x0"] >= gutter]
        straddles = len(left_words) + len(right_words) != len(row)
        narrow_gap = left_words and right_words and right_words[0]["x0"] - left_words[-1]["x1"] < GUTTER_MIN_WIDTH
        if straddles or narrow_gap:
            flush_columns()
            sections.append(Section(path, line_text(row), page=number))
        else:
            if left_words:
                left.append(line_text(left_words))
            if right_words:
                right.append(line_text(right_words))
    flush_columns()
    return sections, True


def inside(x: float, y: float, bbox: tuple) -> bool:
    x0, top, x1, bottom = bbox
    return x0 <= x <= x1 and top <= y <= bottom


def bold_header(page: Page, table: Table, first_row: tuple[str, ...]) -> bool:
    if not all(first_row) or len(set(first_row)) != len(first_row) or not all(table.rows[0].cells):
        return False
    if any(re.search(r"\d", value) for value in first_row):
        return False
    first_box = table.rows[0].bbox
    chars = [char for char in page.chars if char["text"].strip()
             and inside((char["x0"] + char["x1"]) / 2, (char["top"] + char["bottom"]) / 2, first_box)]
    return bool(chars) and sum(bool(BOLD_FONT.search(char["fontname"])) for char in chars) >= 0.8 * len(chars)


def table_sections(
    page: Page, table: Table, path: list[str], number: int, prior: TableHeader | None, caption: str,
) -> tuple[list[Section], TableHeader | None]:
    cells = [tuple(" ".join((cell or "").split()) for cell in row) for row in table.extract()]
    if not cells:
        return [], None
    edges = tuple(sorted({edge for column in table.columns for edge in (column.bbox[0], column.bbox[2])}))
    return table_row_sections(
        cells, edges, path, number, prior, caption,
        own_header=len(cells) > 1 and bold_header(page, table, cells[0]),
        near_top=table.bbox[1] <= page.height * 0.35, near_bottom=table.bbox[3] >= page.height * 0.65,
    )


def table_row_sections(
    cells: list[tuple[str, ...]], edges: tuple[float, ...], path: list[str], number: int,
    prior: TableHeader | None, caption: str, *, own_header: bool, near_top: bool, near_bottom: bool,
) -> tuple[list[Section], TableHeader | None]:
    labels: tuple[str, ...] = ()
    header_page = number
    matches_grid = prior is not None and len(edges) == len(prior.edges) and len(cells[0]) == len(prior.names) and all(
        abs(left - right) <= ALIGNMENT_TOLERANCE for left, right in zip(edges, prior.edges)
    )
    if own_header:
        labels, cells = cells[0], cells[1:]
    elif matches_grid and prior.last_page == number - 1 and prior.reaches_page_end and near_top:
        if cells[0] == prior.names:
            labels, cells = cells[0], cells[1:]
        elif CONTINUED.search(caption):
            labels, header_page = prior.names, prior.header_page
    headings = [*path, "表格"]
    if labels:
        headings.extend([" | ".join(labels), f"表头见第 {header_page} 页"])
    sections = [Section(headings, " | ".join(row), page=number) for row in cells if any(row)]
    header = TableHeader(labels, edges, header_page, number, near_bottom) if labels else None
    return sections, header


def layout_sections(page: Page, title: str, number: int, prior: TableHeader | None) -> tuple[list[Section], TableHeader | None]:
    path = [title, f"第 {number} 页"]
    all_words = page.extract_words()
    if len(all_words) > MAX_LAYOUT_WORDS_PER_PAGE:
        return [], None
    tables = sorted(page.find_tables(), key=lambda table: (table.bbox[1], table.bbox[0])) if len(page.edges) <= MAX_TABLE_EDGES_PER_PAGE else []
    words = [word for word in all_words
             if not any(inside((word["x0"] + word["x1"]) / 2, (word["top"] + word["bottom"]) / 2, table.bbox) for table in tables)]
    sections = []
    remaining = text_lines(words)
    if not tables:
        prose, changed = prose_sections(remaining, page, path, number)
        return (prose if changed else []), None
    last_header = None
    for index, table in enumerate(tables):
        above = [row for row in remaining if row[0]["top"] < table.bbox[1]]
        remaining = remaining[len(above):]
        prose, _ = prose_sections(above, page, path, number)
        sections.extend(prose)
        caption = line_text(above[-1]) if above and table.bbox[1] - above[-1][0]["bottom"] <= 42 else ""
        extracted, last_header = table_sections(page, table, path, number, prior if index == 0 else None, caption)
        sections.extend(extracted)
    prose, _ = prose_sections(remaining, page, path, number)
    sections.extend(prose)
    return sections, last_header
