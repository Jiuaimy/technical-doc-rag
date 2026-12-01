from dataclasses import dataclass

from markdown_it import MarkdownIt


@dataclass
class Section:
    heading_path: list[str]
    content: str
    page: int | None = None


def split_markdown(source: str, fallback_title: str) -> tuple[str, list[Section]]:
    source = source.replace("\r\n", "\n").replace("\r", "\n")
    lines = source.split("\n")
    tokens = MarkdownIt().parse(source)
    title = fallback_title
    found_title = False
    headings: list[tuple[int, str]] = []
    sections: list[Section] = []
    body_start = 0

    # shortcut: one chunk per section until embedding requires a token budget.
    for index, token in enumerate(tokens):
        if token.type != "heading_open" or token.level != 0 or token.map is None:
            continue
        start, end = token.map
        body = "\n".join(lines[body_start:start]).strip()
        if body:
            sections.append(Section([name for _, name in headings], body))

        depth = int(token.tag[1])
        heading = tokens[index + 1].content.strip()
        while headings and headings[-1][0] >= depth:
            headings.pop()
        if heading:
            headings.append((depth, heading))
            if depth == 1 and not found_title:
                title = heading
                found_title = True
        body_start = end

    body = "\n".join(lines[body_start:]).strip()
    if body:
        sections.append(Section([name for _, name in headings], body))
    if not sections:
        raise ValueError("Markdown contains no section body")
    return title, sections
