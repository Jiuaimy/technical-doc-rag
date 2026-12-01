import re
from contextlib import ExitStack
from functools import lru_cache
from html import escape
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile

from bs4 import BeautifulSoup
from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.text.paragraph import Paragraph
from lxml.etree import XMLSyntaxError
from pdfminer.pdfexceptions import PDFException
from pdfplumber import open as open_layout
from pypdfium2 import PdfDocument, PdfiumError

from .markdown import Section, split_markdown
from .pdf_layout import layout_sections
from .table_lines import MARKDOWN_TABLE_LINE

MAX_PDF_PAGES = 100
MAX_OCR_PAGES = 20
MAX_DOCUMENT_CHUNKS = 512
MAX_UNPACKED_DOCX_BYTES = 32 * 1024 * 1024
CHUNK_LIMIT = 350
STRONG_CHUNK_BOUNDARY = re.compile(r"[。！？][”’」』）】]*|[.!?](?=\s)|\n[ \t]*\n|\n(?=[ \t]*(?:[-*+] |\d+[.)] |\||```|~~~))")
HEADINGS = {f"h{level}" for level in range(1, 7)}


class InvalidDocument(ValueError):
    pass


def html_sections(source: str, fallback_title: str) -> tuple[str, list[Section]]:
    soup = BeautifulSoup(source, "html.parser")
    root = soup.find("main") or soup.find("article") or soup.body or soup
    for node in root.select("script, style, nav, footer, aside, noscript, template, [hidden], [aria-hidden='true']"):
        if node.parent is not None:
            node.decompose()
    first_title = root.find("h1") or soup.title
    title = first_title.get_text(" ", strip=True) if first_title else fallback_title
    headings: list[tuple[int, str]] = []
    paragraphs: list[str] = []
    sections: list[Section] = []

    for node in root.select("h1,h2,h3,h4,h5,h6,p,li,pre,tr,blockquote,dt,dd"):
        if node.find_parent(["pre", "tr", "li", "blockquote"]):
            continue
        if node.name in HEADINGS:
            if paragraphs:
                sections.append(Section([name for _, name in headings], "\n".join(paragraphs)))
                paragraphs = []
            level = int(node.name[1])
            while headings and headings[-1][0] >= level:
                headings.pop()
            value = node.get_text(" ", strip=True)
            if value:
                headings.append((level, value))
            continue
        if node.name == "tr":
            value = " | ".join(cell.get_text(" ", strip=True) for cell in node.find_all(["td", "th"], recursive=False))
        elif node.name == "pre":
            value = node.get_text().strip()
        else:
            value = node.get_text(" ", strip=True)
        if value:
            paragraphs.append(value)

    if paragraphs:
        sections.append(Section([name for _, name in headings], "\n".join(paragraphs)))
    if not sections:
        fallback_body = root.get_text("\n", strip=True)
        if not fallback_body or fallback_body == title:
            raise InvalidDocument("invalid_html")
        sections = [Section([title], fallback_body)]
    return title or fallback_title, sections


def docx_sections(source: bytes, fallback_title: str) -> tuple[str, list[Section]]:
    try:
        with ZipFile(BytesIO(source)) as archive:
            entries = archive.infolist()
            if len(entries) > 1024 or sum(item.file_size for item in entries) > MAX_UNPACKED_DOCX_BYTES:
                raise InvalidDocument("docx_package_too_large")
        document = Document(BytesIO(source))
        parts = []
        for block in document.iter_inner_content():
            if isinstance(block, Paragraph):
                style = block.style.name if block.style else ""
                heading = re.fullmatch(r"Heading ([1-6])", style or "")
                tag = f"h{heading[1]}" if heading else "h1" if style == "Title" else "p"
                parts.append(f"<{tag}>{escape(block.text)}</{tag}>")
            else:
                for row in block.rows:
                    cells = "".join(f"<td>{escape(cell.text)}</td>" for cell in row.cells)
                    parts.append(f"<table><tr>{cells}</tr></table>")
        title, sections = html_sections("".join(parts), fallback_title)
        return title, [Section(section.heading_path if section.heading_path[:1] == [title] else [title, *section.heading_path],
                               section.content) for section in sections]
    except InvalidDocument as error:
        if str(error) == "invalid_html":
            raise InvalidDocument("invalid_docx") from error
        raise
    except (BadZipFile, PackageNotFoundError, XMLSyntaxError, ValueError, KeyError, OSError, RuntimeError, NotImplementedError) as error:
        raise InvalidDocument("invalid_docx") from error


@lru_cache(maxsize=1)
def ocr_engine():
    from rapidocr import RapidOCR

    return RapidOCR(params={
        "Global.log_level": "error",
        "EngineConfig.onnxruntime.intra_op_num_threads": 2,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
    })


def pdf_sections(source: bytes, title: str) -> tuple[str, list[Section]]:
    sections = []
    ocr_count = 0
    try:
        with PdfDocument(source) as document, ExitStack() as resources:
            if len(document) > MAX_PDF_PAGES:
                raise InvalidDocument("too_many_pdf_pages")
            try:
                layout = resources.enter_context(open_layout(BytesIO(source)))
                layout_pages = layout.pages
            except (PDFException, ValueError):
                layout_pages = []
            header = None
            for index in range(len(document)):
                page = document[index]
                try:
                    text_page = page.get_textpage()
                    try:
                        content = text_page.get_text_bounded().replace("\r\n", "\n").strip()
                    finally:
                        text_page.close()
                    structured = []
                    if content and index < len(layout_pages):
                        layout_page = layout_pages[index]
                        try:
                            structured, header = layout_sections(layout_page, title, index + 1, header)
                        except (PDFException, ValueError):
                            header = None
                        finally:
                            layout_page.close()
                    elif content:
                        header = None
                    if not content:
                        from .scanned_layout import scanned_sections

                        ocr_count += 1
                        if ocr_count > MAX_OCR_PAGES:
                            raise InvalidDocument("too_many_ocr_pages")
                        scale = min(2.5, 2200 / max(page.get_width(), page.get_height()))
                        bitmap = page.render(scale=scale, rev_byteorder=True, prefer_bgrx=False)
                        try:
                            image = bitmap.to_pil().convert("RGB")
                            recognition = ocr_engine()(image)
                            content = "\n".join(recognition.txts or ())
                            structured, header = scanned_sections(image, recognition, title, index + 1, scale, header)
                        finally:
                            bitmap.close()
                    if structured:
                        sections.extend(structured)
                    elif content.strip():
                        sections.append(Section([title, f"第 {index + 1} 页"], content, page=index + 1))
                finally:
                    page.close()
    except PdfiumError as error:
        raise InvalidDocument("invalid_pdf") from error
    if not sections:
        raise InvalidDocument("pdf_no_text")
    return title, sections


def prepare_chunks(source: bytes, filename: str) -> tuple[str, list[Section]]:
    path = PurePosixPath(filename)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        title, sections = pdf_sections(source, path.stem)
    elif suffix == ".docx":
        title, sections = docx_sections(source, path.stem)
    elif suffix in {".html", ".htm"}:
        title, sections = html_sections(source.decode("utf-8-sig"), path.stem)
    else:
        try:
            title, sections = split_markdown(source.decode("utf-8-sig"), path.stem)
        except ValueError as error:
            raise InvalidDocument("invalid_markdown") from error

    chunks = []
    for section in sections:
        remaining = section.content
        while remaining:
            stop = len(remaining)
            if stop > CHUNK_LIMIT:
                # Favor complete sentences and paragraph boundaries over later soft wraps.
                strong = max((match.end() for match in STRONG_CHUNK_BOUNDARY.finditer(remaining, CHUNK_LIMIT // 3, CHUNK_LIMIT + 1)
                              if match.end() <= CHUNK_LIMIT), default=0)
                if strong:
                    stop = strong
                else:
                    soft = max(remaining.rfind(mark, CHUNK_LIMIT // 2, CHUNK_LIMIT) for mark in ("\n", " ", "\t"))
                    stop = soft + 1 if soft >= 0 else CHUNK_LIMIT
                if suffix in {".md", ".markdown"}:
                    for row in MARKDOWN_TABLE_LINE.finditer(remaining, 0, 2 * CHUNK_LIMIT + 1):
                        if row.start() >= stop:
                            break
                        if row.start() < stop < row.end() and row.end() - row.start() <= CHUNK_LIMIT:
                            stop = row.start() or row.end()
                            break
            chunks.append(Section(section.heading_path, remaining[:stop].strip(), section.page))
            remaining = remaining[stop:].lstrip()
            if len(chunks) > MAX_DOCUMENT_CHUNKS:
                raise InvalidDocument("too_many_chunks")
    return title[:300], chunks
