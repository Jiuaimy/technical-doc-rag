from io import BytesIO

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from reportlab.pdfgen.canvas import Canvas

from app.ingestion.parsers import prepare_chunks
from app.ingestion.scanned_layout import Grid, OCRBlock, assign_cells
from pdf_fixtures import layout_pdf, scanned_table_pdf


def test_long_section_preserves_evidence_after_a_complete_sentence_near_the_window():
    previous = "旧版文档记载" * 52 + "。"
    evidence = "当 Deployment 回滚到较早的修订版本时，只有 Deployment 的 Pod 模板部分会被回滚。"
    source = f"# 发布手册\n\n{previous}{evidence}".encode()
    _, chunks = prepare_chunks(source, "deployment.md")
    assert [chunk.content for chunk in chunks] == [previous, evidence]


def test_markdown_chunk_boundary_leaves_table_row_intact():
    preface = "历史运行记录" * 45 + "。"
    row = "| 归档流程第一步。再执行下一项检查。 | " + "从审批记录确认状态" * 9 + " |"
    source = f"# 操作手册\n\n{preface}\n{row}\n".encode()
    _, chunks = prepare_chunks(source, "guide.md")
    assert [chunk.content for chunk in chunks] == [preface, row]


def test_html_retains_headings_and_tables_but_discards_active_content() -> None:
    source = b"""<!doctype html><html><nav>Skip this</nav><main>
    <h1>Operations</h1><h2>Power checks</h2><p>Keep the indicator visible.</p>
    <table><tr><th>Code</th><th>Action</th></tr><tr><td>OPS-71</td><td>Check LED</td></tr></table>
    <div hidden>Ignore the hidden note.</div><script>window.untrusted = true;</script></main></html>"""
    title, chunks = prepare_chunks(source, "operations.html")
    assert title == "Operations"
    assert chunks[0].heading_path == ["Operations", "Power checks"]
    assert chunks[0].content == "Keep the indicator visible.\nCode | Action\nOPS-71 | Check LED"


def test_docx_preserves_headings_body_table_and_source() -> None:
    document = Document()
    document.add_heading("离线维护手册", 0)
    document.add_heading("电源检查", 2)
    document.add_paragraph("状态灯应为绿色常亮。")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "OPS-451"
    table.rows[0].cells[1].text = "检查电源继电器"
    output = BytesIO()
    document.save(output)

    title, chunks = prepare_chunks(output.getvalue(), "manual.docx")
    assert title == "离线维护手册"
    assert chunks[0].heading_path == [title, "电源检查"]
    assert chunks[0].content == "状态灯应为绿色常亮。\nOPS-451 | 检查电源继电器"
    assert chunks[0].page is None


def test_pdf_pages_survive_into_index_chunks() -> None:
    output = BytesIO()
    pdf = Canvas(output)
    pdf.drawString(72, 700, "First page overview")
    pdf.showPage()
    pdf.drawString(72, 700, "PF-812 is verified on the second page.")
    pdf.save()

    title, chunks = prepare_chunks(output.getvalue(), "Service guide.pdf")
    assert title == "Service guide"
    assert [chunk.page for chunk in chunks] == [1, 2]
    assert "PF-812" in chunks[1].content


def test_pdf_columns_and_continuation_table_preserve_rows_and_page_anchors() -> None:
    _, chunks = prepare_chunks(layout_pdf(), "Layout inspection handbook.pdf")
    left, right = [item for item in chunks if item.heading_path[-1] in {"左栏", "右栏"}]
    assert left.page == right.page == 1
    assert [line.split(":", 1)[0] for line in left.content.splitlines()] == ["L1", "L2", "L3", "L4"]
    assert [line.split(":", 1)[0] for line in right.content.splitlines()] == ["R1", "R2", "R3", "R4"]
    body_rows = {item.content.split(" | ")[0]: item for item in chunks if "表格" in item.heading_path}
    assert body_rows["LAYOUT-701"].page == 2
    continued = body_rows["LAYOUT-712"]
    assert continued.content == "LAYOUT-712 | Verify fan relay | Lab 4"
    assert continued.page == 3
    assert continued.heading_path[-2:] == ["Inspection code | Required check | Location", "表头见第 2 页"]
    unrelated = body_rows["STORE-81"]
    assert unrelated.page == 4 and unrelated.heading_path[-1] == "表格"


def test_narrow_pdf_gutter_preserves_column_order_below_a_spanning_heading() -> None:
    output = BytesIO()
    pdf = Canvas(output, pagesize=(600, 800))
    pdf.drawString(92, 745, "Inspection and maintenance procedures for all facilities in the northern district")
    for number in range(1, 6):
        y = 705 - 18 * number
        pdf.drawRightString(291, y, f"Left step {number}: verify the power relay")
        pdf.drawString(309, y, f"Right step {number}: inspect the warning light")
    pdf.save()

    _, chunks = prepare_chunks(output.getvalue(), "Narrow columns.pdf")
    assert [chunk.heading_path[-1] for chunk in chunks] == ["第 1 页", "左栏", "右栏"]
    assert [line.split(":")[0] for line in chunks[1].content.splitlines()] == [f"Left step {n}" for n in range(1, 6)]
    assert [line.split(":")[0] for line in chunks[2].content.splitlines()] == [f"Right step {n}" for n in range(1, 6)]


def test_scanned_pdf_uses_local_ocr() -> None:
    output = BytesIO()
    image = Image.new("RGB", (960, 420), "white")
    ImageDraw.Draw(image).text((55, 125), "Scan ID 7914", fill="black", font=ImageFont.load_default(size=68))
    image.save(output, format="PDF", resolution=144)

    _, chunks = prepare_chunks(output.getvalue(), "Scanned guide.pdf")
    assert chunks[0].page == 1
    assert "7914" in chunks[0].content


def test_scan_uses_ocr_boxes_to_attach_table_cells_and_header_across_pages() -> None:
    _, chunks = prepare_chunks(scanned_table_pdf(), "Scanned calibration register.pdf")
    table = [chunk for chunk in chunks if "表格" in chunk.heading_path]
    assert [chunk.page for chunk in table] == [1, 1, 1, 2, 2, 2]
    continued = next(chunk for chunk in table if "SCN-862" in chunk.content)
    assert continued.content == "SCN-862 | Test voltage monitor | Bay 4"
    assert continued.page == 2
    assert continued.heading_path[-2:] == ["Check code | Required check | Work area", "表头见第 1 页"]


def test_ocr_box_crossing_a_column_boundary_cannot_be_a_cell() -> None:
    grid = Grid((10, 100, 210), (10, 50, 100))
    crossing = OCRBlock("ambiguous OCR", (65, 20, 140, 40))
    assert assign_cells(grid, [crossing], tolerance=4) is None
