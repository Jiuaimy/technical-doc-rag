from io import BytesIO

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen.canvas import Canvas


def layout_pdf() -> bytes:
    output = BytesIO()
    canvas = Canvas(output, pagesize=letter, invariant=1)
    edges = (72, 190, 455, 538)

    def table(top: float, height: float, rows: list[tuple[str, ...]], header: bool = False) -> None:
        bottom = top - height * len(rows)
        for x in edges:
            canvas.line(x, bottom, x, top)
        for index in range(len(rows) + 1):
            y = top - index * height
            canvas.line(edges[0], y, edges[-1], y)
        for index, row in enumerate(rows):
            canvas.setFont("Helvetica-Bold" if index == 0 and header else "Helvetica", 11)
            for x, value in zip(edges, row, strict=False):
                canvas.drawString(x + 8, top - index * height - 18, value)

    canvas.setFont("Helvetica-Bold", 15)
    canvas.drawCentredString(306, 725, "Layout validation - electrical equipment service guide")
    canvas.setFont("Helvetica", 11)
    for row in range(4):
        y = 680 - row * 20
        canvas.drawString(70, y, f"L{row + 1}: Isolate the left work area.")
        canvas.drawString(325, y, f"R{row + 1}: Review the right work area.")
    canvas.showPage()

    canvas.setFont("Helvetica-Bold", 14)
    canvas.drawString(72, 712, "Inspection schedule")
    canvas.setFont("Helvetica", 11)
    canvas.drawString(72, 682, "Find the required check by the inspection code.")
    table(241, 28, [
        ("Inspection code", "Required check", "Location"),
        ("LAYOUT-701", "Check earth straps", "Lab 1"),
        ("LAYOUT-702", "Inspect coolant seal", "Lab 2"),
        ("LAYOUT-703", "Verify sensor harness", "Lab 3"),
    ], header=True)
    canvas.showPage()

    canvas.setFont("Helvetica-Bold", 14)
    canvas.drawString(72, 712, "Inspection schedule (continued)")
    table(686, 95, [
        ("LAYOUT-712", "Verify fan relay", "Lab 4"),
        ("LAYOUT-713", "Inspect temperature probe", "Lab 5"),
        ("LAYOUT-714", "Confirm grounding clip", "Lab 6"),
        ("LAYOUT-715", "Record motor speed", "Lab 7"),
        ("LAYOUT-716", "Inspect filter cover", "Lab 8"),
        ("LAYOUT-717", "Check filter clamp", "Lab 9"),
    ])
    canvas.showPage()

    canvas.setFont("Helvetica-Bold", 14)
    canvas.drawString(72, 712, "Unrelated storage register")
    table(686, 28, [
        ("STORE-81", "Spare clips", "Bay 1"),
        ("STORE-82", "Storage tags", "Bay 2"),
    ])
    canvas.save()
    return output.getvalue()


def scanned_table_pdf() -> bytes:
    edges = (70, 312, 730, 930)
    font = ImageFont.load_default(size=31)
    title_font = ImageFont.load_default(size=38)

    def scan(caption: str, top: int, rows: list[tuple[str, ...]], header: bool = False):
        page = Image.new("RGB", (1000, 1100), "white")
        pen = ImageDraw.Draw(page)
        height = 85
        bottom = top + height * len(rows)
        pen.text((edges[0], top - 58), caption, fill="black", font=title_font)
        if header:
            pen.rectangle((edges[0], top, edges[-1], top + height), fill="#d8d8d8")
        for x in edges:
            pen.line((x, top, x, bottom), fill="black", width=3)
        for index in range(len(rows) + 1):
            y = top + index * height
            pen.line((edges[0], y, edges[-1], y), fill="black", width=3)
        for index, row in enumerate(rows):
            for x, value in zip(edges[:-1], row, strict=True):
                pen.text((x + 15, top + index * height + 24), value, fill="black", font=font)
        return page

    first = scan("Calibration register", 650, [
        ("Check code", "Required check", "Work area"),
        ("SCN-831", "Verify light sensor", "Bay 1"),
        ("SCN-832", "Check cooling pipe", "Bay 2"),
        ("SCN-833", "Inspect grounding wire", "Bay 3"),
    ], header=True)
    second = scan("Calibration register (continued)", 150, [
        ("SCN-862", "Test voltage monitor", "Bay 4"),
        ("SCN-863", "Inspect power connector", "Bay 5"),
        ("SCN-864", "Read air pressure gauge", "Bay 6"),
    ])
    output = BytesIO()
    first.save(output, format="PDF", save_all=True, append_images=[second], resolution=160)
    return output.getvalue()
