from bisect import bisect_right
from dataclasses import dataclass

import cv2
import numpy as np

from .markdown import Section
from .pdf_layout import TableHeader, inside, table_row_sections


@dataclass(frozen=True)
class Grid:
    x: tuple[int, ...]
    y: tuple[int, ...]

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return self.x[0], self.y[0], self.x[-1], self.y[-1]


@dataclass(frozen=True)
class OCRBlock:
    text: str
    bbox: tuple[float, float, float, float]

    @property
    def center(self) -> tuple[float, float]:
        left, top, right, bottom = self.bbox
        return (left + right) / 2, (top + bottom) / 2


def line_centers(projection: np.ndarray, span: int, offset: int) -> tuple[int, ...]:
    positions = np.flatnonzero(projection >= span * 0.2)
    tracks = np.split(positions, np.flatnonzero(np.diff(positions) > 1) + 1)
    if any(len(track) and projection[track].max() < span * 0.92 for track in tracks):
        return ()
    return tuple(offset + int(np.median(track)) for track in tracks if len(track))


def ruled_grids(gray: np.ndarray) -> list[Grid]:
    height, width = gray.shape
    binary = cv2.adaptiveThreshold(255 - gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, -4)
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(24, width // 24), 1)))
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(24, height // 32))))
    _, _, stats, _ = cv2.connectedComponentsWithStats(cv2.bitwise_or(horizontal, vertical))
    grids = []
    for left, top, wide, tall, _ in stats[1:]:
        if wide < width * 0.2 or tall < height * 0.07:
            continue
        crop = np.s_[top:top + tall, left:left + wide]
        x = line_centers(np.count_nonzero(vertical[crop], axis=0), tall, left)
        y = line_centers(np.count_nonzero(horizontal[crop], axis=1), wide, top)
        if 3 <= len(x) <= 21 and 3 <= len(y) <= 81 and min(np.diff(x)) >= 20 and min(np.diff(y)) >= 14:
            grids.append(Grid(x, y))
    return sorted(grids, key=lambda grid: (grid.y[0], grid.x[0]))


def assign_cells(grid: Grid, blocks: list[OCRBlock], tolerance: float) -> list[tuple[str, ...]] | None:
    cells = [[[] for _ in grid.x[1:]] for _ in grid.y[1:]]
    for block in blocks:
        x, y = block.center
        col, row = bisect_right(grid.x, x) - 1, bisect_right(grid.y, y) - 1
        left, top, right, bottom = block.bbox
        if not (0 <= row < len(cells) and 0 <= col < len(cells[0])):
            return None
        if (left < grid.x[col] - tolerance or right > grid.x[col + 1] + tolerance
                or top < grid.y[row] - tolerance or bottom > grid.y[row + 1] + tolerance):
            return None
        cells[row][col].append(block)
    rows = [tuple(" ".join(block.text for block in sorted(cell, key=lambda item: (item.bbox[1], item.bbox[0])))
                  for cell in row) for row in cells]
    return rows if sum(sum(bool(cell) for cell in row) >= 2 for row in rows) >= 2 else None


def shaded_header(gray: np.ndarray, grid: Grid, labels: tuple[str, ...]) -> bool:
    if len(grid.y) < 4 or not all(labels) or len(set(labels)) != len(labels) or any(any(char.isdigit() for char in item) for item in labels):
        return False
    left, _, right, _ = grid.bbox
    background = [float(np.median(gray[top + 4:bottom - 4, left + 4:right - 4]))
                  for top, bottom in zip(grid.y, grid.y[1:])]
    return background[0] >= 150 and all(value - background[0] >= 12 for value in background[1:])


def scanned_sections(
    image, recognized, title: str, number: int, scale: float, previous: TableHeader | None,
) -> tuple[list[Section], TableHeader | None]:
    if recognized.boxes is None or not recognized.txts or len(recognized.boxes) != len(recognized.txts) or len(recognized.boxes) < 4:
        return [], None
    blocks = [
        OCRBlock(" ".join(value.split()), (float(box[:, 0].min()), float(box[:, 1].min()),
                                           float(box[:, 0].max()), float(box[:, 1].max())))
        for box, value in zip(recognized.boxes, recognized.txts, strict=True)
    ]
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    tables = []
    used = set()
    for grid in ruled_grids(gray):
        members = {index for index, block in enumerate(blocks) if inside(*block.center, grid.bbox)}
        if members & used:
            continue
        ordered_members = [blocks[index] for index in sorted(members)]
        rows = assign_cells(grid, ordered_members, tolerance=2.5 * scale)
        if rows:
            tables.append((grid, rows))
            used.update(members)
    if not tables:
        return [], None
    path = [title, f"第 {number} 页", "OCR"]
    sections = []
    remaining = sorted((block for index, block in enumerate(blocks) if index not in used), key=lambda block: block.bbox[1])
    header = None
    for index, (grid, rows) in enumerate(tables):
        above = [block for block in remaining if block.bbox[1] < grid.y[0]]
        remaining = remaining[len(above):]
        caption = above[-1].text if above and grid.y[0] - above[-1].bbox[3] <= 42 * scale else ""
        if above:
            sections.append(Section(path, "\n".join(block.text for block in above), page=number))
        entries, header = table_row_sections(
            rows, tuple(x / scale for x in grid.x), path, number, previous if index == 0 else None, caption,
            own_header=shaded_header(gray, grid, rows[0]), near_top=grid.y[0] <= image.height * 0.35,
            near_bottom=grid.y[-1] >= image.height * 0.65,
        )
        sections.extend(entries)
    if remaining:
        sections.append(Section(path, "\n".join(block.text for block in remaining), page=number))
    return sections, header
