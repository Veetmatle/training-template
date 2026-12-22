from collections.abc import Sequence
from functools import partial
from itertools import groupby
from math import dist

from PIL import Image

VERTICAL_TEXT_ASPECT = 1.5
COLUMN_MINIMUM_LINES = 3
COLUMN_MINIMUM_ASPECT = 8

type Quad = Sequence[Sequence[float]]
type Box = tuple[float, float, float, float]


def crop_quad(image: Image.Image, quad: Quad) -> Image.Image:
    top_left, top_right, bottom_right, bottom_left = quad
    width = max(1, round(max(dist(top_left, top_right), dist(bottom_left, bottom_right))))
    height = max(1, round(max(dist(top_left, bottom_left), dist(top_right, bottom_right))))
    corners = (*top_left, *bottom_left, *bottom_right, *top_right)
    crop = image.transform((width, height), Image.Transform.QUAD, corners, Image.Resampling.BICUBIC)
    if height >= VERTICAL_TEXT_ASPECT * width:
        return crop.transpose(Image.Transpose.ROTATE_90)
    return crop


def rows_at_one_height(boxes: Sequence[Box], indices: Sequence[int]) -> list[list[int]]:
    centres = [(top + bottom) / 2 for _, top, _, bottom in boxes]
    heights = [bottom - top for _, top, _, bottom in boxes]
    rows: list[list[int]] = []
    for index in sorted(indices, key=centres.__getitem__):
        first = rows[-1][0] if rows else index
        if rows and centres[index] - centres[first] < min(heights[index], heights[first]) / 2:
            rows[-1].append(index)
        else:
            rows.append([index])
    return [sorted(row, key=lambda index: boxes[index][0]) for row in rows]


def is_text_column(boxes: Sequence[Box], indices: Sequence[int]) -> bool:
    long_lines = sum(
        right - left >= COLUMN_MINIMUM_ASPECT * (bottom - top)
        for left, top, right, bottom in (boxes[index] for index in indices)
    )
    return len(indices) >= COLUMN_MINIMUM_LINES and 2 * long_lines >= len(indices)


def column_gutter(boxes: Sequence[Box], indices: Sequence[int]) -> float | None:
    gutters = []
    for edge in {boxes[index][2] for index in indices}:
        left = [index for index in indices if boxes[index][2] <= edge]
        right = [index for index in indices if boxes[index][0] >= edge]
        if is_text_column(boxes, left) and is_text_column(boxes, right):
            crossing = len(indices) - len(left) - len(right)
            gutters.append((crossing, edge))
    return min(gutters)[1] if gutters else None


def crosses_gutter(boxes: Sequence[Box], edge: float, row: Sequence[int]) -> bool:
    return any(boxes[index][0] < edge < boxes[index][2] for index in row)


def reading_rows(boxes: Sequence[Box], indices: Sequence[int]) -> list[list[int]]:
    rows = rows_at_one_height(boxes, indices)
    edge = column_gutter(boxes, indices)
    if edge is None:
        return rows
    ordered: list[list[int]] = []
    for crosses, band in groupby(rows, key=partial(crosses_gutter, boxes, edge)):
        if crosses:
            ordered += band
            continue
        within = [index for row in band for index in row]
        ordered += reading_rows(boxes, [index for index in within if boxes[index][2] <= edge])
        ordered += reading_rows(boxes, [index for index in within if boxes[index][2] > edge])
    return ordered


def reading_order(quads: Sequence[Quad]) -> list[list[int]]:
    corners = (tuple(zip(*quad, strict=True)) for quad in quads)
    boxes = [(min(xs), min(ys), max(xs), max(ys)) for xs, ys in corners]
    return reading_rows(boxes, range(len(boxes)))


def join_in_reading_order(quads: Sequence[Quad], texts: Sequence[str]) -> str:
    return "\n".join(
        " ".join(texts[index] for index in row if texts[index]) for row in reading_order(quads)
    )
