import pymupdf


def _is_colored_strike(stroke_rgb: tuple[float, ...] | list[float] | None) -> bool:
    if not stroke_rgb or len(stroke_rgb) < 3:
        return False
    red, green, blue = stroke_rgb[0], stroke_rgb[1], stroke_rgb[2]
    if abs(red - green) < 0.02 and abs(green - blue) < 0.02:
        return False
    if red < 0.02 and green < 0.02 and blue > 0.95:
        return False
    return True


def strikethrough_rects(page: pymupdf.Page) -> list[pymupdf.Rect]:
    strike_boxes: list[pymupdf.Rect] = []
    for drawing in page.get_drawings():
        color = drawing.get("color") or drawing.get("fill")
        box = drawing["rect"]
        if 0 <= box.height <= 3.5 and box.width > 2 and _is_colored_strike(color):
            strike_boxes.append(box)
    return strike_boxes


def is_char_struck(char_bbox: tuple[float, float, float, float], strike_boxes: list[pymupdf.Rect]) -> bool:
    if not strike_boxes:
        return False
    x0, y0, x1, y1 = char_bbox
    char_h = y1 - y0
    mid_x = (x0 + x1) * 0.5
    return any(
        box.x0 - 1.0 <= mid_x <= box.x1 + 1.0
        and (y0 + 0.25 * char_h) <= (box.y0 + box.y1) * 0.5 <= (y0 + 0.72 * char_h)
        for box in strike_boxes
    )
