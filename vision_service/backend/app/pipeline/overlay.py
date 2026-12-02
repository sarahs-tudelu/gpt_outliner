from __future__ import annotations

from io import BytesIO
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .coordinates import pdf_to_px_point

COLORS = {
    "canopy": (38, 114, 190, 120),
    # Unresolved plan projection: amber so reviewers see it is not a counted canopy.
    "projection_candidate": (232, 160, 32, 110),
}


def render_overlay(png_bytes: bytes, detections: list[dict[str, Any]], dpi: int) -> bytes:
    base = Image.open(BytesIO(png_bytes)).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _load_label_font(base.size)
    outline_width = max(3, round(dpi / 72))

    for detection in detections:
        color = COLORS.get(detection["class"], (220, 20, 90, 120))
        outline = color[:3] + (255,)
        points = [tuple(pdf_to_px_point(point, dpi)) for point in detection["polygon_pdf"]]
        draw.polygon(points, fill=color)
        draw.line(points, fill=outline, width=outline_width, joint="curve")

        label = str(detection["id"])
        anchor_x, anchor_y = _polygon_label_anchor(points)
        text_bbox = draw.textbbox((0, 0), label, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]
        pad = max(6, round(text_height * 0.35))
        x0 = anchor_x - (text_width / 2)
        y0 = anchor_y - (text_height / 2)
        x0, y0 = _clamp_label_origin(x0, y0, text_width + (pad * 2), text_height + (pad * 2), base.size, pad)
        draw.rectangle(
            [x0 - pad, y0 - pad, x0 + text_width + pad, y0 + text_height + pad],
            fill=(255, 255, 255, 230),
            outline=outline,
            width=max(2, outline_width - 1),
        )
        draw.text((x0, y0), label, fill=(0, 0, 0, 255), font=font)

    composed = Image.alpha_composite(base, overlay).convert("RGB")
    out = BytesIO()
    composed.save(out, format="PNG")
    return out.getvalue()


def _load_label_font(image_size: tuple[int, int]) -> ImageFont.ImageFont:
    font_size = max(22, min(46, round(min(image_size) / 95)))
    for font_name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(font_name, font_size)
        except OSError:
            continue
    return ImageFont.load_default()


def _polygon_label_anchor(points: list[tuple[float, float]]) -> tuple[float, float]:
    if not points:
        return 0.0, 0.0
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2


def _clamp_label_origin(
    x: float,
    y: float,
    label_width: float,
    label_height: float,
    image_size: tuple[int, int],
    pad: int,
) -> tuple[float, float]:
    image_width, image_height = image_size
    max_x = max(float(pad), image_width - label_width + pad)
    max_y = max(float(pad), image_height - label_height + pad)
    return min(max(x, float(pad)), max_x), min(max(y, float(pad)), max_y)
