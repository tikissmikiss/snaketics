from __future__ import annotations
import math
import tkinter as tk
from collections.abc import Sequence
from .colors import blend
Point = tuple[float, float]

CIRCLE_SPACING = 0.6
HEAD_SCALE = 1.4
GLOW_SCALE = 1.55
GLOW_FADE = 0.72
TAIL_THICKNESS = 0.28

def draw_snake(
    canvas: tk.Canvas,
    points: Sequence[Point],
    direction: tuple[int, int],
    radius: float,
    color: str,
    background: str,
    ink: str,
    alive: bool = True,
) -> None:

    path = list(reversed(points))
    samples = _sample_path(path, max(1.0, radius * CIRCLE_SPACING))
    radii = _radii(samples, radius)
    ring = blend(color, ink, 0.22)
    glow = blend(color, background, GLOW_FADE)
    head = radius * HEAD_SCALE

    for (x, y), r in zip(samples, radii):
        g = r * GLOW_SCALE
        canvas.create_oval(x - g, y - g, x + g, y + g, fill=glow, outline="")
    _draw_head_shape(canvas, points[0], direction, head * 1.25, glow, None)
    for (x, y), r in zip(samples, radii):
        canvas.create_oval(x - r, y - r, x + r, y + r, fill=color, outline=ring, width=max(1, r * 0.1))
    _draw_head(canvas, points[0], direction, head, color, ring, ink, alive)


def draw_apple(canvas: tk.Canvas, center: Point, radius: float, color: str, background: str) -> None:
    x, y = center
    stem = blend(color, "#000000", 0.55)
    leaf = "#5f9e3a"
    canvas.create_oval(x - radius * 1.35, y - radius * 1.35, x + radius * 1.35, y + radius * 1.35,
                       fill=blend(color, background, GLOW_FADE), outline="")
    canvas.create_line(x, y - radius * 0.7, x + radius * 0.15, y - radius * 1.35,
                       fill=stem, width=max(1, radius * 0.18), capstyle="round")
    canvas.create_oval(x - radius, y - radius * 0.85, x + radius, y + radius * 1.05,
                       fill=color, outline=blend(color, "#000000", 0.25), width=max(1, radius * 0.1))
    canvas.create_oval(x + radius * 0.1, y - radius * 1.45, x + radius * 0.85, y - radius * 0.95,
                       fill=leaf, outline="")
    # Brillo
    canvas.create_oval(x - radius * 0.6, y - radius * 0.45, x - radius * 0.2, y - radius * 0.05,
                       fill=blend(color, "#ffffff", 0.6), outline="")

def _sample_path(path: Sequence[Point], spacing: float) -> list[Point]:
    if len(path) == 1:
        return [path[0]]
    samples = [path[0]]
    carry = 0.0  # distancia recorrida desde el último punto
    for (x0, y0), (x1, y1) in zip(path, path[1:]):
        length = math.hypot(x1 - x0, y1 - y0)
        if length == 0:
            continue
        position = spacing - carry
        while position <= length:
            t = position / length
            samples.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
            position += spacing
        carry = length - (position - spacing)
    if samples[-1] != path[-1]:
        samples.append(path[-1])
    return samples

def _radii(samples: Sequence[Point], radius: float) -> list[float]:
    distances = [0.0]
    for (x0, y0), (x1, y1) in zip(samples, samples[1:]):
        distances.append(distances[-1] + math.hypot(x1 - x0, y1 - y0))
    total = distances[-1]
    taper = max(1e-9, min(radius * 5.0, total * 0.6))
    return [radius * (TAIL_THICKNESS + (1 - TAIL_THICKNESS) * min(1.0, d / taper) ** 0.75) for d in distances]

def _frame(center: Point, direction: tuple[int, int]):
    cx, cy = center
    dx, dy = direction

    def to_canvas(u: float, v: float) -> Point:
        """Punto en píxeles a `u` píxeles hacia delante y `v` hacia la
        derecha del centro de la cabeza.
        """
        return cx + dx * u - dy * v, cy + dy * u + dx * v

    return to_canvas

def _draw_head_shape(canvas, center, direction, radius, fill, outline) -> None:
    to_canvas = _frame(center, direction)
    a, b = radius * 1.5, radius * 1.2  # medio largo y medio ancho
    shape = [(a, 0), (a * 0.55, b * 0.6), (0, b), (-a * 0.55, b * 0.72), (-a * 0.85, 0),
             (-a * 0.55, -b * 0.72), (0, -b), (a * 0.55, -b * 0.6)]
    coordinates = [c for u, v in shape for c in to_canvas(u, v)]
    canvas.create_polygon(coordinates, smooth=True, fill=fill, outline=outline or "",
                          width=max(1, radius * 0.12) if outline else 0)

def _draw_head(canvas, center, direction, radius, color, ring, ink, alive) -> None:
    to_canvas = _frame(center, direction)
    a = radius * 1.45

    if alive:
        tongue = blend(ink, "#c0392b", 0.35)
        width = max(1.0, radius * 0.16)
        root, fork = to_canvas(a * 0.8, 0), to_canvas(a + radius * 0.5, 0)
        canvas.create_line(*root, *fork, fill=tongue, width=width, capstyle="round")
        for side in (-1, 1):
            tip = to_canvas(a + radius * 0.82, side * radius * 0.27)
            canvas.create_line(*fork, *tip, fill=tongue, width=width, capstyle="round")

    _draw_head_shape(canvas, center, direction, radius, color, ring)

    eye = radius * 0.23
    for side in (-1, 1):
        x, y = to_canvas(radius * 0.25, side * radius * 0.66)
        if alive:
            outline = [c for k in range(12) for c in to_canvas(
                radius * 0.25 + eye * 1.2 * math.cos(k * math.pi / 6),
                side * radius * 0.66 + eye * math.sin(k * math.pi / 6))]
            canvas.create_polygon(outline, smooth=True, fill=ink, outline="")
        else:
            d = eye * 0.75
            for sx, sy in ((1, 1), (1, -1)):
                canvas.create_line(x - d * sx, y - d * sy, x + d * sx, y + d * sy, fill=ink,
                                   width=max(1, eye * 0.3), capstyle="round")
