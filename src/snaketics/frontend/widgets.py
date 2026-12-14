from __future__ import annotations
import math
import tkinter as tk
from collections.abc import Callable, Sequence
from .colors import blend
from .theme import ACCENT, ACCENT_HOVER, ACCENT_PRESS, ACCENT_SOFT, BORDER, HOVER, INK_2, SURFACE, Theme

SUPERSAMPLING = 4


def shape_image(
    master: tk.Misc,
    size: int,
    radius: float,
    fill: str,
    border: str | None = None,
    border_width: float = 0.0,
    check: str | None = None,
    background: str = SURFACE,
) -> tk.PhotoImage:
    half = size / 2
    inner = max(0.0, half - radius)
    tick = [(0.27 * size, 0.52 * size), (0.43 * size, 0.68 * size), (0.74 * size, 0.34 * size)]
    tick_half_width = 0.06 * size

    def rounded_distance(x: float, y: float) -> float:
        qx, qy = abs(x - half) - inner, abs(y - half) - inner
        return math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0) - radius

    image = tk.PhotoImage(master=master, width=size, height=size)
    rows, transparent = [], []
    samples = SUPERSAMPLING * SUPERSAMPLING
    for y in range(size):
        row = []
        for x in range(size):
            outer = body = mark = 0
            for sy in range(SUPERSAMPLING):
                for sx in range(SUPERSAMPLING):
                    px, py = x + (sx + 0.5) / SUPERSAMPLING, y + (sy + 0.5) / SUPERSAMPLING
                    distance = rounded_distance(px, py)
                    if distance <= 0:
                        outer += 1
                        if distance <= -border_width:
                            body += 1
                            if check and _polyline_distance(px, py, tick) <= tick_half_width:
                                mark += 1
            if outer == 0:
                transparent.append((x, y))
            color = blend(background, border or fill, outer / samples)
            color = blend(color, fill, body / max(outer, 1))
            if check:
                color = blend(color, check, mark / max(body, 1))
            row.append(color)
        rows.append("{" + " ".join(row) + "}")
    image.put(" ".join(rows))
    for x, y in transparent:
        image.transparency_set(x, y, True)
    return image


def _polyline_distance(x: float, y: float, points: Sequence[tuple[float, float]]) -> float:
    best = math.inf
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        dx, dy = x1 - x0, y1 - y0
        t = max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy)))
        best = min(best, math.hypot(x - x0 - t * dx, y - y0 - t * dy))
    return best


class FlatButton(tk.Label):
    def __init__(self, parent: tk.Misc, theme: Theme, text: str, command: Callable[[], None],
                 kind: str = "ghost", font=None, padx: float = 10, pady: float = 5, base: str = SURFACE):
        super().__init__(parent, text=text, font=font or theme.body, padx=theme.px(padx),
                         pady=theme.px(pady), cursor="hand2", bd=0)
        self.command, self.kind, self.base = command, kind, base
        self.active = False
        self._hover = self._pressed = False
        self.bind("<Enter>", lambda _e: self._set(hover=True))
        self.bind("<Leave>", lambda _e: self._set(hover=False, pressed=False))
        self.bind("<ButtonPress-1>", lambda _e: self._set(pressed=True))
        self.bind("<ButtonRelease-1>", self._release)
        self._paint()

    def set_active(self, active: bool) -> None:
        self.active = active
        self._paint()

    def _set(self, hover: bool | None = None, pressed: bool | None = None) -> None:
        if hover is not None:
            self._hover = hover
        if pressed is not None:
            self._pressed = pressed
        self._paint()

    def _release(self, _event) -> None:
        clicked = self._pressed and self._hover
        self._set(pressed=False)
        if clicked:
            self.command()

    def _paint(self) -> None:
        if self.kind == "primary":
            normal, hover, pressed, foreground = ACCENT, ACCENT_HOVER, ACCENT_PRESS, "#ffffff"
        elif self.active:
            normal = hover = pressed = ACCENT_SOFT
            foreground = ACCENT
        else:
            normal, hover, pressed, foreground = self.base, HOVER, BORDER, INK_2
        background = pressed if self._pressed else hover if self._hover else normal
        self.configure(bg=background, fg=foreground, activebackground=background)


class Timeline(tk.Canvas):
    def __init__(self, parent: tk.Misc, theme: Theme, on_seek: Callable[[int], None]):
        self.theme = theme
        super().__init__(parent, height=theme.px(30), bg=SURFACE, highlightthickness=0, cursor="hand2")
        self.on_seek = on_seek
        self.position, self.total = 0, 0
        self.marks: list[tuple[int, str]] = []
        knob = theme.px(16)
        self._knob = shape_image(self, knob, knob / 2, "#ffffff", ACCENT, theme.px(2.5))
        self.bind("<Configure>", lambda _e: self.redraw())
        self.bind("<Button-1>", self._seek)
        self.bind("<B1-Motion>", self._seek)

    def set(self, position: int, total: int, marks: Sequence[tuple[int, str]]) -> None:
        self.position, self.total, self.marks = position, total, list(marks)
        self.redraw()

    def _bounds(self) -> tuple[float, float]:
        pad = self.theme.px(10)
        return pad, max(pad + 1, self.winfo_width() - pad)

    def _x(self, step: int) -> float:
        left, right = self._bounds()
        return left + (right - left) * (step / self.total if self.total else 0.0)

    def redraw(self) -> None:
        self.delete("all")
        left, right = self._bounds()
        y = self.winfo_height() / 2
        px = self.theme.px
        self.create_line(left, y, right, y, fill=BORDER, width=px(5), capstyle="round")
        if self.position > 0:
            self.create_line(left, y, self._x(self.position), y, fill=ACCENT, width=px(5), capstyle="round")
        for step, color in self.marks:
            x = self._x(step)
            self.create_line(x, y - px(8), x, y + px(8), fill=color, width=px(2), capstyle="round")
        self.create_image(self._x(self.position), y, image=self._knob)

    def _seek(self, event) -> None:
        left, right = self._bounds()
        fraction = min(max((event.x - left) / (right - left), 0.0), 1.0)
        self.on_seek(round(fraction * self.total))


class Tooltip:
    def __init__(self, master: tk.Misc, theme: Theme):
        self.master, self.theme = master, theme
        self._window: tk.Toplevel | None = None
        self._label: tk.Label | None = None

    def show(self, text: str, x_root: int, y_root: int) -> None:
        if self._window is None:
            self._window = tk.Toplevel(self.master)
            self._window.overrideredirect(True)
            self._window.attributes("-topmost", True)
            self._label = tk.Label(self._window, bg="#1f2937", fg="#ffffff", font=self.theme.small,
                                   padx=self.theme.px(8), pady=self.theme.px(4))
            self._label.pack()
        self._label.configure(text=text)
        self._window.geometry(f"+{x_root + self.theme.px(14)}+{y_root + self.theme.px(16)}")
        self._window.deiconify()

    def hide(self) -> None:
        if self._window is not None:
            self._window.withdraw()


def round_rect(canvas: tk.Canvas, x0: float, y0: float, x1: float, y1: float, radius: float, **options) -> int:
    points = [x0 + radius, y0, x1 - radius, y0, x1, y0, x1, y0 + radius, x1, y1 - radius, x1, y1,
              x1 - radius, y1, x0 + radius, y1, x0, y1, x0, y1 - radius, x0, y0 + radius, x0, y0]
    return canvas.create_polygon(points, smooth=True, **options)
