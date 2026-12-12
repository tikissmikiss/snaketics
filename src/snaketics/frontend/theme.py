from __future__ import annotations
import tkinter as tk
import tkinter.font as tkfont

PAGE, SURFACE, BORDER, HOVER = "#f4f5f7", "#ffffff", "#e6e8ec", "#f2f4f7"
INK, INK_2, MUTED = "#111827", "#4b5563", "#8a919e"
ACCENT, ACCENT_HOVER, ACCENT_PRESS, ACCENT_SOFT = "#2563eb", "#1d4ed8", "#1e40af", "#e3ecff"
CHECK_BORDER, DANGER = "#c4c9d2", "#dc2626"

BOARD_BG, GRID, SNAKE_INK = "#fcfcfb", "#e1e0d9", "#0b0b0b"

ICONS = {
    "play": ("", "▶"),
    "pause": ("", "❚❚"),
    "previous": ("", "‹"),
    "next": ("", "›"),
    "first": ("", "⏮"),
    "last": ("", "⏭"),
}


def _first(candidates: list[str], available: set[str]) -> str | None:
    return next((family for family in candidates if family in available), None)


class Theme:
    def __init__(self, root: tk.Tk):
        self.scale = max(1.0, root.winfo_fpixels("1i") / 96)
        families = set(tkfont.families(root))
        text = _first(["Segoe UI Variable Text", "Segoe UI"], families) or "TkDefaultFont"
        display = _first(["Segoe UI Variable Display", "Segoe UI"], families) or text
        icons = _first(["Segoe Fluent Icons", "Segoe MDL2 Assets"], families)

        self.body = tkfont.Font(root, family=text, size=10)
        self.small = tkfont.Font(root, family=text, size=9)
        self.label = tkfont.Font(root, family=text, size=8, weight="bold")
        self.strong = tkfont.Font(root, family=text, size=10, weight="bold")
        self.title = tkfont.Font(root, family=display, size=17, weight="bold")
        self.score = tkfont.Font(root, family=display, size=13, weight="bold")
        self.mono = tkfont.Font(root, family=_first(["Cascadia Mono", "Consolas"], families) or text, size=9)
        self._has_icons = icons is not None
        self.icon = tkfont.Font(root, family=icons or text, size=11)
        self.icon_big = tkfont.Font(root, family=icons or text, size=13)

    def px(self, value: float) -> int:
        return max(1, round(value * self.scale))

    def glyph(self, name: str) -> str:
        fluent, fallback = ICONS[name]
        return fluent if self._has_icons else fallback
