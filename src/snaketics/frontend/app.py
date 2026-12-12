from __future__ import annotations
import ctypes
import math
import sys
import time
import tkinter as tk
from collections.abc import Sequence
from tkinter import ttk
from .backend_data import DEFAULT_SEED, Individual
from .colors import blend, similarity_colors
from .interpolation import interpolate_body, interpolate_direction
from .simulation import MAX_INDIVIDUALS, Simulation
from .snake_drawing import draw_apple, draw_snake
from .theme import (
    BOARD_BG, BORDER, CHECK_BORDER, DANGER, GRID, HOVER, INK, INK_2, MUTED, PAGE, SNAKE_INK, SURFACE, Theme,
)
from .widgets import FlatButton, Timeline, Tooltip, round_rect, shape_image

BOARD_SIZE = 10
STEPS_PER_SECOND = 8
FRAME_MS = 16
HEAD_TURN = 0.2
APPLE_SHRINK = 0.3
DEAD_FADE = 0.7
SPEEDS = (0.5, 1, 2, 4)
PRECOMPUTE_BUDGET = 0.008
PRECOMPUTE_MS = 15
MAX_FRAMES = 50_000


class SnaketicsApp:
    def __init__(self, root: tk.Tk, individuals: Sequence[Individual]):
        self.root = root
        self.theme = Theme(root)
        self.individuals = sorted(individuals, key=lambda individual: -individual.fitness)
        self.checked: list[int] = []
        self.simulation: Simulation | None = None
        self.colors: list[str] = []
        self.frame = 0
        self.progress = 1.0
        self.playing = False
        self.speed = 1.0
        self._last_time = 0.0
        self._after_id: str | None = None
        self._precompute_id: str | None = None
        self._warning_id: str | None = None
        self._deaths: list[int | None] = []
        self._death_scan = 0
        self._row_colors: dict[int, str | None] = {}
        self._images: dict[tuple, tk.PhotoImage] = {}
        self._hover_row: str | None = None

        root.title("snaketics")
        root.configure(bg=PAGE)
        self._geometry()
        self._style()

        px = self.theme.px
        outer = tk.Frame(root, bg=PAGE, padx=px(20), pady=px(16))
        outer.pack(fill="both", expand=True)
        self._header(outer).pack(fill="x", pady=(0, px(14)))
        body = tk.Frame(outer, bg=PAGE)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)
        self._history_card(body).grid(row=0, column=0, sticky="nsw", padx=(0, px(14)))
        self._board_card(body).grid(row=0, column=1, sticky="nsew")
        self._score_card(body).grid(row=0, column=2, sticky="nse", padx=(px(14), 0))

        for sequence, action in (("<space>", self.toggle_play),
                                 ("<Left>", lambda: self.step_by(-1)), ("<Right>", lambda: self.step_by(1)),
                                 ("<Shift-Left>", lambda: self.step_by(-10)), ("<Shift-Right>", lambda: self.step_by(10)),
                                 ("<Home>", self.go_first), ("<End>", self.go_last)):
            root.bind(sequence, lambda _event, action=action: (action(), "break")[1])

        # Al abrir se ven los mejores
        self.checked = list(range(min(MAX_INDIVIDUALS, len(self.individuals))))
        self._selection_changed()


    def _geometry(self) -> None:
        px, root = self.theme.px, self.root
        screen_width, screen_height = root.winfo_screenwidth(), root.winfo_screenheight()
        width, height = min(px(1320), int(screen_width * 0.92)), min(px(820), int(screen_height * 0.86))
        root.geometry(f"{width}x{height}+{(screen_width - width) // 2}+{max(0, (screen_height - height) // 3)}")
        root.minsize(min(px(980), width), min(px(600), height))

    def _style(self) -> None:
        px, theme = self.theme.px, self.theme
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("History.Treeview", background=SURFACE, fieldbackground=SURFACE, foreground=INK,
                        rowheight=px(34), borderwidth=0, relief="flat", font=theme.body, indent=0)
        style.layout("History.Treeview", [("Treeview.treearea", {"sticky": "nswe"})])
        style.map("History.Treeview", background=[("selected", SURFACE)], foreground=[("selected", INK)])
        style.configure("History.Treeview.Heading", background=SURFACE, foreground=MUTED, relief="flat",
                        borderwidth=0, font=theme.label, padding=(px(4), px(6)))
        style.map("History.Treeview.Heading", background=[("active", SURFACE)])
        style.layout("Thin.Vertical.TScrollbar", [("Vertical.Scrollbar.trough", {
            "sticky": "ns", "children": [("Vertical.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"})]})])
        style.configure("Thin.Vertical.TScrollbar", troughcolor=SURFACE, background="#d5d9e0", bordercolor=SURFACE,
                        lightcolor="#d5d9e0", darkcolor="#d5d9e0", gripcount=0, arrowsize=px(7), relief="flat")
        style.map("Thin.Vertical.TScrollbar", background=[("active", "#b8bec9")])

    def _card(self, parent: tk.Widget, title: str) -> tk.Frame:
        px = self.theme.px
        outer = tk.Frame(parent, bg=BORDER, padx=1, pady=1)
        inner = tk.Frame(outer, bg=SURFACE, padx=px(16), pady=px(14))
        inner.pack(fill="both", expand=True)
        head = tk.Frame(inner, bg=SURFACE)
        head.pack(fill="x", pady=(0, px(10)))
        tk.Label(head, text=title, bg=SURFACE, fg=INK, font=self.theme.strong).pack(side="left")
        outer.head, outer.body = head, inner
        return outer

    def _header(self, parent: tk.Widget) -> tk.Frame:
        header = tk.Frame(parent, bg=PAGE)
        titles = tk.Frame(header, bg=PAGE)
        titles.pack(side="left")
        tk.Label(titles, text="snaketics", bg=PAGE, fg=INK, font=self.theme.title).pack(anchor="w")
        tk.Label(titles, text=f"Histórico del backend · {len(self.individuals)} individuos · semilla {DEFAULT_SEED}",
                 bg=PAGE, fg=MUTED, font=self.theme.small).pack(anchor="w")
        hints = tk.Frame(header, bg=PAGE)
        hints.pack(side="right", anchor="s")
        for key, meaning in (("Espacio", "jugar / pausa"), ("← →", "paso"), ("Mayús + ← →", "10 pasos"),
                             ("Inicio / Fin", "extremos")):
            tk.Label(hints, text=key, bg=BORDER, fg=INK_2, font=self.theme.small,
                     padx=self.theme.px(6), pady=self.theme.px(1)).pack(side="left", padx=(self.theme.px(10), 0))
            tk.Label(hints, text=meaning, bg=PAGE, fg=MUTED, font=self.theme.small).pack(side="left",
                                                                                         padx=(self.theme.px(5), 0))
        return header

    def _history_card(self, parent: tk.Widget) -> tk.Frame:
        px, theme = self.theme.px, self.theme
        card = self._card(parent, "Histórico")
        tk.Label(card.head, text="ordenado por fitness", bg=SURFACE, fg=MUTED, font=theme.small).pack(side="right")

        table = tk.Frame(card.body, bg=SURFACE)
        table.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(table, style="History.Treeview", columns=("rank", "architecture", "fitness"),
                                 show="tree headings", selectmode="none")
        self.tree.heading("#0", text="")
        self.tree.heading("rank", text="#", anchor="e")
        self.tree.heading("architecture", text="ARQUITECTURA", anchor="w")
        self.tree.heading("fitness", text="FITNESS", anchor="e")
        self.tree.column("#0", width=px(38), minwidth=px(38), stretch=False)
        self.tree.column("rank", width=px(34), minwidth=px(34), stretch=False, anchor="e")
        self.tree.column("architecture", width=px(170), anchor="w")
        self.tree.column("fitness", width=px(78), stretch=False, anchor="e")
        self.tree.tag_configure("hover", background=HOVER)
        self.tree.tag_configure("checked", font=theme.strong)
        unchecked = self._checkbox(None)
        for index, individual in enumerate(self.individuals):
            self.tree.insert("", "end", iid=str(index), image=unchecked,
                             values=(index + 1, f"  {individual.name}", f"{individual.fitness:.1f}"))
        scrollbar = ttk.Scrollbar(table, orient="vertical", style="Thin.Vertical.TScrollbar", command=self.tree.yview)

        def scroll_set(first: str, last: str) -> None:
            if float(first) <= 0.0 and float(last) >= 1.0:
                scrollbar.grid_remove()
            else:
                scrollbar.grid()
            scrollbar.set(first, last)

        self.tree.configure(yscrollcommand=scroll_set)
        table.rowconfigure(0, weight=1)
        table.columnconfigure(0, weight=1)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns", padx=(px(4), 0))
        self.tooltip = Tooltip(self.root, theme)
        self.tree.bind("<Button-1>", self._on_tree_click)
        self.tree.bind("<Motion>", self._on_tree_motion)
        self.tree.bind("<Leave>", lambda _event: self._set_hover(None))

        footer = tk.Frame(card.body, bg=SURFACE)
        footer.pack(fill="x", pady=(px(10), 0))
        self.selection_label = tk.Label(footer, bg=SURFACE, fg=INK_2, font=theme.small, anchor="w")
        self.selection_label.pack(side="left")
        FlatButton(footer, theme, "Ninguna", self.check_none, font=theme.small).pack(side="right")
        FlatButton(footer, theme, f"Mejores {MAX_INDIVIDUALS}", self.check_best,
                   font=theme.small).pack(side="right", padx=(0, px(4)))
        return card

    def _board_card(self, parent: tk.Widget) -> tk.Frame:
        px, theme = self.theme.px, self.theme
        card = self._card(parent, "Partida")
        self.alive_label = tk.Label(card.head, bg=SURFACE, fg=INK_2, font=theme.small)
        self.alive_label.pack(side="right")
        self.step_label = tk.Label(card.head, bg=SURFACE, fg=INK_2, font=theme.small)
        self.step_label.pack(side="right", padx=(0, px(14)))

        self.canvas = tk.Canvas(card.body, bg=SURFACE, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _event: self.draw())

        controls = tk.Frame(card.body, bg=SURFACE)
        controls.pack(fill="x", pady=(px(12), 0))
        buttons = tk.Frame(controls, bg=SURFACE)
        buttons.pack(side="left")
        icon = theme.icon
        FlatButton(buttons, theme, theme.glyph("first"), self.go_first, font=icon, padx=8).pack(side="left")
        FlatButton(buttons, theme, theme.glyph("previous"), lambda: self.step_by(-1), font=icon,
                   padx=8).pack(side="left", padx=(px(2), 0))
        self.play_button = FlatButton(buttons, theme, theme.glyph("play"), self.toggle_play, kind="primary",
                                      font=theme.icon_big, padx=14, pady=6)
        self.play_button.pack(side="left", padx=px(6))
        FlatButton(buttons, theme, theme.glyph("next"), lambda: self.step_by(1), font=icon,
                   padx=8).pack(side="left")
        FlatButton(buttons, theme, theme.glyph("last"), self.go_last, font=icon,
                   padx=8).pack(side="left", padx=(px(2), 0))

        speeds = tk.Frame(controls, bg=SURFACE)
        speeds.pack(side="right")
        self.speed_buttons = {}
        for speed in SPEEDS:
            button = FlatButton(speeds, theme, f"{speed:g}×", lambda speed=speed: self.set_speed(speed),
                                font=theme.small, padx=7, pady=4)
            button.pack(side="left", padx=(px(2), 0))
            self.speed_buttons[speed] = button
        self.set_speed(self.speed)

        self.frame_label = tk.Label(controls, bg=SURFACE, fg=INK_2, font=theme.mono, width=13, anchor="e")
        self.frame_label.pack(side="right", padx=(px(8), px(12)))
        self.timeline = Timeline(controls, theme, self.seek)
        self.timeline.pack(side="left", fill="x", expand=True, padx=(px(12), 0))
        return card

    def _score_card(self, parent: tk.Widget) -> tk.Frame:
        card = self._card(parent, "Marcador")
        self.scoreboard = tk.Frame(card.body, bg=SURFACE, width=self.theme.px(230))
        self.scoreboard.pack(fill="both", expand=True)
        self.scoreboard.pack_propagate(False)
        return card

    def _checkbox(self, color: str | None) -> tk.PhotoImage:
        key = ("checkbox", color)
        if key not in self._images:
            size, px = self.theme.px(18), self.theme.px
            if color is None:
                image = shape_image(self.root, size, px(5), SURFACE, CHECK_BORDER, px(1.5))
            else:
                image = shape_image(self.root, size, px(5), color, blend(color, "#000000", 0.15), px(1),
                                    check="#ffffff")
            self._images[key] = image
        return self._images[key]

    def _dot(self, color: str) -> tk.PhotoImage:
        key = ("dot", color)
        if key not in self._images:
            size = self.theme.px(12)
            self._images[key] = shape_image(self.root, size, size / 2, color)
        return self._images[key]


    def _on_tree_click(self, event) -> str | None:
        if self.tree.identify_region(event.x, event.y) not in ("tree", "cell"):
            return None
        row = self.tree.identify_row(event.y)
        if row:
            self.toggle(int(row))
        return "break"

    def _on_tree_motion(self, event) -> None:
        region = self.tree.identify_region(event.x, event.y)
        row = self.tree.identify_row(event.y) if region in ("tree", "cell") else None
        self._set_hover(row)
        name = self.individuals[int(row)].name if row else ""
        column_width = self.tree.column("architecture", "width")
        if row and self.theme.strong.measure(f"  {name}") > column_width - self.theme.px(8):
            self.tooltip.show(name, event.x_root, event.y_root)
        else:
            self.tooltip.hide()

    def _set_hover(self, row: str | None) -> None:
        if row is None:
            self.tooltip.hide()
        if row == self._hover_row:
            return
        previous, self._hover_row = self._hover_row, row
        for iid in (previous, row):
            if iid:
                self._refresh_row(int(iid))
        self.tree.configure(cursor="hand2" if row else "")

    def _refresh_row(self, index: int) -> None:
        color = self._row_colors.get(index)
        tags = (["checked"] if color else []) + (["hover"] if self._hover_row == str(index) else [])
        self.tree.item(str(index), image=self._checkbox(color), tags=tags)

    def toggle(self, index: int) -> None:
        if index in self.checked:
            self.checked.remove(index)
        elif len(self.checked) >= MAX_INDIVIDUALS:
            self._warn(f"Como mucho {MAX_INDIVIDUALS} a la vez")
            return
        else:
            self.checked.append(index)
        self._selection_changed()

    def check_best(self) -> None:
        self.checked = list(range(min(MAX_INDIVIDUALS, len(self.individuals))))
        self._selection_changed()

    def check_none(self) -> None:
        self.checked = []
        self._selection_changed()

    def _warn(self, text: str) -> None:
        self.selection_label.configure(text=text, fg=DANGER)
        if self._warning_id is not None:
            self.root.after_cancel(self._warning_id)
        self._warning_id = self.root.after(1600, self._update_selection_label)

    def _update_selection_label(self) -> None:
        self._warning_id = None
        self.selection_label.configure(text=f"{len(self.checked)} de {MAX_INDIVIDUALS} marcadas", fg=INK_2)

    def _selection_changed(self) -> None:
        self.pause(redraw=False)
        if self._precompute_id is not None:
            self.root.after_cancel(self._precompute_id)
            self._precompute_id = None
        self.checked.sort()
        chosen = [self.individuals[index] for index in self.checked]
        self.simulation = Simulation(chosen, DEFAULT_SEED)
        self.colors = similarity_colors(chosen)
        self.frame, self.progress = 0, 1.0
        self._deaths, self._death_scan = [None] * len(chosen), 0

        colors = dict(zip(self.checked, self.colors))
        changed = set(colors) | set(self._row_colors)
        self._row_colors = colors
        for index in changed:
            self._refresh_row(index)
        self._update_selection_label()
        self._build_scoreboard()
        self.draw()
        self._precompute()


    def toggle_play(self) -> None:
        simulation = self.simulation
        if self.playing:
            self.pause()
        elif simulation is not None and simulation.runs:
            if self.frame >= simulation.last_frame and simulation.finished:
                self.frame = 0
            self.playing = True
            self.play_button.configure(text=self.theme.glyph("pause"))
            self._last_time = time.perf_counter()
            self._tick()

    def pause(self, redraw: bool = True) -> None:
        self.playing = False
        if hasattr(self, "play_button"):
            self.play_button.configure(text=self.theme.glyph("play"))
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None
        if self.progress < 1.0:
            self.progress = 1.0
            if redraw:
                self.draw()

    def seek(self, step: int) -> None:
        if self.simulation is None:
            return
        self.pause(redraw=False)
        self.frame = self.simulation.frame(step)
        self.progress = 1.0
        self.draw()

    def step_by(self, delta: int) -> None:
        self.seek(self.frame + delta)

    def go_first(self) -> None:
        self.seek(0)

    def go_last(self) -> None:
        if self.simulation is not None:
            self.root.configure(cursor="watch")
            self.root.update_idletasks()
            self.seek(MAX_FRAMES)
            self.root.configure(cursor="")

    def set_speed(self, speed: float) -> None:
        self.speed = speed
        for value, button in self.speed_buttons.items():
            button.set_active(value == speed)

    def _tick(self) -> None:
        now = time.perf_counter()
        self.progress += min(now - self._last_time, 0.25) * STEPS_PER_SECOND * self.speed
        self._last_time = now
        while self.progress >= 1.0:
            following = self.simulation.frame(self.frame + 1)
            if following == self.frame:
                self.progress = 1.0
                self.pause()
                return
            self.frame = following
            self.progress -= 1.0
        self.draw()
        self._after_id = self.root.after(FRAME_MS, self._tick)

    def _precompute(self) -> None:
        self._precompute_id = None
        simulation = self.simulation
        if simulation is None or simulation.finished or simulation.last_frame >= MAX_FRAMES:
            return
        deadline = time.perf_counter() + PRECOMPUTE_BUDGET
        while not simulation.finished and simulation.last_frame < MAX_FRAMES and time.perf_counter() < deadline:
            simulation.step()
        if not self.playing:
            self._update_timeline()
        self._precompute_id = self.root.after(PRECOMPUTE_MS, self._precompute)

    def _update_timeline(self) -> None:
        simulation = self.simulation
        history = simulation.history
        for t in range(self._death_scan, len(history)):
            for k, snapshot in enumerate(history[t]):
                if self._deaths[k] is None and not snapshot.alive:
                    self._deaths[k] = t
        self._death_scan = len(history)
        marks = [(t, blend(color, SURFACE, 0.15)) for t, color in zip(self._deaths, self.colors) if t is not None]
        self.timeline.set(self.frame, simulation.last_frame, marks)
        pending = "" if simulation.finished else "+"
        self.frame_label.configure(text=f"{self.frame} / {simulation.last_frame}{pending}")


    def draw(self) -> None:
        canvas, px = self.canvas, self.theme.px
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 40 or height < 40 or self.simulation is None:
            return
        simulation = self.simulation
        margin = px(4)
        cell = (min(width, height) - 2 * margin) // BOARD_SIZE
        left, top = (width - cell * BOARD_SIZE) // 2, (height - cell * BOARD_SIZE) // 2
        right, bottom = left + cell * BOARD_SIZE, top + cell * BOARD_SIZE
        round_rect(canvas, left, top, right, bottom, px(10), fill=BOARD_BG, outline=GRID, width=px(1))
        for k in range(1, BOARD_SIZE):
            canvas.create_line(left + k * cell, top, left + k * cell, bottom, fill=GRID)
            canvas.create_line(left, top + k * cell, right, top + k * cell, fill=GRID)

        runs = simulation.runs
        self._update_timeline()
        if not runs:
            canvas.create_text(width / 2, height / 2, text="Marca serpientes en el histórico para verlas jugar",
                               fill=MUTED, font=self.theme.body)
            self.step_label.configure(text="")
            self.alive_label.configure(text="")
            return

        now = simulation.history[self.frame]
        before = simulation.history[self.frame - 1] if self.frame > 0 else now
        # Con varias serpientes, más finas y algo desplazadas dentro de la casilla para que se distingan
        radius = cell * (0.27 if len(runs) == 1 else 0.15 if len(runs) <= 4 else 0.12)
        offsets = _offsets(len(runs), 0.0 if len(runs) == 1 else cell * 0.2)
        p = self.progress

        def center(position, offset):
            return left + (position[0] + 0.5) * cell + offset[0], top + (position[1] + 0.5) * cell + offset[1]

        for k in range(len(runs)):
            previous, current = before[k], now[k]
            alive = current.alive or (previous.alive and p < 0.5)   # si muere, cambia de aspecto a mitad de paso
            color = self.colors[k] if alive else blend(self.colors[k], BOARD_BG, DEAD_FADE)
            body = interpolate_body(previous.body, current.body, p)
            direction = interpolate_direction(previous.direction, current.direction, p / HEAD_TURN)
            draw_snake(canvas, [center(point, offsets[k]) for point in body], direction,
                       radius, color, BOARD_BG, SNAKE_INK, alive=alive)
            if previous.apple is not None:
                # La manzana comida en este paso se encoge justo antes de que llegue la cabeza
                size = 1.0 if previous.apple == current.apple else min(1.0, (1.0 - p) / APPLE_SHRINK)
                if size > 0.05:
                    draw_apple(canvas, center(previous.apple, offsets[k]), radius * 0.95 * size, color, BOARD_BG)

        alive_count = sum(snapshot.alive for snapshot in now)
        self.step_label.configure(text=f"Paso {self.frame}")
        self.alive_label.configure(text=f"Vivas {alive_count} de {len(runs)}",
                                   fg=INK_2 if alive_count else DANGER)
        for snapshot, (name, score, state) in zip(now, self._score_rows):
            score.configure(text=f"{snapshot.score:,}".replace(",", "."), fg=INK if snapshot.alive else MUTED)
            name.configure(fg=INK if snapshot.alive else MUTED)
            state.configure(text="" if snapshot.alive else "eliminada")

    def _build_scoreboard(self) -> None:
        px, theme = self.theme.px, self.theme
        for child in self.scoreboard.winfo_children():
            child.destroy()
        self._score_rows = []
        if not self.simulation.runs:
            tk.Label(self.scoreboard, text="Sin serpientes marcadas", bg=SURFACE, fg=MUTED,
                     font=theme.small, anchor="w").pack(fill="x")
            return
        for k, run in enumerate(self.simulation.runs):
            row = tk.Frame(self.scoreboard, bg=SURFACE)
            row.pack(fill="x", pady=(0, px(10)))
            tk.Label(row, image=self._dot(self.colors[k]), bg=SURFACE).pack(side="left", anchor="n",
                                                                            pady=(px(4), 0), padx=(0, px(10)))
            score = tk.Label(row, bg=SURFACE, fg=INK, font=theme.score, anchor="e")
            score.pack(side="right", anchor="n")
            text = tk.Frame(row, bg=SURFACE)
            text.pack(side="left", fill="x", expand=True)
            name = tk.Label(text, text=run.individual.name, bg=SURFACE, fg=INK, font=theme.body, anchor="w",
                            justify="left", wraplength=px(150))
            name.pack(fill="x")
            details = tk.Frame(text, bg=SURFACE)
            details.pack(fill="x")
            tk.Label(details, text=f"fitness {run.individual.fitness:.1f}", bg=SURFACE, fg=MUTED,
                     font=theme.small, anchor="w").pack(side="left")
            state = tk.Label(details, bg=SURFACE, fg=DANGER, font=theme.small)
            state.pack(side="left", padx=(px(6), 0))
            self._score_rows.append((name, score, state))


def _offsets(count: int, radius: float) -> list[tuple[float, float]]:
    return [(radius * math.cos(2 * math.pi * k / count - math.pi / 2),
             radius * math.sin(2 * math.pi * k / count - math.pi / 2)) for k in range(count)]


def _enable_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass


def launch(individuals: Sequence[Individual]) -> None:
    _enable_dpi_awareness()
    root = tk.Tk()
    root.tk.call("tk", "scaling", root.winfo_fpixels("1i") / 72)
    SnaketicsApp(root, individuals)
    root.mainloop()
