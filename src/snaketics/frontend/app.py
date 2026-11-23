from __future__ import annotations
import math
import time
import tkinter as tk
from collections.abc import Sequence
from tkinter import ttk
from .backend_data import DEFAULT_SEED, Individual
from .colors import blend, similarity_colors
from .interpolation import interpolate_body, interpolate_direction
from .simulation import MAX_INDIVIDUALS, Simulation
from .snake_drawing import draw_apple, draw_snake

BOARD_SIZE = 10
STEPS_PER_SECOND = 8
FRAME_MS = 16 
HEAD_TURN = 0.2 
APPLE_SHRINK = 0.3 
DEAD_FADE = 0.7

PAGE, SURFACE, BORDER, GRID = "#f9f9f7", "#fcfcfb", "#e4e4e2", "#e1e0d9"
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
ACCENT, ACCENT_SOFT = "#2a78d6", "#cde2fb"


class SnaketicsApp:
    def __init__(self, root: tk.Tk, individuals: Sequence[Individual]):
        self.root = root
        self.individuals = sorted(individuals, key=lambda individual: -individual.fitness)
        self.simulation: Simulation | None = None
        self.colors: list[str] = []
        self.progress = 1.0 
        self.playing = False
        self._last_time = 0.0
        self._after_id: str | None = None

        root.title("snaketics")
        root.geometry("1200x780")
        root.configure(bg=PAGE)
        self._style()

        main = tk.Frame(root, bg=PAGE, padx=20, pady=20)
        main.pack(fill="both", expand=True)
        self._history_card(main).pack(side="left", fill="y", padx=(0, 16))
        self._board_card(main).pack(side="left", fill="both", expand=True)

        # Al abrir se ven los mejores
        self.tree.selection_set([str(k) for k in range(min(MAX_INDIVIDUALS, len(self.individuals)))])
        self.show_selection()

    def _style(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("Treeview", background=SURFACE, fieldbackground=SURFACE, foreground=INK,
                        rowheight=24, borderwidth=0)
        style.configure("Treeview.Heading", background=SURFACE, foreground=MUTED, relief="flat")
        style.map("Treeview", background=[("selected", ACCENT_SOFT)], foreground=[("selected", INK)])
        style.configure("TButton", background=SURFACE, bordercolor=BORDER, padding=(10, 4))
        style.configure("Primary.TButton", background=ACCENT, foreground="#ffffff", bordercolor=ACCENT)
        style.map("Primary.TButton", background=[("active", "#2367b9")])

    def _card(self, parent: tk.Widget, title: str) -> tk.Frame:
        outer = tk.Frame(parent, bg=BORDER, padx=1, pady=1)
        inner = tk.Frame(outer, bg=SURFACE, padx=14, pady=12)
        inner.pack(fill="both", expand=True)
        tk.Label(inner, text=title.upper(), bg=SURFACE, fg=MUTED, font=("Segoe UI", 8, "bold"),
                 anchor="w").pack(fill="x", pady=(0, 8))
        outer.body = inner
        return outer

    def _history_card(self, parent: tk.Widget) -> tk.Frame:
        card = self._card(parent, f"Histórico · {len(self.individuals)} individuos")
        table = tk.Frame(card.body, bg=SURFACE)
        table.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(table, columns=("architecture", "fitness"), show="headings", selectmode="extended")
        self.tree.heading("architecture", text="ARQUITECTURA", anchor="w")
        self.tree.heading("fitness", text="FITNESS", anchor="e")
        self.tree.column("architecture", width=200, anchor="w")
        self.tree.column("fitness", width=80, anchor="e")
        for index, individual in enumerate(self.individuals):
            self.tree.insert("", "end", iid=str(index), values=(individual.name, f"{individual.fitness:.1f}"))
        scrollbar = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self._limit_selection)
        self.tree.bind("<Double-1>", lambda _event: self.show_selection())

        self.selection_label = tk.Label(card.body, bg=SURFACE, fg=INK_2, anchor="w")
        self.selection_label.pack(fill="x", pady=(8, 0))
        ttk.Button(card.body, text="Ver en el tablero", style="Primary.TButton",
                   command=self.show_selection).pack(fill="x", pady=(6, 0))
        return card

    def _board_card(self, parent: tk.Widget) -> tk.Frame:
        card = self._card(parent, "Partida")
        self.canvas = tk.Canvas(card.body, bg=SURFACE, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _event: self.draw())

        controls = tk.Frame(card.body, bg=SURFACE)
        controls.pack(fill="x", pady=(10, 0))
        self.play_button = ttk.Button(controls, text="▶ Jugar", style="Primary.TButton", command=self.toggle_play)
        self.play_button.pack(side="left")
        ttk.Button(controls, text="Reiniciar", command=self.show_selection).pack(side="left", padx=(8, 0))
        self.status = tk.Label(controls, bg=SURFACE, fg=INK_2)
        self.status.pack(side="right")

        self.legend = tk.Frame(card.body, bg=SURFACE)
        self.legend.pack(fill="x", pady=(10, 0))
        return card

    def _limit_selection(self, _event=None) -> None:
        selected = self.tree.selection()
        if len(selected) > MAX_INDIVIDUALS:
            self.tree.selection_set(selected[:MAX_INDIVIDUALS])
            selected = selected[:MAX_INDIVIDUALS]
        self.selection_label.configure(text=f"Seleccionados: {len(selected)} de {MAX_INDIVIDUALS}")

    def show_selection(self) -> None:
        self.pause()
        chosen = [self.individuals[int(iid)] for iid in self.tree.selection()][:MAX_INDIVIDUALS]
        self.simulation = Simulation(chosen, DEFAULT_SEED)
        self.colors = similarity_colors(chosen)
        self.progress = 1.0
        self._build_legend()
        self.draw()

    def toggle_play(self) -> None:
        if self.playing:
            self.pause()
        elif self.simulation is not None and not self.simulation.finished:
            self.playing = True
            self.play_button.configure(text="❚❚ Pausa")
            self._last_time = time.perf_counter()
            self._tick()

    def pause(self) -> None:
        self.playing = False
        self.play_button.configure(text="▶ Jugar")
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None
        if self.progress < 1.0:
            self.progress = 1.0
            self.draw()

    def _tick(self) -> None:
        now = time.perf_counter()
        self.progress += min(now - self._last_time, 0.25) * STEPS_PER_SECOND
        self._last_time = now
        while self.progress >= 1.0 and not self.simulation.finished:
            self.simulation.step()
            self.progress -= 1.0
        if self.simulation.finished and self.progress >= 1.0:
            self.progress = 1.0
            self.pause()
        self.draw()
        if self.playing:
            self._after_id = self.root.after(FRAME_MS, self._tick)

    def draw(self) -> None:
        canvas = self.canvas
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 40 or height < 40 or self.simulation is None:
            return
        cell = min(width, height) // BOARD_SIZE
        left, top = (width - cell * BOARD_SIZE) // 2, (height - cell * BOARD_SIZE) // 2
        for k in range(BOARD_SIZE + 1):
            canvas.create_line(left + k * cell, top, left + k * cell, top + BOARD_SIZE * cell, fill=GRID)
            canvas.create_line(left, top + k * cell, left + BOARD_SIZE * cell, top + k * cell, fill=GRID)

        runs = self.simulation.runs
        # Con varias serpientes, más finas y algo desplazadas dentro de la casilla para que se distingan
        radius = cell * (0.27 if len(runs) == 1 else 0.15 if len(runs) <= 4 else 0.12)
        offsets = _offsets(len(runs), 0.0 if len(runs) == 1 else cell * 0.2)
        p = self.progress

        def center(position, offset):
            return left + (position[0] + 0.5) * cell + offset[0], top + (position[1] + 0.5) * cell + offset[1]

        for k, run in enumerate(runs):
            before, now = run.previous, run.snapshot()
            alive = now.alive or (before.alive and p < 0.5)   # si muere, cambia de aspecto a mitad de paso
            color = self.colors[k] if alive else blend(self.colors[k], SURFACE, DEAD_FADE)
            body = interpolate_body(before.body, now.body, p)
            direction = interpolate_direction(before.direction, now.direction, p / HEAD_TURN)
            draw_snake(canvas, [center(point, offsets[k]) for point in body], direction,
                       radius, color, SURFACE, INK, alive=alive)
            if before.apple is not None:
                # La manzana comida en este paso se encoge justo antes de que llegue la cabeza
                size = 1.0 if before.apple == now.apple else min(1.0, (1.0 - p) / APPLE_SHRINK)
                if size > 0.05:
                    draw_apple(canvas, center(before.apple, offsets[k]), radius * 0.95 * size, color, SURFACE)

        alive_count = sum(run.alive for run in runs)
        self.status.configure(text=f"Paso {self.simulation.steps} · vivas {alive_count} de {len(runs)}")
        for run, score in zip(runs, self._scores):
            score.configure(text=f"{run.score:,}".replace(",", ".") + ("" if run.alive else "  ✕"))

    def _build_legend(self) -> None:
        for child in self.legend.winfo_children():
            child.destroy()
        self._scores = []
        for k, run in enumerate(self.simulation.runs):
            row = tk.Frame(self.legend, bg=SURFACE)
            row.pack(fill="x")
            tk.Label(row, bg=self.colors[k], width=2).pack(side="left", padx=(0, 8), pady=1)
            tk.Label(row, text=run.individual.name, bg=SURFACE, fg=INK, anchor="w").pack(side="left")
            score = tk.Label(row, bg=SURFACE, fg=INK, width=10, anchor="e")
            score.pack(side="right")
            tk.Label(row, text=f"fitness {run.individual.fitness:.1f}", bg=SURFACE, fg=INK_2).pack(side="right")
            self._scores.append(score)


def _offsets(count: int, radius: float) -> list[tuple[float, float]]:
    return [(radius * math.cos(2 * math.pi * k / count - math.pi / 2),
             radius * math.sin(2 * math.pi * k / count - math.pi / 2)) for k in range(count)]


def launch(individuals: Sequence[Individual]) -> None:
    root = tk.Tk()
    SnaketicsApp(root, individuals)
    root.mainloop()
