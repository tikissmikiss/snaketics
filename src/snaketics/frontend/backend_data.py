from __future__ import annotations
import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from snaketics.evaluator import evaluate_population, parameter_count
from snaketics.evaluator.evaluator import DEFAULT_GAMES

DEFAULT_SEED = 2026
HYBRID_DIRECTORY = "hybrid_architectures"
HYBRID_INDEX = "arquitecturas.csv"


@dataclass(frozen=True)
class Individual:
    architecture: str
    weights: np.ndarray = field(repr=False)
    fitness: float

    @property
    def layers(self) -> list[tuple[str, int]]:
        return [(activation, len(neurons)) for activation, neurons in re.findall(r"([A-Z])(n+)", self.architecture)]

    @property
    def name(self) -> str:
        return " → ".join(f"{activation}{size}" for activation, size in self.layers)


class NoBackendData(FileNotFoundError):
    """No hay resultados del backend que leer."""


def load_history(
    folder: str | Path = ".",
    games: int = DEFAULT_GAMES,
    seed: int = DEFAULT_SEED,
    workers: int | None = None,
) -> list[Individual]:
    directory = Path(folder) / HYBRID_DIRECTORY
    index = directory / HYBRID_INDEX
    individuals: list[Individual] = []
    if index.is_file():
        with index.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                individuals += _read_architecture(directory, row, games, seed, workers)
    if not individuals:
        raise NoBackendData(
            f"No hay resultados del backend en {directory.resolve()}. Genéralos con "
            f"scripts/evolve_hybrid.py o indica otra carpeta con --folder."
        )
    return individuals


def _read_architecture(directory: Path, row: dict, games: int, seed: int, workers: int | None) -> list[Individual]:
    architecture, path = row.get("arquitectura", ""), directory / row.get("fichero", "")
    try:
        weights = np.atleast_2d(np.load(path)).astype(np.float32)
        if weights.shape[1] != parameter_count(architecture):
            return []
    except (OSError, ValueError):
        return []
    fitness = evaluate_population(architecture, weights, games=games, seed=seed, workers=workers)
    return [Individual(architecture, row_weights, float(value)) for row_weights, value in zip(weights, fitness)]
