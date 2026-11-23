from __future__ import annotations
import colorsys
from collections.abc import Sequence
import numpy as np
from .backend_data import Individual

WEIGHTS_SCALE = 0.25
MIN_SPREAD = 0.1
HUE_START = 230.0
HUE_END = 0.0


def similarity_colors(individuals: Sequence[Individual]) -> list[str]:
    coordinates = similarity_coordinates(individuals)
    if len(coordinates) == 0:
        return []
    low, high = float(coordinates.min()), float(coordinates.max())
    spread = max(high - low, MIN_SPREAD)
    middle = (low + high) / 2
    return [gradient(0.5 + (value - middle) / spread) for value in coordinates]


def gradient(position: float) -> str:
    position = min(max(position, 0.0), 1.0)
    return _hsv(HUE_START + (HUE_END - HUE_START) * position, 0.8, 0.95)


def architecture_distance(first: Individual, second: Individual) -> float:
    layers_a, layers_b = first.layers, second.layers
    depth = max(len(layers_a), len(layers_b))
    total = 0.0
    for index in range(depth):
        if index >= len(layers_a) or index >= len(layers_b):
            total += 1.0
            continue
        (activation_a, size_a), (activation_b, size_b) = layers_a[index], layers_b[index]
        total += abs(size_a - size_b) / max(size_a, size_b)
        total += 0.5 if activation_a != activation_b else 0.0
    return total / depth


def individual_distance(first: Individual, second: Individual) -> float:
    if first.architecture != second.architecture:
        return WEIGHTS_SCALE + architecture_distance(first, second)
    difference = np.linalg.norm(first.weights - second.weights)
    size = np.linalg.norm(first.weights) + np.linalg.norm(second.weights)
    return WEIGHTS_SCALE * float(difference / size) if size > 0 else 0.0


def similarity_coordinates(individuals: Sequence[Individual]) -> np.ndarray:
    distances = np.array([[individual_distance(a, b) for b in individuals] for a in individuals])
    return _mds_1d(distances)


def _mds_1d(distances: np.ndarray) -> np.ndarray:
    count = len(distances)
    if count < 2:
        return np.zeros(count)
    centering = np.eye(count) - np.full((count, count), 1 / count)
    gram = -0.5 * centering @ (distances ** 2) @ centering
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    coordinates = eigenvectors[:, -1] * np.sqrt(max(eigenvalues[-1], 0.0))
    # El signo del vector propio es arbitrario: se fija para que el orden sea estable
    if coordinates[np.argmax(np.abs(coordinates))] < 0:
        coordinates = -coordinates
    return coordinates


def blend(color: str, background: str, amount: float) -> str:
    first, second = _rgb(color), _rgb(background)
    mixed = [round(a + (b - a) * amount) for a, b in zip(first, second)]
    return "#{:02x}{:02x}{:02x}".format(*mixed)


def _hsv(hue_degrees: float, saturation: float, value: float) -> str:
    red, green, blue = colorsys.hsv_to_rgb(hue_degrees / 360, saturation, value)
    return "#{:02x}{:02x}{:02x}".format(round(red * 255), round(green * 255), round(blue * 255))


def _rgb(color: str) -> tuple[int, int, int]:
    return int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
