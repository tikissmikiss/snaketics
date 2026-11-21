from __future__ import annotations

import re
from typing import Sequence

from torch import nn

# Tamaño de la red, fijado por el tablero de 10x10:
# entrada = 10 x 10 casillas x 3 canales + 4 bits de dirección
INPUT_SIZE = 10 * 10 * 3 + 4
# salida = 3 acciones (izquierda, recto, derecha)
OUTPUT_SIZE = 3

# Activaciones permitidas en las capas ocultas, con su módulo de PyTorch.
# ELU y LeakyReLU usan los parámetros por defecto de PyTorch.
ACTIVATION_MODULES = {
    "S": nn.Sigmoid,
    "T": nn.Tanh,
    "R": nn.ReLU,
    "E": nn.ELU,
    "X": nn.LeakyReLU,
    "G": nn.GELU,
    "W": nn.SiLU,
    "M": nn.Mish,
}
HIDDEN_ACTIVATIONS = "".join(ACTIVATION_MODULES)
# Activación de la capa de salida (lineal: no añade ningún módulo)
OUTPUT_ACTIVATION = "L"

# Arquitectura válida: capa de entrada, una o más capas ocultas
# (activación oculta + neuronas) y capa de salida lineal.
ARCHITECTURE_PATTERN = re.compile(
    rf"n+(?:[{HIDDEN_ACTIVATIONS}]n+)+{OUTPUT_ACTIVATION}n+"
)


def evaluate(architecture: str, weights: Sequence[float]) -> float:
    """Construye la red descrita por `architecture`, le asigna `weights`
    y la evalúa jugando a Snake.

    Args:
        architecture: cadena que codifica la estructura de la red
            (neuronas 'n' y símbolos de activación).
        weights: pesos y sesgos de la red concatenados.

    Returns:
        Fitness obtenido jugando.

    Raises:
        ValueError: si la arquitectura no es válida o sus capas de entrada
            y salida no coinciden con el tablero de 10x10.
    """
    connections = _decode_architecture(architecture)

    # El tablero es fijo, así que la entrada y la salida también
    input_size = connections[0][0]
    output_size = connections[-1][1]
    if input_size != INPUT_SIZE:
        raise ValueError(
            f"La capa de entrada debe tener {INPUT_SIZE} neuronas, tiene {input_size}"
        )
    if output_size != OUTPUT_SIZE:
        raise ValueError(
            f"La capa de salida debe tener {OUTPUT_SIZE} neuronas, tiene {output_size}"
        )

    network, parameter_count = _build_network(connections)

    raise NotImplementedError


def _decode_architecture(architecture: str) -> list[tuple[int, int, str]]:
    """Decodifica la cadena de arquitectura en las conexiones densas de la red.

    Cada secuencia contigua de 'n' es una capa; cada símbolo de activación
    separa dos capas y es la activación de la capa siguiente.

    Ejemplo:
        'n'*304 + 'R' + 'n'*8 + 'L' + 'n'*3  ->  [(304, 8, 'R'), (8, 3, 'L')]

    Args:
        architecture: cadena que codifica la estructura de la red.

    Returns:
        Lista de tuplas (neuronas de entrada, neuronas de salida, activación),
        una por cada conexión densa (nn.Linear) en orden de la entrada a la
        salida. La activación se aplica tras esa conexión.

    Raises:
        ValueError: si la cadena no cumple el formato de arquitectura.
    """
    if not ARCHITECTURE_PATTERN.fullmatch(architecture):
        raise ValueError(f"Arquitectura no válida: {architecture!r}")

    # Tamaño de cada capa: longitud de cada bloque contiguo de 'n'
    layer_sizes = [len(block) for block in re.findall(r"n+", architecture)]
    # Símbolos de activación, en orden de aparición
    activations = re.findall(r"[^n]", architecture)

    # Cada conexión une una capa con la siguiente y usa la activación
    # que las separa
    return list(zip(layer_sizes[:-1], layer_sizes[1:], activations))


def _build_network(connections: list[tuple[int, int, str]],) -> tuple[nn.Sequential, int]:
    """Construye la red feedforward densa a partir de sus conexiones.

    Ejemplo:
        [(304, 8, 'R'), (8, 3, 'L')]  ->
        Sequential(Linear(304, 8), ReLU(), Linear(8, 3)), 2467

    Args:
        connections: lista de tuplas (neuronas de entrada, neuronas de
            salida, activación), tal como la devuelve `_decode_architecture`.

    Returns:
        Tupla (red, número total de parámetros). El número de parámetros
        cuenta todos los pesos y sesgos de la red.
    """
    layers: list[nn.Module] = []
    for in_features, out_features, activation in connections:
        layers.append(nn.Linear(in_features, out_features))
        # La salida lineal no lleva módulo de activación
        if activation != OUTPUT_ACTIVATION:
            layers.append(ACTIVATION_MODULES[activation]())

    network = nn.Sequential(*layers)
    parameter_count = sum(parameter.numel() for parameter in network.parameters())
    return network, parameter_count
