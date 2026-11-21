from __future__ import annotations

import re
from typing import Sequence

# Activaciones permitidas en las capas ocultas:
# S=Sigmoid, T=Tanh, R=ReLU, E=ELU, X=LeakyReLU, G=GELU, W=SiLU, M=Mish
HIDDEN_ACTIVATIONS = "STREXGWM"
# Activación de la capa de salida (lineal)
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
    """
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
