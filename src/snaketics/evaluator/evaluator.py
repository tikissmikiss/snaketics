from __future__ import annotations

import re

import numpy as np
import torch
from torch import nn
from torch.func import functional_call

# Dispositivo donde se ejecutan las redes. Por defecto CPU; para usar la
# GPU basta con cambiarlo a torch.device("cuda").
DEVICE = torch.device("cpu")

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

# Arquitectura válida: una o más capas ocultas, cada una formada por su
# activación seguida de sus neuronas. La entrada y la salida son fijas
# y no forman parte de la cadena.
ARCHITECTURE_PATTERN = re.compile(rf"(?:[{HIDDEN_ACTIVATIONS}]n+)+")


def evaluate_population(architecture: str, population: np.ndarray) -> np.ndarray:
    """Evalúa jugando a Snake todos los individuos de una población.

    Todos los individuos comparten la arquitectura y solo se diferencian
    en sus pesos. La población se reparte en trozos y cada trozo se
    evalúa en lote (ver `_evaluate_batch`).

    Args:
        architecture: cadena que codifica las capas ocultas de la red
            (símbolos de activación y neuronas 'n').
        population: matriz de forma (individuos, parámetros); cada fila
            son los pesos y sesgos concatenados de un individuo.

    Returns:
        Vector con el fitness de cada individuo, en el mismo orden que
        las filas de `population`.

    Raises:
        ValueError: si la arquitectura no es válida, si `population` no es
            una matriz o si su número de columnas no coincide con el número
            de parámetros de la red.
    """
    connections = _decode_architecture(architecture)
    _, parameter_count = _build_network(connections)

    # Se valida aquí, una sola vez, antes de repartir la población
    if population.ndim != 2:
        raise ValueError(
            f"La población debe ser una matriz (individuos, parámetros), "
            f"tiene {population.ndim} dimensiones"
        )
    if population.shape[1] != parameter_count:
        raise ValueError(
            f"Cada individuo debe tener {parameter_count} parámetros, "
            f"tiene {population.shape[1]}"
        )

    # Sin individuos no hay nada que jugar
    if population.shape[0] == 0:
        return np.empty(0)

    # Provisional: toda la población en un único lote.
    # El reparto entre procesos se añadirá más adelante.
    return _evaluate_batch(connections, population)


def _evaluate_batch(
    connections: list[tuple[int, int, str]],
    weights: np.ndarray,
) -> np.ndarray:
    """Evalúa en lote un subconjunto de la población jugando a Snake.

    Construye la red una sola vez y juega las partidas de todos los
    individuos del subconjunto a la vez, con una llamada a la red por paso.

    Args:
        connections: conexiones de la red, tal como las devuelve
            `_decode_architecture`.
        weights: matriz de forma (individuos, parámetros) con los pesos
            de los individuos del subconjunto.

    Returns:
        Vector con el fitness de cada individuo del subconjunto.
    """
    network, _ = _build_network(connections)
    parameters = _weights_to_parameters(network, weights)

    raise NotImplementedError


def _decode_architecture(architecture: str) -> list[tuple[int, int, str]]:
    """Decodifica la cadena de arquitectura en las conexiones densas de la red.

    La cadena solo describe las capas ocultas: cada capa es un símbolo de
    activación seguido de una 'n' por neurona. La capa de entrada
    (INPUT_SIZE neuronas) y la de salida (OUTPUT_SIZE neuronas, lineal)
    son fijas por el tablero de 10x10 y se añaden aquí.

    Ejemplo:
        'R' + 'n'*8  ->  [(304, 8, 'R'), (8, 3, 'L')]

    Args:
        architecture: cadena que codifica las capas ocultas de la red.

    Returns:
        Lista de tuplas (neuronas de entrada, neuronas de salida, activación),
        una por cada conexión densa (nn.Linear) en orden de la entrada a la
        salida. La activación se aplica tras esa conexión.

    Raises:
        ValueError: si la cadena no cumple el formato de arquitectura.
    """
    if not ARCHITECTURE_PATTERN.fullmatch(architecture):
        raise ValueError(f"Arquitectura no válida: {architecture!r}")

    # Tamaño de cada capa oculta: longitud de cada bloque contiguo de 'n'
    hidden_sizes = [len(block) for block in re.findall(r"n+", architecture)]
    # Activación de cada capa oculta, en orden de aparición
    hidden_activations = re.findall(r"[^n]", architecture)

    # Se añaden la capa de entrada y la de salida, que son fijas
    layer_sizes = [INPUT_SIZE] + hidden_sizes + [OUTPUT_SIZE]
    activations = hidden_activations + [OUTPUT_ACTIVATION]

    # Cada conexión une una capa con la siguiente y usa la activación
    # que las separa
    return list(zip(layer_sizes[:-1], layer_sizes[1:], activations))


def _build_network(connections: list[tuple[int, int, str]]) -> tuple[nn.Sequential, int]:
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


def _weights_to_parameters(network: nn.Sequential, weights: np.ndarray) -> dict[str, torch.Tensor]:
    """Convierte la matriz de pesos de varios individuos en los parámetros
    de la red, apilados por individuo.

    Cada fila de `weights` contiene los parámetros de un individuo en el
    orden de PyTorch: capa a capa, primero `weight` (aplanado por filas)
    y después `bias`.

    Ejemplo, para 304 -> 8 -> 3 y N individuos:
        weights (N, 2467)  ->  {'0.weight': (N, 8, 304), '0.bias': (N, 8),
                                '2.weight': (N, 3, 8),   '2.bias': (N, 3)}

    Args:
        network: red construida por `_build_network`; solo se usan los
            nombres y las formas de sus parámetros.
        weights: matriz de forma (individuos, parámetros).

    Returns:
        Diccionario con un tensor float32 en DEVICE por cada parámetro de
        la red, con un primer eje adicional para los individuos.
    """
    all_weights = torch.as_tensor(weights, dtype=torch.float32, device=DEVICE)
    individual_count = all_weights.shape[0]

    parameters = {}
    offset = 0
    for name, parameter in network.named_parameters():
        size = parameter.numel()
        # Columnas de este parámetro, con la forma de la red por individuo
        block = all_weights[:, offset:offset + size]
        parameters[name] = block.reshape(individual_count, *parameter.shape)
        offset += size
    return parameters


def _run_networks(
    network: nn.Sequential,
    parameters: dict[str, torch.Tensor],
    observations: torch.Tensor,
) -> torch.Tensor:
    """Calcula la salida de la red para varios individuos a la vez, cada
    uno con sus propios pesos y su propia observación.

    `functional_call` ejecuta la red con unos pesos externos en lugar de
    los suyos, y `torch.vmap` repite esa ejecución para cada individuo
    del lote en una sola llamada.

    Args:
        network: red construida por `_build_network`; se usa su estructura
            (capas y activaciones), no sus pesos.
        parameters: pesos apilados por individuo, tal como los devuelve
            `_weights_to_parameters`.
        observations: tensor de forma (individuos, INPUT_SIZE).

    Returns:
        Tensor de forma (individuos, OUTPUT_SIZE) con las puntuaciones de
        cada acción para cada individuo.
    """

    def forward_one(individual_parameters, observation):
        # La red ejecutada con los pesos de un único individuo
        return functional_call(network, individual_parameters, (observation,))

    # vmap recorre a la vez el primer eje de los pesos y de las observaciones
    return torch.vmap(forward_one)(parameters, observations)
