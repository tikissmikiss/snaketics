"""Evaluador de redes neuronales jugando a Snake.

Construye la red feedforward a partir de la cadena de arquitectura y de los
pesos de cada individuo, y la evalúa jugando partidas de SnakeEnv.

La evaluación se reparte entre varios procesos que se mantienen vivos entre
llamadas (pool persistente). Ver la guía de uso en README.md, en esta misma
carpeta, y la documentación de `evaluate_population`.
"""
from __future__ import annotations

import atexit
import multiprocessing
import os
import re
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import numpy as np
import torch
from torch import nn
from torch.func import functional_call

from snaketics.game import SnakeEnv

# Dispositivo donde se ejecutan las redes. Por defecto CPU; para usar la
# GPU basta con cambiarlo a torch.device("cuda").
DEVICE = torch.device("cpu")

# Tamaño de la red, fijado por el tablero de 10x10:
# entrada = 10 x 10 casillas x 3 canales + 4 bits de dirección
INPUT_SIZE = 10 * 10 * 3 + 4
# salida = 3 acciones (izquierda, recto, derecha)
OUTPUT_SIZE = 3

# Acciones de SnakeEnv, relativas a la orientación de la cabeza
ACTION_LEFT = 0
ACTION_STRAIGHT = 1
ACTION_RIGHT = 2

# Partidas que juega cada individuo si no se indica otra cantidad.
# Su fitness es la media de las puntuaciones de esas partidas.
DEFAULT_GAMES = 5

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

# Pool de procesos persistente: se crea en la primera evaluación que lo
# necesita y se reutiliza en las siguientes, para no pagar en cada
# generación el arranque de los procesos (cargar Python y PyTorch).
_pool: ProcessPoolExecutor | None = None
# Número de procesos del pool actual
_pool_workers = 0


def evaluate_population(
    architecture: str,
    population: np.ndarray,
    games: int = DEFAULT_GAMES,
    seed: int | None = None,
    workers: int | None = None,
) -> np.ndarray:
    """Evalúa jugando a Snake todos los individuos de una población.

    Todos los individuos comparten la arquitectura y solo se diferencian
    en sus pesos. La población se reparte en un trozo por proceso, y cada
    trozo juega cada partida en una tarea distinta (trozos × partidas
    tareas). Cada tarea evalúa su trozo en lote (ver `_evaluate_batch`).

    Cada individuo juega `games` partidas y su fitness es la media de sus
    puntuaciones. Todos los individuos juegan las mismas partidas (mismas
    semillas), para que la comparación entre ellos sea justa. El resultado
    no depende de `workers`: con la misma semilla, se obtiene el mismo
    fitness con cualquier número de procesos.

    Procesos:
        - Con `workers=1` todo se evalúa en el proceso que llama, sin
          crear procesos (útil para depurar y para los tests).
        - Con más procesos se usa un pool persistente que se crea en la
          primera llamada y se reutiliza en las siguientes. Si una llamada
          pide un número de procesos distinto, el pool se recrea con el
          nuevo número. Se cierra solo al terminar el programa, o antes
          con `shutdown()`.
        - Los procesos se crean con el método 'spawn' (en Windows y en
          Linux). Por eso el punto de entrada del programa (el script que
          se ejecuta directamente, aunque no llame a esta función) debe
          proteger su código con `if __name__ == "__main__":`, y ningún
          módulo debe hacer trabajo al importarse; si no, cada proceso
          nuevo lo volvería a ejecutar al arrancar.

    Args:
        architecture: cadena que codifica las capas ocultas de la red
            (símbolos de activación y neuronas 'n').
        population: matriz de forma (individuos, parámetros); cada fila
            son los pesos y sesgos concatenados de un individuo.
        games: partidas que juega cada individuo.
        seed: semilla de la evaluación. Con la misma semilla, la misma
            población obtiene siempre el mismo fitness. Si es None, se
            generan partidas nuevas en cada llamada.
        workers: número de procesos. Si es None, se usan tantos como
            CPUs lógicas tenga la máquina (`os.cpu_count()`, o 1 si no se
            pueden averiguar).

    Returns:
        Vector con el fitness de cada individuo, en el mismo orden que
        las filas de `population`.

    Raises:
        ValueError: si la arquitectura no es válida, si `population` no es
            una matriz, si su número de columnas no coincide con el número
            de parámetros de la red, si `games` es menor que 1 o si
            `workers` es menor que 1.
    """
    if games < 1:
        raise ValueError(f"Cada individuo debe jugar al menos una partida, games={games}")
    if workers is None:
        workers = os.cpu_count() or 1
    if workers < 1:
        raise ValueError(f"Hace falta al menos un proceso, workers={workers}")

    connections = _decode_architecture(architecture)
    _, expected_count = _build_network(connections)

    # Se valida aquí, una sola vez, antes de repartir la población
    if population.ndim != 2:
        raise ValueError(
            f"La población debe ser una matriz (individuos, parámetros), "
            f"tiene {population.ndim} dimensiones"
        )
    if population.shape[1] != expected_count:
        raise ValueError(
            f"Cada individuo debe tener {expected_count} parámetros, "
            f"tiene {population.shape[1]}"
        )

    # Sin individuos no hay nada que jugar
    if population.shape[0] == 0:
        return np.empty(0)

    game_seeds = _game_seeds(seed, games)

    # Con un solo proceso no se crea el pool: se evalúa aquí mismo
    if workers == 1:
        return _evaluate_batch(connections, population, game_seeds)
    return _evaluate_in_pool(connections, population, game_seeds, workers)


def parameter_count(architecture: str) -> int:
    """Número de parámetros (pesos y sesgos) de la red de una arquitectura.

    Es el número de columnas que debe tener la matriz de población que se
    pasa a `evaluate_population` con esa arquitectura.

    Ejemplo:
        parameter_count('R' + 'n'*8)  ->  304*8 + 8 + 8*3 + 3 = 2467

    Args:
        architecture: cadena que codifica las capas ocultas de la red.

    Returns:
        Número total de pesos y sesgos de la red.

    Raises:
        ValueError: si la arquitectura no es válida.
    """
    _, count = _build_network(_decode_architecture(architecture))
    return count


def shutdown() -> None:
    """Cierra el pool de procesos del evaluador, si está abierto.

    No es obligatorio llamarla: el pool se cierra solo al terminar el
    programa. Sirve para liberar los procesos antes, por ejemplo cuando
    se va a pasar un tiempo sin evaluar. La siguiente evaluación con más
    de un proceso vuelve a crear el pool.
    """
    global _pool, _pool_workers
    if _pool is not None:
        _pool.shutdown()
        _pool = None
        _pool_workers = 0


# El pool se cierra al terminar el programa
atexit.register(shutdown)


def _get_pool(workers: int) -> ProcessPoolExecutor:
    """Devuelve el pool persistente con `workers` procesos, creándolo si
    aún no existe o si el actual tiene otro número de procesos."""
    global _pool, _pool_workers
    if _pool is None or _pool_workers != workers:
        shutdown()
        _pool = ProcessPoolExecutor(
            max_workers=workers,
            # 'spawn' en todos los sistemas: mismo comportamiento en Windows
            # y Linux, y seguro si se pasa a ejecutar las redes en la GPU
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
        )
        _pool_workers = workers
    return _pool


def _init_worker() -> None:
    """Prepara cada proceso del pool al arrancar.

    Cada proceso usa un solo hilo de PyTorch: el paralelismo lo dan los
    procesos, y si cada uno abriera varios hilos competirían por las CPUs.
    """
    torch.set_num_threads(1)


def _evaluate_in_pool(
    connections: list[tuple[int, int, str]],
    population: np.ndarray,
    game_seeds: list[int],
    workers: int,
) -> np.ndarray:
    """Evalúa la población repartiéndola entre los procesos del pool.

    La población se divide en un trozo por proceso (menos si hay menos
    individuos que procesos, para que no haya trozos vacíos), y cada
    trozo juega cada partida en una tarea distinta. Así, las partidas de
    un individuo que juega mucho tiempo se reparten entre procesos en
    lugar de jugarse una detrás de otra.

    Args:
        connections: conexiones de la red, tal como las devuelve
            `_decode_architecture`.
        population: matriz de forma (individuos, parámetros).
        game_seeds: semilla de cada partida.
        workers: número de procesos del pool.

    Returns:
        Vector con el fitness de cada individuo, en el mismo orden que
        las filas de `population`.
    """
    chunks = np.array_split(population, min(workers, len(population)))
    pool = _get_pool(workers)

    # Una tarea por cada combinación (partida, trozo); cada una devuelve
    # la puntuación de esa partida para cada individuo del trozo
    futures = [
        [pool.submit(_evaluate_batch, connections, chunk, [game_seed]) for chunk in chunks]
        for game_seed in game_seeds
    ]
    try:
        # Matriz (individuos, partidas): los trozos se concatenan en el
        # orden original de la población
        scores = np.stack(
            [np.concatenate([future.result() for future in game_futures]) for game_futures in futures],
            axis=1,
        )
    except BrokenProcessPool:
        # Si un proceso ha muerto, el pool ya no sirve: se descarta para
        # que la siguiente llamada cree uno nuevo
        shutdown()
        raise
    return scores.mean(axis=1)


def _game_seeds(seed: int | None, games: int) -> list[int]:
    """Semillas de las partidas de una evaluación, comunes a todos los individuos.

    Args:
        seed: semilla de la evaluación, o None para generar partidas nuevas.
        games: número de partidas.

    Returns:
        Lista con una semilla por partida.
    """
    return np.random.default_rng(seed).integers(0, 2**31, size=games).tolist()


def _evaluate_batch(
    connections: list[tuple[int, int, str]],
    weights: np.ndarray,
    game_seeds: list[int],
) -> np.ndarray:
    """Evalúa en lote un subconjunto de la población jugando a Snake.

    Construye la red una sola vez y juega las partidas de todos los
    individuos del subconjunto a la vez, con una llamada a la red por paso.

    Args:
        connections: conexiones de la red, tal como las devuelve
            `_decode_architecture`.
        weights: matriz de forma (individuos, parámetros) con los pesos
            de los individuos del subconjunto.
        game_seeds: semilla de cada partida; todos los individuos juegan
            las mismas partidas.

    Returns:
        Vector con el fitness de cada individuo del subconjunto: la media
        de las puntuaciones de sus partidas.
    """
    network, _ = _build_network(connections)
    parameters = _weights_to_parameters(network, weights)

    # Matriz (individuos, partidas) con la puntuación de cada partida
    scores = np.stack([_play_game(network, parameters, seed) for seed in game_seeds], axis=1)
    return scores.mean(axis=1)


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


def _flatten_observation(observation: dict[str, np.ndarray]) -> np.ndarray:
    """Convierte una observación de SnakeEnv en el vector de entrada de la red.

    Se concatenan el tablero aplanado por filas (alto x ancho x canales)
    y los 4 bits de dirección: 10 x 10 x 3 + 4 = INPUT_SIZE valores.

    Args:
        observation: diccionario con 'grid' y 'direction', tal como lo
            devuelven `SnakeEnv.reset` y `SnakeEnv.step`.

    Returns:
        Vector float32 de INPUT_SIZE valores.
    """
    return np.concatenate([observation["grid"].ravel(), observation["direction"]]).astype(np.float32)


def _choose_actions(scores: torch.Tensor, coin: bool) -> np.ndarray:
    """Elige la acción de cada individuo a partir de las salidas de su red.

    Se elige la acción con la puntuación más alta. En caso de empate:
      - si recto está entre las empatadas, se elige recto;
      - si solo empatan izquierda y derecha, decide `coin`.

    Args:
        scores: tensor de forma (individuos, 3) con las puntuaciones de
            izquierda, recto y derecha.
        coin: resultado del sorteo al 50 % para este paso. True elige
            izquierda y False derecha; solo se usa si empatan ambas.

    Returns:
        Vector de enteros con la acción de cada individuo.
    """
    scores = scores.cpu().numpy()
    is_max = scores == scores.max(axis=1, keepdims=True)

    # Máximo único: la primera posición con el valor máximo
    actions = scores.argmax(axis=1)
    # Recto gana cualquier empate en el que participe
    actions[is_max[:, ACTION_STRAIGHT]] = ACTION_STRAIGHT
    # Empate solo entre izquierda y derecha: lo decide el sorteo
    left_right_tie = is_max[:, ACTION_LEFT] & is_max[:, ACTION_RIGHT] & ~is_max[:, ACTION_STRAIGHT]
    actions[left_right_tie] = ACTION_LEFT if coin else ACTION_RIGHT
    return actions


def _play_game(
    network: nn.Sequential,
    parameters: dict[str, torch.Tensor],
    game_seed: int,
) -> np.ndarray:
    """Juega una partida con cada individuo del lote, todas a la vez.

    Todas las partidas usan la misma semilla, así que todos los individuos
    empiezan en el mismo escenario. En cada paso se llama a la red una sola
    vez para todos los individuos cuya partida sigue en juego.

    El resultado de cada individuo depende solo de sus pesos y de
    `game_seed`, no de qué otros individuos haya en el lote. Por eso no
    cambia según cómo se reparta la población entre procesos.

    Args:
        network: red construida por `_build_network`.
        parameters: pesos apilados por individuo, tal como los devuelve
            `_weights_to_parameters`.
        game_seed: semilla de la partida.

    Returns:
        Vector con la puntuación final de la partida de cada individuo.
    """
    individual_count = next(iter(parameters.values())).shape[0]
    games = [SnakeEnv() for _ in range(individual_count)]
    observations = np.stack([_flatten_observation(game.reset(seed=game_seed)[0]) for game in games])
    scores = np.zeros(individual_count)

    # Sorteos para los empates entre izquierda y derecha: uno por paso,
    # compartido por todo el lote. Se usa una secuencia distinta de la
    # del juego para que no estén correlacionadas.
    tie_rng = np.random.default_rng([game_seed, 1])

    # Índices de los individuos cuya partida sigue en juego
    active = np.arange(individual_count)
    active_parameters = parameters

    with torch.inference_mode():
        while active.size > 0:
            inputs = torch.as_tensor(observations[active], device=DEVICE)
            outputs = _run_networks(network, active_parameters, inputs)
            actions = _choose_actions(outputs, coin=tie_rng.random() < 0.5)

            still_active = []
            for individual, action in zip(active, actions):
                observation, _, terminated, truncated, info = games[individual].step(int(action))
                scores[individual] = info["score"]
                if not (terminated or truncated):
                    observations[individual] = _flatten_observation(observation)
                    still_active.append(individual)

            # Los pesos solo se vuelven a seleccionar si ha terminado alguna partida
            if len(still_active) < active.size:
                active = np.array(still_active, dtype=np.int64)
                index = torch.as_tensor(active, device=DEVICE)
                active_parameters = {name: tensor[index] for name, tensor in parameters.items()}

    return scores
