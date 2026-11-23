"""Genera una repetición en HTML de las partidas de las mejores redes de una población.

Herramienta de desarrollo para ver jugar a las redes: evalúa una población con
`evaluate_population`, elige los mejores individuos, vuelve a jugar sus partidas
grabando cada paso y escribe una página HTML autocontenida con un reproductor.

Uso:
    python scripts/watch_networks.py
    python scripts/watch_networks.py --architecture RnnnnnnnnTnnnn --individuals 200 --top 5
    python scripts/watch_networks.py --population pesos.npy --output repeticion.html

Sin --population, la población se genera con pesos aleatorios Normal(0, 1).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from snaketics.evaluator.evaluator import (
    DEFAULT_GAMES,
    DEVICE,
    _build_network,
    _choose_actions,
    _decode_architecture,
    _flatten_observation,
    _game_seeds,
    _play_game,
    _run_networks,
    _weights_to_parameters,
    evaluate_population,
)
from snaketics.game import SnakeEnv

BOARD_SIZE = 10
TEMPLATE = Path(__file__).with_name("watch_networks_template.html")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--architecture", default="R" + "n" * 8,
                        help="capas ocultas de la red (por defecto 'R' + 8 'n': 304 -> 8 ReLU -> 3)")
    parser.add_argument("--population", type=Path,
                        help="fichero .npy con la matriz de pesos (individuos, parámetros)")
    parser.add_argument("--individuals", type=int, default=500,
                        help="tamaño de la población aleatoria si no se indica --population")
    parser.add_argument("--top", type=int, default=10, help="cuántos de los mejores individuos grabar")
    parser.add_argument("--games", type=int, default=DEFAULT_GAMES, help="partidas por individuo")
    parser.add_argument("--seed", type=int, default=2026, help="semilla de la población y de las partidas")
    parser.add_argument("--output", type=Path, default=Path("watch_networks.html"),
                        help="página HTML que se genera")
    return parser.parse_args()


def board_cells(observation: dict[str, np.ndarray]) -> dict[str, list[int] | int]:
    """Casillas ocupadas del tablero, como índices fila * 10 + columna."""
    grid = observation["grid"]
    cells = lambda channel: np.flatnonzero(grid[:, :, channel].ravel()).tolist()
    apple = cells(2)
    return {"body": cells(0), "head": cells(1)[0], "apple": apple[0] if apple else -1}


def end_reason(frames: list[dict]) -> str:
    """Motivo por el que terminó la partida, deducido de su evolución."""
    final_gain = frames[-1]["score"] - frames[-2]["score"]
    if final_gain >= 10000:
        return "tablero completo"
    if len(frames) - 1 >= 5000:
        return "límite de 5000 pasos"
    steps_since_apple = 0
    for previous, current in zip(frames, frames[1:]):
        steps_since_apple = 0 if current["score"] - previous["score"] >= 1000 else steps_since_apple + 1
    if steps_since_apple >= 100:
        return "100 pasos sin comer"
    return "choque"


def record_game(network, parameters: dict[str, torch.Tensor], game_seed: int) -> list[dict]:
    """Juega una partida de un único individuo grabando cada paso.

    Sigue las mismas reglas que `_play_game` (misma red, mismo desempate y
    misma secuencia de sorteos), así que el resultado es el mismo.
    """
    game = SnakeEnv()
    observation, info = game.reset(seed=game_seed)
    tie_rng = np.random.default_rng([game_seed, 1])
    frames = [{**board_cells(observation), "score": info["score"], "outputs": None, "action": None}]

    with torch.inference_mode():
        while True:
            inputs = torch.as_tensor(_flatten_observation(observation)[None], device=DEVICE)
            outputs = _run_networks(network, parameters, inputs)
            action = int(_choose_actions(outputs, coin=tie_rng.random() < 0.5)[0])
            observation, _, terminated, truncated, info = game.step(action)
            frames.append({
                **board_cells(observation),
                "score": info["score"],
                "outputs": [round(value, 3) for value in outputs[0].tolist()],
                "action": action,
            })
            if terminated or truncated:
                return frames


def main() -> None:
    arguments = parse_arguments()
    torch.set_num_threads(1)

    connections = _decode_architecture(arguments.architecture)
    network, parameter_count = _build_network(connections)
    if arguments.population is not None:
        population = np.load(arguments.population)
    else:
        rng = np.random.default_rng(arguments.seed)
        population = rng.standard_normal((arguments.individuals, parameter_count)).astype(np.float32)

    print(f"Evaluando {len(population)} individuos ({parameter_count} parámetros, {arguments.games} partidas)...")
    fitness = evaluate_population(arguments.architecture, population, games=arguments.games, seed=arguments.seed)
    game_seeds = _game_seeds(arguments.seed, arguments.games)

    best = np.argsort(-fitness, kind="stable")[:arguments.top]
    individuals = []
    for rank, index in enumerate(best, start=1):
        parameters = _weights_to_parameters(network, population[index:index + 1])
        games = []
        for game_seed in game_seeds:
            frames = record_game(network, parameters, game_seed)
            # La grabación debe reproducir exactamente la partida evaluada
            expected = _play_game(network, parameters, game_seed)[0]
            assert frames[-1]["score"] == expected, (index, game_seed, frames[-1]["score"], expected)
            games.append({"seed": game_seed, "score": frames[-1]["score"],
                          "reason": end_reason(frames), "frames": frames})
        individuals.append({"rank": rank, "index": int(index), "fitness": float(fitness[index]), "games": games})
        print(f"  #{rank}: individuo {index}, fitness {fitness[index]:.1f}")

    data = {
        "architecture": arguments.architecture,
        "layers": [connections[0][0]] + [out for _, out, _ in connections],
        "activations": [activation for _, _, activation in connections],
        "parameters": parameter_count,
        "population": len(population),
        "seed": arguments.seed,
        "board": BOARD_SIZE,
        "individuals": individuals,
    }
    html = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", json.dumps(data, separators=(",", ":")))
    arguments.output.write_text(html, encoding="utf-8")
    print(f"Repetición guardada en {arguments.output.resolve()}")


if __name__ == "__main__":
    main()
