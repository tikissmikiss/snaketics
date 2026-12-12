"""Ejecuta el doble genético completo del proyecto.

    genético de arquitecturas (snaketics.design_module)
      -> genético de pesos de cada arquitectura (snaketics.AlgoritmoGeneticoReal)
        -> evaluador (snaketics.evaluator)

El módulo de diseño solo se queda con el fitness de cada arquitectura. Este
script le pasa un evaluador que llama al genético de pesos y, además, guarda
la mejor red de cada arquitectura en cuanto termina de entrenarse:

    <carpeta>/hybrid_architectures/<forma corta>.npy   pesos de la mejor red
    <carpeta>/hybrid_architectures/arquitecturas.csv    una fila por arquitectura
    <carpeta>/fitness_cache.json                        caché del módulo de diseño
    <carpeta>/mejor_red.npy                             pesos de la mejor red final

Es el formato que lee el frontend, así que los resultados se pueden ver con:

    python -m snaketics.frontend --folder <carpeta>

Al empezar se borran la caché, las redes y la mejor red de la ejecución
anterior en esa carpeta, para no mezclar resultados obtenidos con otros
parámetros. Para conservarlos, usa otra carpeta con --folder.

Uso (desde la raíz del repositorio):
    python scripts/run.py
    python scripts/run.py --population 4 --generations 1 --weights-population 6 --weights-generations 2
    python scripts/run.py --trainer ppo                 (pesos con PPO en vez del genético real)
    python scripts/run.py --trainer ppo --population 4 --generations 1 --ppo-steps 50000
    python scripts/run.py --help

Con --trainer ppo, cada arquitectura se entrena con PPO (scripts/ppo.py) en
lugar de con el genético real; las opciones del genético de pesos se ignoran.
El score de una arquitectura es el de su mejor instantánea de PPO, evaluada
con el mismo evaluador y --games partidas.
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from snaketics.AlgoritmoGeneticoReal.AlgoritmoGeneticoReal import entrenamiento_red_neuronal
from snaketics.design_module import DesignModule
from snaketics.evaluator import evaluate_population, parameter_count, shutdown
from snaketics.evaluator.evaluator import DEFAULT_GAMES
from snaketics.frontend.backend_data import HYBRID_DIRECTORY, HYBRID_INDEX

from ppo import PPOSettings, entrenamiento_ppo   # scripts/ppo.py

CSV_COLUMNS = ["forma_corta", "parametros", "score", "fichero", "arquitectura"]
CACHE_FILE = "fitness_cache.json"
BEST_NETWORK_FILE = "mejor_red.npy"


def short_name(architecture: str) -> str:
    """'R' + 'n' * 64 + 'R' + 'n' * 72 -> 'R64-R72'."""
    return "-".join(f"{activation}{len(neurons)}"
                    for activation, neurons in re.findall(r"([A-Z])(n+)", architecture))


class TrainedNetworks:
    """Mejor red de cada arquitectura entrenada, guardada en el formato del frontend."""

    def __init__(self, folder: Path):
        self.directory = folder / HYBRID_DIRECTORY
        self.index = self.directory / HYBRID_INDEX
        self.weights: dict[str, np.ndarray] = {}
        self.scores: dict[str, float] = {}

    def add(self, architecture: str, weights: np.ndarray, score: float) -> None:
        self.weights[architecture] = np.asarray(weights, dtype=np.float32)
        self.scores[architecture] = score
        self.directory.mkdir(parents=True, exist_ok=True)
        np.save(self.directory / f"{short_name(architecture)}.npy", self.weights[architecture][None])
        self._write_index()

    def _write_index(self) -> None:
        # Se reescribe entero: una sola fila por arquitectura aunque se reentrene
        with self.index.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(CSV_COLUMNS)
            for architecture, score in sorted(self.scores.items(), key=lambda item: -item[1]):
                name = short_name(architecture)
                writer.writerow([name, parameter_count(architecture), f"{score:.1f}", f"{name}.npy", architecture])


def clear_previous_run(folder: Path) -> None:
    """Borra los resultados de la ejecución anterior en la carpeta.

    Solo borra lo que genera este script, no la carpeta entera.
    """
    removed = []
    for file in (folder / CACHE_FILE, folder / BEST_NETWORK_FILE):
        if file.is_file():
            file.unlink()
            removed.append(file.name)
    directory = folder / HYBRID_DIRECTORY
    if directory.is_dir():
        shutil.rmtree(directory)
        removed.append(f"{HYBRID_DIRECTORY}/")
    if removed:
        print(f"Borrados los resultados anteriores: {', '.join(removed)}")


def make_evaluator(trained: TrainedNetworks, games: int, ppo_settings: PPOSettings | None = None):
    """Evaluador para DesignModule: entrena los pesos y guarda la mejor red.

    Con `ppo_settings` entrena con PPO; si no, con el genético real.
    DesignModule solo pasa tam_poblacion, generacion_max y tam_elite (que
    PPO no usa); el número de partidas por evaluación se añade aquí.
    """

    def evaluate(architecture: str, **weight_ga_options):
        start = time.perf_counter()
        trainer = "PPO" if ppo_settings else "genético real"
        print(f"  Entrenando {short_name(architecture)} ({parameter_count(architecture)} parámetros) "
              f"con {trainer}...", flush=True)
        if ppo_settings:
            best = entrenamiento_ppo(architecture, ppo_settings, verbose=True)
        else:
            best = entrenamiento_red_neuronal(architecture, games=games, **weight_ga_options)
        trained.add(architecture, np.asarray(best.genes, dtype=np.float32), best.fitness)
        print(f"    score {best.fitness:.1f} en {time.perf_counter() - start:.0f} s", flush=True)
        return best

    return evaluate


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folder", type=Path, default=Path("resultados_run"),
                        help="carpeta de resultados (redes, caché y mejor red)")
    parser.add_argument("--seed", type=int, default=2026, help="semilla de ambos genéticos")
    parser.add_argument("--validation-games", type=int, default=20,
                        help="partidas nuevas para validar la mejor red")
    parser.add_argument("--trainer", choices=["genetico", "ppo"], default="genetico",
                        help="cómo se entrenan los pesos de cada arquitectura (por defecto: %(default)s)")

    design = parser.add_argument_group("genético de arquitecturas")
    design.add_argument("--population", type=int, default=10, help="tamaño de la población (par, >= 4)")
    design.add_argument("--generations", type=int, default=5, help="generaciones")
    design.add_argument("--elite", type=int, default=2, help="individuos de élite (población - élite debe ser par)")
    design.add_argument("--max-depth", type=int, default=6, help="profundidad máxima de los árboles")
    design.add_argument("--layer-penalty", type=float, default=50.0, help="penalización por capa oculta")
    design.add_argument("--neuron-penalty", type=float, default=0.5, help="penalización por neurona oculta")

    weights = parser.add_argument_group("genético de pesos")
    weights.add_argument("--weights-population", type=int, default=20, help="tamaño de la población")
    weights.add_argument("--weights-generations", type=int, default=15, help="generaciones")
    weights.add_argument("--weights-elite", type=int, default=4, help="individuos de élite")
    weights.add_argument("--games", type=int, default=DEFAULT_GAMES,
                         help="partidas que juega cada individuo en cada evaluación (por defecto, "
                              "DEFAULT_GAMES del evaluador: %(default)s). Con PPO, partidas de "
                              "cada evaluación de una instantánea")

    ppo = parser.add_argument_group("PPO (solo con --trainer ppo)")
    ppo.add_argument("--ppo-steps", type=int, default=1_500_000,
                     help="pasos de juego por arquitectura (con 500 000, R64 y R256-R128 aún no aprendían)")
    ppo.add_argument("--ppo-envs", type=int, default=32, help="partidas simultáneas")
    ppo.add_argument("--ppo-lr", type=float, default=2.5e-4, help="tasa de aprendizaje inicial (decae a 0)")
    ppo.add_argument("--hunger-cost", type=float, default=10.0,
                     help="puntos que cuesta cada paso sin comer al entrenar (evita que aprenda a dar vueltas)")
    ppo.add_argument("--death-penalty", type=float, default=1000.0, help="puntos que se restan al chocar")
    ppo.add_argument("--eval-every", type=int, default=20,
                     help="actualizaciones de PPO entre evaluaciones (cada una son ppo-envs × 128 pasos)")
    ppo.add_argument("--torch-threads", type=int, default=0,
                     help="hilos de PyTorch para PPO (0 = los que elija PyTorch)")
    arguments = parser.parse_args()
    if arguments.games < 1:
        parser.error("--games debe ser al menos 1")
    if arguments.ppo_steps < 1 or arguments.ppo_envs < 1 or arguments.eval_every < 1:
        parser.error("--ppo-steps, --ppo-envs y --eval-every deben ser al menos 1")
    return arguments


def main() -> None:
    arguments = parse_arguments()
    random.seed(arguments.seed)              # el genético de pesos usa el módulo random
    arguments.folder.mkdir(parents=True, exist_ok=True)
    clear_previous_run(arguments.folder)    # antes de crear DesignModule, que carga la caché al construirse
    trained = TrainedNetworks(arguments.folder)
    ppo_settings = None
    if arguments.trainer == "ppo":
        if arguments.torch_threads > 0:
            torch.set_num_threads(arguments.torch_threads)
        ppo_settings = PPOSettings(
            total_steps=arguments.ppo_steps,
            envs=arguments.ppo_envs,
            lr=arguments.ppo_lr,
            hunger_cost=arguments.hunger_cost,
            death_penalty=arguments.death_penalty,
            eval_every=arguments.eval_every,
            eval_games=arguments.games,
            seed=arguments.seed,
        )
    evaluator = make_evaluator(trained, arguments.games, ppo_settings)

    design = DesignModule(
        pop_size=arguments.population,
        max_depth=arguments.max_depth,
        rng=random.Random(arguments.seed),
        cache_path=arguments.folder / CACHE_FILE,
        fitness_evaluator=evaluator,
        weight_ga_pop_size=arguments.weights_population,
        weight_ga_generations=arguments.weights_generations,
        weight_ga_elite=arguments.weights_elite,
        layer_penalty=arguments.layer_penalty,
        neuron_penalty=arguments.neuron_penalty,
    )

    start = time.perf_counter()
    print(f"Genético de arquitecturas: población {arguments.population}, "
          f"{arguments.generations} generaciones, pesos con "
          f"{'PPO (' + str(arguments.ppo_steps) + ' pasos)' if ppo_settings else 'genético real'}, "
          f"{arguments.games} partidas por evaluación, "
          f"resultados en {arguments.folder.resolve()}")
    design.start_genetic_loop(iteration_n=arguments.generations, elitism_n=arguments.elite)

    best = max(design.population, key=lambda individual: individual.fitness)
    architecture = best._codify()
    if architecture not in trained.weights:
        # Su fitness venía de una caché sin la red guardada: se entrena otra vez
        print("La mejor arquitectura venía de la caché sin pesos guardados; se reentrena.")
        evaluator(architecture, tam_poblacion=arguments.weights_population,
                  generacion_max=arguments.weights_generations, tam_elite=arguments.weights_elite)
    weights = trained.weights[architecture]

    validation = evaluate_population(architecture, weights[None], games=arguments.validation_games,
                                     seed=arguments.seed + 1)[0]
    np.save(arguments.folder / BEST_NETWORK_FILE, weights[None])
    shutdown()

    print()
    print(f"Mejor arquitectura: {short_name(architecture)} ({parameter_count(architecture)} parámetros)")
    print(f"Fitness penalizado: {best.fitness:.1f}")
    print(f"Score de entrenamiento: {trained.scores[architecture]:.1f}")
    print(f"Score de validación ({arguments.validation_games} partidas nuevas): {validation:.1f}")
    print(f"Tiempo total: {time.perf_counter() - start:.0f} s")
    print()
    print("Para verla jugar:")
    print(f"  python -m snaketics.frontend --folder {arguments.folder}")


if __name__ == "__main__":
    main()
