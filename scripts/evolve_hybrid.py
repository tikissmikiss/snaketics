"""Híbrido: genético de arquitecturas (PGGG) + aprendizaje por refuerzo (PPO).

Experimento fuera del alcance de nuestro módulo. Combina:
  - El genético de arquitecturas de scripts/evolve_networks.py, salvo el
    tamaño de los bloques de neuronas, que aquí es de 64 (--neuron-block):
    N ::= B N | B, B ::= n^64, y de las activaciones de las capas ocultas,
    que aquí solo pueden ser ReLU (--activations): F ::= R. Población inicial GBIM, cruce de
    Whigham, mutación GBM, selección por torneo, reemplazo estacionario y
    fitness penalizado por tamaño: f = α · score/1000 − (1 − α) · parámetros/1000,
    con α = 0,99 (con 0,9 una red de 111 000 parámetros que come 8 manzanas
    quedaba por debajo de una de 20 000 que no come ninguna).
  - El entrenamiento PPO de scripts/train_rl.py en lugar del genético de
    pesos: cada arquitectura se entrena --ppo-steps pasos (1,5 M), con un
    coste de −10 por cada paso sin comer en lugar del +1 por moverse.

Cada arquitectura se guarda en cuanto termina de entrenarse (--snapshots-dir):
un .npy con sus instantáneas y una fila en arquitecturas.csv, para poder
verla en el visor sin esperar al final.

El score de cada arquitectura es el de su mejor instantánea de PPO, evaluada
con el evaluador del proyecto en --eval-games partidas (las mismas para todas
las arquitectura). Al final, la mejor red se valida con partidas nuevas.

Uso:
    python scripts/evolve_hybrid.py
    python scripts/evolve_hybrid.py --architecture Rnnnnnnnn      (solo PPO)
    python scripts/watch_networks.py --architecture <mejor> --population hybrid_snapshots.npy --top 5
"""
from __future__ import annotations

import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

import evolve_networks
import train_rl
from evolve_networks import (
    Node,
    WeightsResult,
    describe,
    grammar_based_mutation,
    random_tree,
    tournament_selection,
    whigham_crossover,
)
from snaketics.evaluator import evaluate_population, parameter_count


def configure_grammar(neuron_block: int, activations: str) -> None:
    """Ajusta la gramática del híbrido, solo en este proceso (los operadores de
    evolve_networks leen su tabla RULES; la tabla de longitudes de GBIM no
    cambia porque B y F siguen midiendo 1):
      - B ::= n^neuron_block (tamaño de los bloques de neuronas)
      - F ::= una producción por cada símbolo de `activations`
    """
    unknown = set(activations) - set(evolve_networks.HIDDEN_ACTIVATIONS)
    if not activations or unknown:
        raise ValueError(f"Activaciones no válidas: {activations!r}")
    evolve_networks.RULES["B"] = [["n"] * neuron_block]
    evolve_networks.RULES["F"] = [[activation] for activation in dict.fromkeys(activations)]


def train_with_ppo(architecture: str, arguments: argparse.Namespace, verbose: bool = False) -> WeightsResult:
    """Entrena la arquitectura con PPO y devuelve su mejor instantánea."""
    settings = train_rl.parse_arguments([])
    settings.architecture = architecture
    settings.total_steps = arguments.ppo_steps
    settings.eval_games = arguments.eval_games
    settings.seed = arguments.seed
    # Hambre: cada paso sin comer cuesta (en lugar del +1 por moverse) y el
    # límite de 100 pasos sin comer es truncated. Con muerte a los 100 pasos
    # PPO aprendía a dar vueltas a propósito; con este coste, R256-R128 llegó
    # a 8 269 en 1,5 M pasos.
    settings.penalize_hunger = False
    settings.hunger_cost = arguments.hunger_cost
    settings.hunger_terminal = False
    settings.output = None
    snapshots, fitness = train_rl.train_ppo(settings, verbose=verbose)
    best = int(np.argmax(fitness))
    return WeightsResult(architecture, float(fitness[best]), snapshots[best], snapshots, fitness, fitness.tolist())


def main() -> None:
    arguments = parse_arguments()
    configure_grammar(arguments.neuron_block, arguments.activations)
    torch.set_num_threads(arguments.torch_threads)
    rng = np.random.default_rng(arguments.seed)
    start = time.perf_counter()

    if arguments.architecture:
        print(f"PPO para {describe(arguments.architecture)} ({parameter_count(arguments.architecture)} parámetros)")
        finish(train_with_ppo(arguments.architecture, arguments, verbose=True), arguments, start)
        return

    # --- Genético de arquitecturas con PPO como entrenador ------------------
    cache: dict[str, tuple[float, WeightsResult]] = {}
    # Las arquitecturas de cada tanda se entrenan a la vez, una por proceso
    trainers = ProcessPoolExecutor(
        max_workers=arguments.parallel_architectures,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=torch.set_num_threads,
        initargs=(arguments.torch_threads,),
    )

    def architectures_fitness(trees: list[Node]) -> np.ndarray:
        """Fitness de varias arquitecturas; las que no están en la caché se
        entrenan en paralelo. El resultado de cada una no depende de en qué
        proceso ni con qué otras se entrene."""
        pending = {tree.word() for tree in trees} - cache.keys()
        futures = {trainers.submit(train_with_ppo, architecture, arguments): architecture
                   for architecture in sorted(pending)}
        for future in as_completed(futures):
            architecture = futures[future]
            result = future.result()
            size = parameter_count(architecture)
            score = arguments.alpha * result.best_score / 1000 - (1 - arguments.alpha) * size / 1000
            cache[architecture] = (score, result)
            save_architecture(result, size, score, arguments.snapshots_dir)
            print(f"    {describe(architecture):<24} parámetros {size:6d} | mejor score {result.best_score:8.1f}"
                  f" | fitness {score:7.3f} | {time.perf_counter() - start:5.0f} s", flush=True)
        return np.array([cache[tree.word()][0] for tree in trees])

    size = arguments.architecture_population
    print(f"Población inicial: {size} arquitecturas (GBIM, profundidad máxima {arguments.max_depth}), "
          f"{arguments.ppo_steps} pasos de PPO por arquitectura, {arguments.parallel_architectures} a la vez "
          f"con {arguments.torch_threads} hilos cada una")
    population = [random_tree(arguments.max_depth, rng) for _ in range(size)]
    fitness = architectures_fitness(population)

    offspring_count = max(2, 2 * round(size * arguments.architecture_replacement_rate / 2))
    for generation in range(1, arguments.architecture_generations + 1):
        chosen = tournament_selection(fitness, offspring_count, arguments.tournament, rng)
        offspring = []
        for first, second in zip(chosen[0::2], chosen[1::2]):
            if rng.random() < arguments.architecture_crossover_rate:
                offspring.extend(whigham_crossover(population[first], population[second], arguments.max_depth, rng))
            else:
                offspring.extend([population[first].copy(), population[second].copy()])
        offspring = [grammar_based_mutation(tree, arguments.max_depth, rng)
                     if rng.random() < arguments.architecture_mutation_rate else tree for tree in offspring]
        offspring_fitness = architectures_fitness(offspring)
        # Reemplazo estacionario: los hijos sustituyen a los peores
        worst = np.argsort(fitness, kind="stable")[:offspring_count]
        for slot, tree, value in zip(worst, offspring, offspring_fitness):
            population[slot], fitness[slot] = tree, value
        best = int(np.argmax(fitness))
        print(f"Generación {generation:3d}: mejor {describe(population[best].word())} "
              f"(fitness {fitness[best]:.3f}) | media {fitness.mean():.3f} | "
              f"{len(cache)} arquitecturas evaluadas", flush=True)

    trainers.shutdown()
    best_architecture = population[int(np.argmax(fitness))].word()
    finish(cache[best_architecture][1], arguments, start)


def save_architecture(result: WeightsResult, size: int, fitness: float, directory: Path) -> None:
    """Guarda las instantáneas de una arquitectura en cuanto termina de entrenarse.

    - <directorio>/<forma corta>.npy: instantáneas ordenadas de mejor a peor,
      listas para el visor (--population).
    - <directorio>/arquitecturas.csv: una fila por arquitectura con su cadena
      completa (la que necesita el visor en --architecture), score y fitness.
    Así se pueden ver los resultados mientras el genético sigue en marcha.
    """
    directory.mkdir(parents=True, exist_ok=True)
    name = describe(result.architecture)
    order = np.argsort(-result.fitness, kind="stable")
    np.save(directory / f"{name}.npy", result.population[order])
    index = directory / "arquitecturas.csv"
    if not index.exists():
        index.write_text("forma_corta,parametros,mejor_score,fitness,fichero,arquitectura\n", encoding="utf-8")
    with index.open("a", encoding="utf-8") as file:
        file.write(f"{name},{size},{result.best_score:.1f},{fitness:.3f},{name}.npy,{result.architecture}\n")


def finish(result: WeightsResult, arguments: argparse.Namespace, start: float) -> None:
    """Valida la mejor red con partidas nuevas y guarda sus instantáneas para el visor."""
    validation = evaluate_population(result.architecture, result.best_weights[None], games=arguments.validation_games,
                                     seed=arguments.seed + 1, workers=arguments.workers)[0]
    order = np.argsort(-result.fitness, kind="stable")
    np.save(arguments.output, result.population[order])
    print()
    print(f"Mejor arquitectura: {describe(result.architecture)} = {result.architecture}")
    print(f"Parámetros: {parameter_count(result.architecture)}")
    print(f"Score de la mejor instantánea ({arguments.eval_games} partidas): {result.best_score:.1f}")
    print(f"Score en {arguments.validation_games} partidas nuevas: {validation:.1f}")
    print(f"Tiempo total: {time.perf_counter() - start:.0f} s")
    print(f"Instantáneas guardadas en {arguments.output.resolve()} (de mejor a peor)")
    print(f"Para verla: python scripts/watch_networks.py --architecture {result.architecture} "
          f"--population {arguments.output} --top 5")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    general = parser.add_argument_group("general")
    general.add_argument("--architecture", help="arquitectura fija: solo se entrena con PPO")
    general.add_argument("--seed", type=int, default=2026, help="semilla del genético, de PPO y de las partidas")
    general.add_argument("--workers", type=int, default=None, help="procesos del evaluador en la validación")
    general.add_argument("--validation-games", type=int, default=20, help="partidas nuevas para validar la mejor red")
    general.add_argument("--output", type=Path, default=Path("hybrid_snapshots.npy"),
                         help="instantáneas de la mejor arquitectura, para el visor")
    general.add_argument("--snapshots-dir", type=Path, default=Path("hybrid_architectures"),
                         help="carpeta donde se guardan las instantáneas de cada arquitectura al terminar de entrenarla")

    ppo = parser.add_argument_group("PPO")
    ppo.add_argument("--ppo-steps", type=int, default=1_500_000, help="pasos de PPO por arquitectura")
    ppo.add_argument("--hunger-cost", type=float, default=10.0,
                     help="puntos que cuesta cada paso sin comer durante el entrenamiento (−0,01 escalado)")
    ppo.add_argument("--eval-games", type=int, default=20, help="partidas para evaluar cada instantánea")
    ppo.add_argument("--parallel-architectures", type=int, default=4,
                     help="arquitecturas que se entrenan a la vez, cada una en su proceso")
    ppo.add_argument("--torch-threads", type=int, default=4, help="hilos de PyTorch de cada entrenamiento")

    architectures = parser.add_argument_group("genético de arquitecturas")
    architectures.add_argument("--architecture-population", type=int, default=12, help="tamaño de la población")
    architectures.add_argument("--architecture-generations", type=int, default=10, help="generaciones")
    architectures.add_argument("--architecture-replacement-rate", type=float, default=0.34, help="tasa de reemplazo Tg")
    architectures.add_argument("--architecture-crossover-rate", type=float, default=1.0, help="probabilidad de cruce")
    architectures.add_argument("--architecture-mutation-rate", type=float, default=0.05, help="probabilidad de mutación")
    architectures.add_argument("--tournament", type=int, default=3, help="tamaño del torneo")
    architectures.add_argument("--max-depth", type=int, default=12, help="profundidad máxima D de los árboles")
    architectures.add_argument("--neuron-block", type=int, default=64,
                               help="neuronas de cada bloque B de la gramática (B ::= n^bloque)")
    architectures.add_argument("--activations", default="R",
                               help="activaciones permitidas en las capas ocultas (F ::= ...), p. ej. R o RTS")
    architectures.add_argument("--alpha", type=float, default=0.99,
                               help="α de f = α·score/1000 − (1−α)·parámetros/1000")
    return parser.parse_args()


if __name__ == "__main__":
    main()
