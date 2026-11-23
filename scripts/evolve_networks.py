"""Construcción y entrenamiento evolutivo de redes para Snake, según las diapositivas del tema.

Experimento fuera del alcance de nuestro módulo (los genéticos son de los
compañeros): dos algoritmos evolutivos anidados que usan el evaluador.

1. Genético de arquitecturas: programación genética guiada por gramáticas
   (PGGG; tema 4.2, desde la diapositiva 18, y temas 3.1 y 3.2).
   - Gramática (meta-gramática G_{I,O,F} de redes profundas):
         S ::= A H F Z      A ::= n^304     Z ::= n^3
         H ::= H H | F N    N ::= B N | B   B ::= n^8
         F ::= S | T | R | E | X | G | W | M
     (En las diapositivas N ::= n N | n; se cambió por bloques de 8 neuronas
     para propiciar capas más grandes.)
     La entrada (A), la salida (Z) y su activación lineal son fijas en el
     evaluador, así que se evoluciona el árbol de derivación de H: su
     palabra es exactamente la cadena de arquitectura del proyecto
     (p. ej. 'Rnnn' + 'Tnn').
   - Población inicial: inicialización basada en gramáticas (GBIM), con
     profundidad máxima D.
   - Cruce de Whigham (WX): subárboles con el mismo no terminal.
   - Mutación basada en gramáticas (GBM): regenera con GBIM el subárbol de
     un nodo elegido al azar.
   - Selección por torneo y reemplazo estacionario (los hijos sustituyen a
     los peores).
   - Fitness penalizado por tamaño (diapositiva 9 del tema 4.2, adaptada a
     maximizar): f = α · score/1000 − (1 − α) · parámetros/1000.

2. Genético de pesos (temas 2.1, 2.2 y 4.1; sistema GANN de Barrios et al.):
   - Codificación real, genes normalizados en [0, 1] y traducidos al
     intervalo de pesos [--weight-min, --weight-max].
   - Selección proporcional por ruleta (muestreo universal estocástico).
   - Cruce morfológico (MMX) con n progenitores (impar).
   - Mutación: sustituye un gen elegido al azar por un valor aleatorio.
   - Reemplazo estacionario por lotes: los hijos sustituyen a los Tg·λ peores.

Todas las evaluaciones usan las mismas partidas (semilla fija) para que la
comparación entre redes y entre arquitecturas sea justa. Al final, la mejor
red se valida con partidas distintas para ver si generaliza.

Uso:
    python scripts/evolve_networks.py
    python scripts/evolve_networks.py --architecture Rnnnnnnnn     (solo el genético de pesos)
    python scripts/watch_networks.py --architecture <mejor> --population evolved_population.npy --top 5
"""
from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from snaketics.evaluator import evaluate_population, parameter_count
from snaketics.evaluator.evaluator import HIDDEN_ACTIVATIONS


# =============================================================================
# Genético de pesos: codificación real con cruce morfológico
# =============================================================================

def exploration_function(diversity: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    """Función de exploración/explotación φ del cruce morfológico.

    Lineal a trozos: φ(0) = a, φ(c⁻) = b, φ(c⁺) = 0, φ(1) = d.
      - Gen convergiendo (diversidad < c): φ < 0, se ensancha el intervalo
        de cruce (exploración).
      - Gen disperso (diversidad > c): φ > 0, se estrecha (búsqueda local).
    """
    low = a + (b - a) * diversity / c
    high = d * (diversity - c) / (1 - c)
    return np.where(diversity <= c, low, high)


def morphological_crossover(parents: np.ndarray, rng: np.random.Generator, phi: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Cruce morfológico (MMX) de varios grupos de progenitores a la vez.

    Args:
        parents: array (grupos, n, genes) con n progenitores (impar) por grupo,
            con los genes normalizados en [0, 1].
        phi: parámetros (a, b, c, d) de la función de exploración/explotación.

    Returns:
        Los dos descendientes de cada grupo, arrays (grupos, genes).
    """
    gene_min = parents.min(axis=1)
    gene_max = parents.max(axis=1)
    # 1. Diversidad de cada gen: gradiente morfológico de su columna
    diversity = gene_max - gene_min
    # 2. Intervalo de cruce de cada gen
    shift = exploration_function(diversity, *phi)
    interval_min = gene_min + shift
    interval_max = gene_max - shift
    # 3. Un descendiente al azar dentro del intervalo y el otro, su simétrico
    first = interval_min + rng.random(interval_min.shape) * (interval_max - interval_min)
    second = interval_min + interval_max - first
    # Los genes se mantienen dentro del dominio normalizado
    return np.clip(first, 0, 1), np.clip(second, 0, 1)


def roulette_selection(fitness: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """Selección proporcional al fitness por ruleta (muestreo universal
    estocástico): `count` marcadores equiespaciados sobre la ruleta."""
    weights = fitness - fitness.min() + 1.0  # positivos; el peor conserva algo de probabilidad
    cumulative = np.cumsum(weights / weights.sum())
    pointers = (rng.random() + np.arange(count)) / count
    chosen = np.searchsorted(cumulative, pointers)
    # Se barajan para que los grupos de cruce no sean siempre vecinos
    return rng.permutation(np.minimum(chosen, len(fitness) - 1))


@dataclass
class WeightsResult:
    """Resultado del genético de pesos para una arquitectura."""
    architecture: str
    best_score: float
    best_weights: np.ndarray
    population: np.ndarray      # pesos (no genes) de la población final
    fitness: np.ndarray
    history: list[float] = field(default_factory=list)  # mejor score por generación


def evolve_weights(architecture: str, arguments: argparse.Namespace, rng: np.random.Generator,
                   verbose: bool = False) -> WeightsResult:
    """Busca los pesos de una arquitectura con el genético de codificación real."""
    size = arguments.weights_population
    genes_count = parameter_count(architecture)
    phi = (arguments.phi_a, arguments.phi_b, arguments.phi_c, arguments.phi_d)

    def to_weights(genes: np.ndarray) -> np.ndarray:
        return (arguments.weight_min + genes * (arguments.weight_max - arguments.weight_min)).astype(np.float32)

    def evaluate(genes: np.ndarray) -> np.ndarray:
        return evaluate_population(architecture, to_weights(genes), games=arguments.games,
                                   seed=arguments.seed, workers=arguments.workers)

    genes = rng.random((size, genes_count))
    fitness = evaluate(genes)
    history = [float(fitness.max())]

    # Número de hijos por generación: Tg·λ, par porque el cruce da dos
    offspring_count = max(2, 2 * round(size * arguments.replacement_rate / 2))
    groups = offspring_count // 2
    for generation in range(1, arguments.weights_generations + 1):
        # Selección: n progenitores por cada cruce
        chosen = roulette_selection(fitness, groups * arguments.parents, rng)
        parents = genes[chosen].reshape(groups, arguments.parents, genes_count)
        # Cruce (con probabilidad pc; si no, los hijos son copias de dos progenitores)
        first, second = morphological_crossover(parents, rng, phi)
        no_crossover = rng.random(groups) >= arguments.crossover_rate
        first[no_crossover] = parents[no_crossover, 0]
        second[no_crossover] = parents[no_crossover, 1]
        offspring = np.concatenate([first, second])
        # Mutación: sustituye un gen al azar de algunos hijos
        mutated = np.flatnonzero(rng.random(offspring_count) < arguments.mutation_rate)
        offspring[mutated, rng.integers(0, genes_count, size=mutated.size)] = rng.random(mutated.size)
        # Evaluación y reemplazo estacionario: los hijos sustituyen a los peores
        offspring_fitness = evaluate(offspring)
        worst = np.argsort(fitness, kind="stable")[:offspring_count]
        genes[worst] = offspring
        fitness[worst] = offspring_fitness
        history.append(float(fitness.max()))
        if verbose:
            print(f"  generación {generation:3d}: mejor {fitness.max():8.1f} | "
                  f"media {fitness.mean():8.1f}", flush=True)

    best = int(np.argmax(fitness))
    weights = to_weights(genes)
    return WeightsResult(architecture, float(fitness[best]), weights[best], weights, fitness.copy(), history)


# =============================================================================
# Genético de arquitecturas: programación genética guiada por gramáticas
# =============================================================================

# Neuronas que añade cada bloque B: las capas crecen de NEURON_BLOCK en NEURON_BLOCK
NEURON_BLOCK = 8

# Producciones de la gramática para la parte oculta de la red (no terminal H).
# Modificación respecto a las diapositivas: N ::= n N | n se sustituye por
# N ::= B N | B con B ::= n^8. Con N ::= n N | n cada neurona añade un nivel
# de profundidad y GBIM genera sobre todo capas de 1-2 neuronas; con bloques,
# cada nivel añade 8 neuronas (con D = 12: mediana 8, máximo 64 por capa).
RULES: dict[str, list[list[str]]] = {
    "H": [["H", "H"], ["F", "N"]],
    "N": [["B", "N"], ["B"]],
    "B": [["n"] * NEURON_BLOCK],
    "F": [[activation] for activation in HIDDEN_ACTIVATIONS],
}
ROOT = "H"


def is_nonterminal(symbol: str) -> bool:
    return symbol in RULES


def _symbol_length(symbol: str, lengths: dict[str, float]) -> float:
    return lengths[symbol] if is_nonterminal(symbol) else 0


def production_length(production: list[str], lengths: dict[str, float]) -> float:
    """L(A ::= α) = 1 + máx L(B), B ∈ α (los terminales miden 0)."""
    return 1 + max(_symbol_length(symbol, lengths) for symbol in production)


def nonterminal_lengths() -> dict[str, float]:
    """Tabla de longitudes de GBIM: L(A) = mín L(A ::= α), por punto fijo."""
    lengths = {symbol: np.inf for symbol in RULES}
    changed = True
    while changed:
        changed = False
        for symbol, productions in RULES.items():
            best = min(production_length(production, lengths) for production in productions)
            if best < lengths[symbol]:
                lengths[symbol], changed = best, True
    return {symbol: int(length) for symbol, length in lengths.items()}


LENGTHS = nonterminal_lengths()


@dataclass
class Node:
    """Nodo de un árbol de derivación: un símbolo y sus hijos (vacío si es terminal)."""
    symbol: str
    children: list["Node"] = field(default_factory=list)

    def copy(self) -> "Node":
        return Node(self.symbol, [child.copy() for child in self.children])

    def word(self) -> str:
        """Palabra que genera el árbol: la cadena de arquitectura."""
        if not self.children:
            return self.symbol
        return "".join(child.word() for child in self.children)

    def depth(self) -> int:
        """Longitud del camino más largo hasta una hoja, sin contar la raíz."""
        return 1 + max(child.depth() for child in self.children) if self.children else 0

    def nodes(self) -> list[tuple["Node", "Node | None", int, int]]:
        """Todos los nodos como (nodo, padre, posición en el padre, profundidad).
        La raíz tiene padre None."""
        found = []

        def visit(node: Node, parent: Node | None, index: int, depth: int) -> None:
            found.append((node, parent, index, depth))
            for position, child in enumerate(node.children):
                visit(child, node, position, depth + 1)

        visit(self, None, -1, 0)
        return found


def grammar_based_tree(symbol: str, current_depth: int, target_depth: int, rng: np.random.Generator) -> Node:
    """Genera un subárbol con GBIM: en cada no terminal solo se eligen
    producciones que no superan la profundidad objetivo."""
    if not is_nonterminal(symbol):
        return Node(symbol)
    allowed = [production for production in RULES[symbol]
               if current_depth + production_length(production, LENGTHS) <= target_depth]
    production = allowed[rng.integers(len(allowed))]
    return Node(symbol, [grammar_based_tree(child, current_depth + 1, target_depth, rng) for child in production])


def random_tree(max_depth: int, rng: np.random.Generator) -> Node:
    """Individuo de la población inicial con GBIM: profundidad objetivo
    elegida al azar entre la mínima de la gramática y la máxima D."""
    target = int(rng.integers(LENGTHS[ROOT], max_depth + 1))
    return grammar_based_tree(ROOT, 0, target, rng)


def whigham_crossover(first: Node, second: Node, max_depth: int, rng: np.random.Generator,
                      attempts: int = 10) -> tuple[Node, Node]:
    """Cruce de Whigham: un nodo no terminal del primer padre (sin la raíz) y
    otro con el mismo no terminal del segundo; se intercambian los subárboles.
    Los hijos que superan la profundidad máxima se sustituyen por su padre."""
    child_one, child_two = first.copy(), second.copy()
    for _ in range(attempts):
        candidates = [(node, parent, index) for node, parent, index, _ in child_one.nodes()
                      if parent is not None and is_nonterminal(node.symbol)]
        if not candidates:
            break
        node, parent, index = candidates[rng.integers(len(candidates))]
        matches = [(other, other_parent, other_index) for other, other_parent, other_index, _ in child_two.nodes()
                   if other_parent is not None and other.symbol == node.symbol]
        if not matches:
            continue
        other, other_parent, other_index = matches[rng.integers(len(matches))]
        parent.children[index], other_parent.children[other_index] = other, node
        break
    # Control de la explosión de código: se respeta la profundidad máxima
    if child_one.depth() > max_depth:
        child_one = first.copy()
    if child_two.depth() > max_depth:
        child_two = second.copy()
    return child_one, child_two


def grammar_based_mutation(tree: Node, max_depth: int, rng: np.random.Generator) -> Node:
    """Mutación GBM: se elige un nodo no terminal y su subárbol se regenera con
    GBIM, manteniendo el símbolo y la profundidad máxima del árbol."""
    mutant = tree.copy()
    candidates = [(node, parent, index, level) for node, parent, index, level in mutant.nodes()
                  if is_nonterminal(node.symbol)]
    node, parent, index, level = candidates[rng.integers(len(candidates))]
    target = int(rng.integers(level + LENGTHS[node.symbol], max_depth + 1))
    replacement = grammar_based_tree(node.symbol, level, target, rng)
    if parent is None:
        return replacement
    parent.children[index] = replacement
    return mutant


def tournament_selection(fitness: np.ndarray, count: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """Selección por torneo: el mejor de `size` individuos al azar, `count` veces."""
    contestants = rng.integers(0, len(fitness), size=(count, size))
    return contestants[np.arange(count), np.argmax(fitness[contestants], axis=1)]


def describe(architecture: str) -> str:
    """Forma corta de una arquitectura: 'Rnnn' + 'Tnn' -> 'R3-T2'."""
    return "-".join(f"{block[0]}{len(block) - 1}" for block in re.findall(r"[^n]n+", architecture))


def main() -> None:
    arguments = parse_arguments()
    rng = np.random.default_rng(arguments.seed)
    start = time.perf_counter()

    if arguments.architecture:
        # Solo el genético de pesos, con una arquitectura fija
        print(f"Genético de pesos para {describe(arguments.architecture)} "
              f"({parameter_count(arguments.architecture)} parámetros)")
        result = evolve_weights(arguments.architecture, arguments, rng, verbose=True)
        finish(result, arguments, start)
        return

    # --- Genético de arquitecturas ----------------------------------------
    cache: dict[str, tuple[float, WeightsResult]] = {}

    def architecture_fitness(tree: Node) -> float:
        architecture = tree.word()
        if architecture not in cache:
            result = evolve_weights(architecture, arguments, np.random.default_rng(rng.integers(2**31)))
            size = parameter_count(architecture)
            score = arguments.alpha * result.best_score / 1000 - (1 - arguments.alpha) * size / 1000
            cache[architecture] = (score, result)
            print(f"    {describe(architecture):<24} parámetros {size:6d} | mejor score {result.best_score:8.1f}"
                  f" | fitness {score:7.3f} | {time.perf_counter() - start:5.0f} s", flush=True)
        return cache[architecture][0]

    size = arguments.architecture_population
    print(f"Población inicial: {size} arquitecturas (GBIM, profundidad máxima {arguments.max_depth})")
    population = [random_tree(arguments.max_depth, rng) for _ in range(size)]
    fitness = np.array([architecture_fitness(tree) for tree in population])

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
        offspring_fitness = np.array([architecture_fitness(tree) for tree in offspring])
        # Reemplazo estacionario: los hijos sustituyen a los peores
        worst = np.argsort(fitness, kind="stable")[:offspring_count]
        for slot, tree, value in zip(worst, offspring, offspring_fitness):
            population[slot], fitness[slot] = tree, value
        best = int(np.argmax(fitness))
        print(f"Generación {generation:3d}: mejor {describe(population[best].word())} "
              f"(fitness {fitness[best]:.3f}) | media {fitness.mean():.3f} | "
              f"{len(cache)} arquitecturas evaluadas", flush=True)

    best_architecture = population[int(np.argmax(fitness))].word()
    finish(cache[best_architecture][1], arguments, start)


def finish(result: WeightsResult, arguments: argparse.Namespace, start: float) -> None:
    """Valida la mejor red con partidas nuevas y guarda su población para el visor."""
    validation = evaluate_population(result.architecture, result.best_weights[None], games=arguments.validation_games,
                                     seed=arguments.seed + 1, workers=arguments.workers)[0]
    order = np.argsort(-result.fitness, kind="stable")
    np.save(arguments.output, result.population[order])
    print()
    print(f"Mejor arquitectura: {describe(result.architecture)} = {result.architecture}")
    print(f"Parámetros: {parameter_count(result.architecture)}")
    print(f"Mejor score en las partidas de entrenamiento ({arguments.games}): {result.best_score:.1f}")
    print(f"Score en {arguments.validation_games} partidas nuevas: {validation:.1f}")
    print(f"Tiempo total: {time.perf_counter() - start:.0f} s")
    print(f"Población final guardada en {arguments.output.resolve()}")
    print(f"Para verla: python scripts/watch_networks.py --architecture {result.architecture} "
          f"--population {arguments.output} --top 5")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    general = parser.add_argument_group("general")
    general.add_argument("--architecture", help="arquitectura fija: solo se ejecuta el genético de pesos")
    general.add_argument("--games", type=int, default=5, help="partidas por evaluación")
    general.add_argument("--validation-games", type=int, default=20, help="partidas nuevas para validar la mejor red")
    general.add_argument("--seed", type=int, default=2026, help="semilla de los genéticos y de las partidas")
    general.add_argument("--workers", type=int, default=None, help="procesos del evaluador (por defecto, CPUs)")
    general.add_argument("--output", type=Path, default=Path("evolved_population.npy"),
                         help="población final de la mejor arquitectura, para el visor")

    weights = parser.add_argument_group("genético de pesos")
    weights.add_argument("--weights-population", type=int, default=100, help="tamaño de la población (λ)")
    weights.add_argument("--weights-generations", type=int, default=250, help="generaciones")
    weights.add_argument("--replacement-rate", type=float, default=0.25, help="tasa de reemplazo Tg")
    weights.add_argument("--parents", type=int, default=5, help="progenitores por cruce MMX (impar)")
    weights.add_argument("--crossover-rate", type=float, default=1.0, help="probabilidad de cruce pc")
    weights.add_argument("--mutation-rate", type=float, default=0.05, help="probabilidad de mutación pm")
    weights.add_argument("--weight-min", type=float, default=-1.0, help="peso mínimo del dominio")
    weights.add_argument("--weight-max", type=float, default=1.0, help="peso máximo del dominio")
    weights.add_argument("--phi-a", type=float, default=-0.001, help="φ(0)")
    weights.add_argument("--phi-b", type=float, default=-0.133, help="φ(c⁻)")
    weights.add_argument("--phi-c", type=float, default=0.54, help="c: diversidad en la que φ cambia de signo")
    weights.add_argument("--phi-d", type=float, default=0.226, help="φ(1)")

    architectures = parser.add_argument_group("genético de arquitecturas")
    architectures.add_argument("--architecture-population", type=int, default=12, help="tamaño de la población")
    architectures.add_argument("--architecture-generations", type=int, default=10, help="generaciones")
    architectures.add_argument("--architecture-replacement-rate", type=float, default=0.34, help="tasa de reemplazo Tg")
    architectures.add_argument("--architecture-crossover-rate", type=float, default=1.0, help="probabilidad de cruce")
    architectures.add_argument("--architecture-mutation-rate", type=float, default=0.05, help="probabilidad de mutación")
    architectures.add_argument("--tournament", type=int, default=3, help="tamaño del torneo")
    architectures.add_argument("--max-depth", type=int, default=12, help="profundidad máxima D de los árboles")
    architectures.add_argument("--alpha", type=float, default=0.9,
                               help="α de f = α·score/1000 − (1−α)·parámetros/1000")
    arguments = parser.parse_args()
    if arguments.parents % 2 == 0:
        parser.error("--parents debe ser impar (cruce morfológico)")
    return arguments


if __name__ == "__main__":
    main()
