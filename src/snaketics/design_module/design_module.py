from __future__ import annotations

# GBIM para la generación inicial
# WX para el cruce

import random
import copy
from pathlib import Path
from typing import Any, Callable

from .grammar_utils import (
    DerivationNode,
    Grammar,
    build_grammar,
    generate_tree,
    collect_nt_nodes,
    replace_subtree,
    shared_nt_symbols,
)
from .cache_utils import (
    ArchitectureKey,
    load_fitness_cache,
    save_fitness_cache,
    DEFAULT_CACHE_PATH,
)


class ANSI:
    RESET = "\033[0m"
    GREEN = "\033[92m"   # Acierto de caché
    YELLOW = "\033[93m"  # Evaluación nueva
    DIM = "\033[90m"     # Ya evaluado previamente (p. ej. élite)


class Individual:
    def __init__(
        self,
        tree: DerivationNode,
        fitness: float | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self.tree = tree
        self.fitness = fitness
        self.rng = rng if rng is not None else random.Random()

    def _codify(self) -> str:
        """Encodes hidden layers as 'R' + ('n' * neurons) per layer.

        Example: hidden layers [2, 4, 2] -> 'RnnRnnnnRnn'.
        Input and output layers are omitted (fixed by convention).
        """
        return "".join("R" + ("n" * n) for n in self._codify_alt())

    def _codify_alt(self) -> list[int]:
        """Returns hidden layer sizes as a list of ints.

        Example: hidden layers [2, 4, 2] -> [2, 4, 2].
        """
        return list(self.tree.hidden_layers())


class DesignModule:
    def __init__(
        self,
        pop_size: int = 10,
        max_depth: int = 6,
        rng: random.Random | None = None,
        cache_path: Path | str = DEFAULT_CACHE_PATH,
        fitness_evaluator: Callable[..., Any] | None = None,
        weight_ga_pop_size: int = 20,
        weight_ga_generations: int = 15,
        weight_ga_elite: int = 4,
        layer_penalty: float = 50.0,
        neuron_penalty: float = 0.5,
    ) -> None:
        if pop_size < 4 or pop_size % 2 == 1:
            raise ValueError("pop_size must be an even number >= 4")
        if max_depth < 1:
            raise ValueError("max_depth must be >= 1")
        if weight_ga_pop_size < 1:
            raise ValueError("weight_ga_pop_size must be >= 1")
        if weight_ga_generations < 1:
            raise ValueError("weight_ga_generations must be >= 1")
        if weight_ga_elite < 0:
            raise ValueError("weight_ga_elite must be >= 0")
        if layer_penalty < 0 or neuron_penalty < 0:
            raise ValueError("penalties must be >= 0")

        self.pop_size = pop_size
        self.max_depth = max_depth
        self.rng = rng if rng is not None else random.Random()
        self.grammar: Grammar = build_grammar(
            input_size=304,
            output_size=3,
            n_block_size=32,
        )

        self.cache_path = Path(cache_path)
        self.fitness_cache: dict[ArchitectureKey, float] = load_fitness_cache(self.cache_path)

        # Real evaluator integration. When connected, the evaluator is
        # entrenamiento_red_neuronal(arquitectura_str, tam_poblacion=..., generacion_max=..., tam_elite=...)
        # and returns an object with a `.fitness` attribute (the best trained individual).
        self.fitness_evaluator = fitness_evaluator
        self.weight_ga_pop_size = weight_ga_pop_size
        self.weight_ga_generations = weight_ga_generations
        self.weight_ga_elite = weight_ga_elite

        # Simplicity penalties (applied on real-evaluator fitness, scale ~1000-10000).
        self.layer_penalty = layer_penalty
        self.neuron_penalty = neuron_penalty

        self.population: list[Individual] = self._generate_population(
            self.grammar,
            self.pop_size,
            self.max_depth,
        )

    def start_genetic_loop(self, iteration_n: int = 1, elitism_n: int = 2) -> None:
        if iteration_n < 1:
            raise ValueError("iteration_n must be >= 1")

        if elitism_n < 0 or elitism_n >= self.pop_size:
            raise ValueError("elitism_n must be between 0 and pop_size - 1")

        num_offspring = self.pop_size - elitism_n
        if num_offspring % 2 != 0:
            raise ValueError("pop_size - elitism_n must be even for pairwise WX")

        self._evaluate_population(self.population)

        for gen in range(iteration_n):
            selected_individuals = self._tournament_selection(
                self.population,
                num_selections=num_offspring,
                k=2,
            )
            offspring = self._whigham_crossover(selected_individuals)
            self._evaluate_population(offspring)

            self.population = self._replacement(
                current_population=self.population,
                offspring=offspring,
                elitism_n=elitism_n,
            )
            self._print_population(
                self.population,
                header=f"--- Población tras generación {gen + 1}/{iteration_n} ---",
            )

    def _get_real_evaluator(self) -> Callable[..., Any]:
        """Returns the real weight-GA evaluator.

        The AlgoritmoGeneticoReal module lives in its own branch and will be
        merged into develop alongside this module.
        """
        from snaketics.AlgoritmoGeneticoReal.AlgoritmoGeneticoReal import (
            entrenamiento_red_neuronal,
        )

        return entrenamiento_red_neuronal

    def _evaluate_architecture(self, ind: Individual) -> float:
        """Evaluates an architecture using the real weight-search GA.

        Calls entrenamiento_red_neuronal(arquitectura_str, tam_poblacion=..., generacion_max=..., tam_elite=...)
        and applies simplicity penalties (layers/neurons) to the returned best fitness.
        """
        evaluator = self.fitness_evaluator or self._get_real_evaluator()
        best = evaluator(
            ind._codify(),
            tam_poblacion=self.weight_ga_pop_size,
            generacion_max=self.weight_ga_generations,
            tam_elite=self.weight_ga_elite,
        )
        base_fitness = float(best.fitness)

        # Light simplicity penalties (prefer smaller networks when performance is similar).
        n_hidden_layers = ind.tree.num_hidden_layers()
        n_hidden_neurons = sum(ind.tree.hidden_layers())
        penalized = (
            base_fitness
            - (self.layer_penalty * n_hidden_layers)
            - (self.neuron_penalty * n_hidden_neurons)
        )
        return max(0.0, penalized)

    def _evaluate_population(self, population: list[Individual]) -> tuple[int, int]:
        """Evaluates un-scored individuals; returns (cache_hits, new_evaluations)."""
        self._last_cache_hit_ids: set[int] = set()
        self._last_new_eval_ids: set[int] = set()

        cache_hits = 0
        new_evaluations = 0

        for ind in population:
            if ind.fitness is not None:
                continue

            arch_key: ArchitectureKey = tuple(ind.tree.hidden_layers())
            if arch_key in self.fitness_cache:
                ind.fitness = self.fitness_cache[arch_key]
                self._last_cache_hit_ids.add(id(ind))
                cache_hits += 1
                continue

            ind.fitness = self._evaluate_architecture(ind)
            self._last_new_eval_ids.add(id(ind))
            new_evaluations += 1
            self.fitness_cache[arch_key] = ind.fitness

        if new_evaluations > 0:
            save_fitness_cache(self.fitness_cache, self.cache_path)

        return cache_hits, new_evaluations

    def _tournament_selection(
        self,
        population: list[Individual],
        num_selections: int,
        k: int = 2,
    ) -> list[Individual]:
        if not population:
            raise ValueError("population cannot be empty")
        if num_selections < 0:
            raise ValueError("num_selections must be >= 0")
        if k < 1:
            raise ValueError("k must be >= 1")

        tournament_size = min(k, len(population))
        selected: list[Individual] = []

        for _ in range(num_selections):
            candidates = self.rng.sample(population, k=tournament_size)
            winner = max(
                candidates,
                key=lambda ind: ind.fitness if ind.fitness is not None else float("-inf"),
            )
            selected.append(winner)

        return selected

    def _replacement(
        self,
        current_population: list[Individual],
        offspring: list[Individual],
        elitism_n: int,
    ) -> list[Individual]:
        if elitism_n < 0 or elitism_n > len(current_population):
            raise ValueError("elitism_n out of valid range")

        sorted_pop = sorted(
            current_population,
            key=lambda ind: ind.fitness if ind.fitness is not None else float("-inf"),
            reverse=True,
        )
        elite = sorted_pop[:elitism_n]
        return elite + offspring

    def _generate_population(
        self,
        grammar: Grammar,
        pop_size: int,
        max_depth: int,
    ) -> list[Individual]:
        individuals = []
        codifications = []
        while(len(individuals) < pop_size):
            individual = Individual(tree=generate_tree(grammar, max_depth=max_depth, rng=self.rng))
            if (individual._codify() not in codifications):
                individuals.append(individual)
                codifications.append(individual._codify())
        for i in individuals:
            print("- ", i._codify_alt())
        return individuals

    def _whigham_crossover(
        self,
        selected_individuals: list[Individual],
    ) -> list[Individual]:
        """Pairs selected individuals sequentially and produces 2 children per pair."""
        if len(selected_individuals) % 2 != 0:
            raise ValueError("selected_individuals must have an even length to form pairs")

        offspring: list[Individual] = []
        for idx in range(0, len(selected_individuals), 2):
            parent_a = selected_individuals[idx]
            parent_b = selected_individuals[idx + 1]
            child_1, child_2 = self._wx_pair(parent_a, parent_b)
            offspring.extend([child_1, child_2])

        return offspring

    def _wx_pair(
        self,
        parent_a: Individual,
        parent_b: Individual,
        swappable_nts: set[str] | None = None,
    ) -> tuple[Individual, Individual]:
        """Applies Whigham crossover to a pair of individuals, returning 2 children."""
        if swappable_nts is None:
            # Excluimos 'S' para evitar intercambiar el árbol completo sin efecto
            swappable_nts = {"H", "N"}

        tree_a = copy.deepcopy(parent_a.tree)
        tree_b = copy.deepcopy(parent_b.tree)

        common_symbols = shared_nt_symbols(tree_a, tree_b, swappable_nts)
        if not common_symbols:
            return (
                Individual(tree=tree_a, fitness=None, rng=self.rng),
                Individual(tree=tree_b, fitness=None, rng=self.rng),
            )

        chosen_sym = self.rng.choice(common_symbols)
        candidates_a = collect_nt_nodes(tree_a, {chosen_sym})
        candidates_b = collect_nt_nodes(tree_b, {chosen_sym})

        sub_a = self.rng.choice(candidates_a)
        sub_b = self.rng.choice(candidates_b)

        # Clonamos ambos subárboles antes de sustituir para no pisar uno con el otro
        new_sub_for_a = copy.deepcopy(sub_b)
        new_sub_for_b = copy.deepcopy(sub_a)

        replace_subtree(tree_a, sub_a, new_sub_for_a)
        replace_subtree(tree_b, sub_b, new_sub_for_b)

        child_1 = Individual(tree=tree_a, fitness=None, rng=self.rng)
        child_2 = Individual(tree=tree_b, fitness=None, rng=self.rng)
        return child_1, child_2

    def _print_population(
        self,
        population: list[Individual],
        header: str | None = None,
        use_color: bool = True,
    ) -> None:
        if header:
            print(header)

        if not population:
            print("  (población vacía)")
            return

        cache_ids = getattr(self, "_last_cache_hit_ids", set())
        new_ids = getattr(self, "_last_new_eval_ids", set())

        for idx, ind in enumerate(population):
            arch = ",".join(map(str, ind.tree.to_layers()))
            fitness_str = f"{ind.fitness:.2f}" if ind.fitness is not None else "sin evaluar"

            if id(ind) in cache_ids:
                tag, color = "[CACHE]", ANSI.GREEN
            elif id(ind) in new_ids:
                tag, color = "[NEW]  ", ANSI.YELLOW
            else:
                tag, color = "[KEPT] ", ANSI.DIM

            line = f"  [{idx:02d}] {tag} arquitectura=[{arch}] | fitness={fitness_str}"
            if use_color:
                print(f"{color}{line}{ANSI.RESET}")
            else:
                print(line)
