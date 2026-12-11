from __future__ import annotations

import random
import sys
import types
from pathlib import Path

# Avoid importing snaketics.__init__ (pulls optional game deps like gymnasium).
ROOT = Path(__file__).resolve().parents[1] / "src"
pkg = types.ModuleType("snaketics")
pkg.__path__ = [str(ROOT / "snaketics")]
sys.modules.setdefault("snaketics", pkg)

from snaketics.design_module import (
    DesignModule,
    Individual,
    build_grammar,
    generate_tree,
    load_fitness_cache,
    save_fitness_cache,
    shared_nt_symbols,
)


def test_generate_tree_respects_grammar_structure() -> None:
    grammar = build_grammar(input_size=304, output_size=3, n_block_size=8, n_minimum_size=64)
    tree = generate_tree(grammar, max_depth=6, rng=random.Random(0))

    layers = tree.to_layers()
    assert layers[0] == 304
    assert layers[-1] == 3
    assert len(layers) >= 3  # input + at least one hidden + output
    assert all(n > 0 for n in layers)
    # hidden layers are built from blocks/minimums of 8/64 in this grammar
    assert all(n % 8 == 0 for n in layers[1:-1])


def test_individual_evaluate_fitness_prefers_target() -> None:
    grammar = build_grammar(input_size=304, output_size=3, n_block_size=8)
    rng = random.Random(1)

    good = Individual(tree=generate_tree(grammar, max_depth=6, rng=rng), rng=rng)
    target = tuple(good.tree.hidden_layers())
    score_good = good.evaluate_fitness(target_hidden=target, max_fitness=1000.0)
    assert score_good == 1000.0

    other = Individual(tree=generate_tree(grammar, max_depth=6, rng=random.Random(2)), rng=rng)
    score_other = other.evaluate_fitness(target_hidden=target, max_fitness=1000.0)
    assert 0 < score_other <= 1000.0
    assert score_other <= score_good


def test_cache_roundtrip(tmp_path: Path) -> None:
    cache_path = tmp_path / "fitness_cache.json"
    cache = {(128, 96, 64): 999.5, (64,): 123.0}
    save_fitness_cache(cache, cache_path)

    loaded = load_fitness_cache(cache_path)
    assert loaded == cache


def test_whigham_crossover_produces_valid_children() -> None:
    grammar = build_grammar(input_size=304, output_size=3, n_block_size=8)
    rng = random.Random(22)
    a = Individual(tree=generate_tree(grammar, max_depth=6, rng=rng), rng=rng)
    b = Individual(tree=generate_tree(grammar, max_depth=6, rng=rng), rng=rng)

    common = shared_nt_symbols(a.tree, b.tree, {"H", "N"})
    assert common

    dm = DesignModule.__new__(DesignModule)
    dm.rng = random.Random(22)

    c1, c2 = DesignModule._wx_pair(dm, a, b)
    for child in (c1, c2):
        layers = child.tree.to_layers()
        assert layers[0] == 304
        assert layers[-1] == 3
        assert len(layers) >= 3
        assert child.fitness is None


def test_design_module_genetic_loop_runs(tmp_path: Path) -> None:
    cache_path = tmp_path / "fitness_cache.json"
    dm = DesignModule(pop_size=4, max_depth=5, rng=random.Random(22), cache_path=cache_path)

    assert len(dm.population) == 4
    assert all(ind.fitness is None for ind in dm.population)

    dm.start_genetic_loop(iteration_n=2, elitism_n=2)

    assert len(dm.population) == 4
    assert all(ind.fitness is not None for ind in dm.population)
    assert cache_path.exists()
    loaded = load_fitness_cache(cache_path)
    assert len(loaded) >= 1


def test_individual_codify_helpers() -> None:
    grammar = build_grammar(input_size=304, output_size=3, n_block_size=8)
    ind = Individual(tree=generate_tree(grammar, max_depth=6, rng=random.Random(0)))

    hidden = ind.tree.hidden_layers()
    assert ind._codify_alt() == hidden
    assert ind._codify() == "".join("R" + ("n" * n) for n in hidden)
    # Convention example
    ind2 = Individual(tree=generate_tree(grammar, max_depth=6, rng=random.Random(1)))
    # Build an explicit check on the representation contract
    expected = "".join("R" + "n" * n for n in ind2._codify_alt())
    assert ind2._codify() == expected


def test_real_evaluator_integration_and_penalties() -> None:
    grammar = build_grammar(input_size=304, output_size=3, n_block_size=8)
    ind = Individual(tree=generate_tree(grammar, max_depth=6, rng=random.Random(0)))
    hidden = ind.tree.hidden_layers()

    calls: list[dict] = []

    class Best:
        def __init__(self, fitness: float) -> None:
            self.fitness = fitness

    def fake_evaluator(arquitectura_str, capas, tam_poblacion, generacion_max, tam_elite):
        calls.append(
            {
                "arquitectura_str": arquitectura_str,
                "capas": capas,
                "tam_poblacion": tam_poblacion,
                "generacion_max": generacion_max,
                "tam_elite": tam_elite,
            }
        )
        return Best(6000.0)

    dm = DesignModule.__new__(DesignModule)
    dm.rng = random.Random(0)
    dm.fitness_evaluator = fake_evaluator
    dm.weight_ga_pop_size = 7
    dm.weight_ga_generations = 3
    dm.weight_ga_elite = 2
    dm.layer_penalty = 50.0
    dm.neuron_penalty = 0.5
    dm.fitness_cache = {}
    dm.cache_path = Path("unused.json")

    fitness = DesignModule._evaluate_architecture(dm, ind)

    assert len(calls) == 1
    assert calls[0]["arquitectura_str"] == ind._codify()
    assert calls[0]["capas"] == ind.tree.to_layers()
    assert calls[0]["capas"][0] == 304 and calls[0]["capas"][-1] == 3
    assert calls[0]["tam_poblacion"] == 7
    assert calls[0]["generacion_max"] == 3
    assert calls[0]["tam_elite"] == 2

    expected = 6000.0 - (50.0 * len(hidden)) - (0.5 * sum(hidden))
    assert fitness == max(0.0, expected)


def test_mock_evaluation_without_real_evaluator() -> None:
    cache_path = None
    dm = DesignModule(pop_size=4, max_depth=5, rng=random.Random(22), cache_path=":memory:") if False else None
    # direct call: no injected evaluator, no real import -> random mock in [1000, 10000]
    grammar = build_grammar(input_size=304, output_size=3, n_block_size=8)
    ind = Individual(tree=generate_tree(grammar, max_depth=5, rng=random.Random(3)))
    dm2 = DesignModule.__new__(DesignModule)
    dm2.rng = random.Random(123)
    dm2.fitness_evaluator = None
    dm2.weight_ga_pop_size = 20
    dm2.weight_ga_generations = 15
    dm2.weight_ga_elite = 4
    dm2.layer_penalty = 50.0
    dm2.neuron_penalty = 0.5
    dm2.fitness_cache = {}
    dm2.cache_path = Path("unused.json")
    # _get_real_evaluator returns None (commented import)
    value = dm2._evaluate_architecture(ind)
    assert 1000.0 <= value <= 10000.0
