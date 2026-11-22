import numpy as np
import pytest
import torch
from torch import nn

import snaketics.evaluator as evaluator_package
import snaketics.evaluator.evaluator as evaluator_module
from snaketics.game import SnakeEnv
from snaketics.evaluator.evaluator import (
    ACTION_LEFT,
    ACTION_RIGHT,
    ACTION_STRAIGHT,
    ACTIVATION_MODULES,
    DEFAULT_GAMES,
    HIDDEN_ACTIVATIONS,
    INPUT_SIZE,
    OUTPUT_SIZE,
    DEVICE,
    _build_network,
    _choose_actions,
    _decode_architecture,
    _evaluate_batch,
    _flatten_observation,
    _play_game,
    _run_networks,
    _weights_to_parameters,
    evaluate_population,
)

# Arquitectura nominal: una capa oculta de 8 ReLU (red 304 -> 8 -> 3)
NOMINAL_ARCHITECTURE = "R" + "n" * 8


# =============================================================================
# _decode_architecture
# =============================================================================


# --- Arquitecturas válidas ---------------------------------------------------

@pytest.mark.parametrize(
    "architecture, expected",
    [
        (NOMINAL_ARCHITECTURE, [(304, 8, "R"), (8, 3, "L")]),
        # Capa oculta mínima (una neurona)
        ("Rn", [(304, 1, "R"), (1, 3, "L")]),
        # Varias capas ocultas con activaciones distintas
        (
            "TnnnMn",
            [(304, 3, "T"), (3, 1, "M"), (1, 3, "L")],
        ),
    ],
)
def test_decode_valid_architecture(architecture, expected):
    assert _decode_architecture(architecture) == expected


@pytest.mark.parametrize("activation", list(HIDDEN_ACTIVATIONS))
def test_decode_accepts_every_hidden_activation(activation):
    architecture = activation + "nn"
    assert _decode_architecture(architecture) == [(304, 2, activation), (2, 3, "L")]


def test_decode_adds_fixed_input_and_output_layers():
    connections = _decode_architecture("SnnnXnnGnnnnn")
    assert connections[0][0] == INPUT_SIZE
    assert connections[-1][1] == OUTPUT_SIZE


def test_decode_connections_are_chained():
    # La salida de cada conexión debe ser la entrada de la siguiente
    connections = _decode_architecture("SnnnXnnGnnnnn")
    for current, following in zip(connections, connections[1:]):
        assert current[1] == following[0]


def test_decode_last_activation_is_linear():
    connections = _decode_architecture("EnnWn")
    assert connections[-1][2] == "L"


# --- Arquitecturas no válidas ------------------------------------------------

@pytest.mark.parametrize(
    "architecture",
    [
        pytest.param("", id="empty"),
        pytest.param("nnn", id="no-activation"),
        pytest.param("R", id="empty-hidden-layer"),
        pytest.param("RRnn", id="consecutive-activations"),
        pytest.param("RnnT", id="trailing-activation"),
        pytest.param("nRnn", id="leading-neurons"),
        pytest.param("RnnLnnn", id="output-layer-included"),
        pytest.param("LnnRnn", id="output-activation-in-hidden"),
        pytest.param("n" * 304 + "R" + "n" * 8 + "L" + "n" * 3, id="old-full-format"),
        pytest.param("Dnn", id="removed-softmax-symbol"),
        pytest.param("Znn", id="unknown-symbol"),
        pytest.param("RNN", id="uppercase-neurons"),
        pytest.param("rnn", id="lowercase-activation"),
        pytest.param("Rnn ", id="trailing-space"),
        pytest.param(" Rnn", id="leading-space"),
        pytest.param("Rnn\n", id="trailing-newline"),
    ],
)
def test_decode_invalid_architecture_raises(architecture):
    with pytest.raises(ValueError):
        _decode_architecture(architecture)


# =============================================================================
# _build_network
# =============================================================================

def test_build_nominal_network_structure():
    network, _ = _build_network([(304, 8, "R"), (8, 3, "L")])

    assert isinstance(network, nn.Sequential)
    assert len(network) == 3
    assert isinstance(network[0], nn.Linear)
    assert isinstance(network[1], nn.ReLU)
    assert isinstance(network[2], nn.Linear)
    assert (network[0].in_features, network[0].out_features) == (304, 8)
    assert (network[2].in_features, network[2].out_features) == (8, 3)


@pytest.mark.parametrize(
    "connections, expected_count",
    [
        # (304*8 + 8) + (8*3 + 3), el ejemplo de la especificación
        ([(304, 8, "R"), (8, 3, "L")], 2467),
        # (2*1 + 1) + (1*2 + 2)
        ([(2, 1, "R"), (1, 2, "L")], 7),
        # (2*3 + 3) + (3*1 + 1) + (1*3 + 3)
        ([(2, 3, "T"), (3, 1, "M"), (1, 3, "L")], 19),
    ],
)
def test_build_network_parameter_count(connections, expected_count):
    _, parameter_count = _build_network(connections)
    assert parameter_count == expected_count


def test_build_network_parameter_count_matches_pytorch():
    # El número devuelto debe coincidir con los parámetros reales de la red
    network, parameter_count = _build_network(_decode_architecture("SnnnXnnGnnnnn"))
    assert parameter_count == sum(parameter.numel() for parameter in network.parameters())


@pytest.mark.parametrize("activation", list(HIDDEN_ACTIVATIONS))
def test_build_network_uses_activation_module(activation):
    network, _ = _build_network([(3, 2, activation), (2, 3, "L")])
    assert isinstance(network[1], ACTIVATION_MODULES[activation])


def test_build_network_default_activation_parameters():
    # ELU y LeakyReLU usan los valores por defecto de PyTorch
    network, _ = _build_network([(3, 2, "E"), (2, 2, "X"), (2, 3, "L")])
    assert network[1].alpha == 1.0
    assert network[3].negative_slope == 0.01


def test_build_network_output_layer_is_linear():
    # La salida lineal no añade módulo: la red termina en un nn.Linear
    network, _ = _build_network([(3, 2, "T"), (2, 4, "S"), (4, 3, "L")])
    assert isinstance(network[-1], nn.Linear)


def test_build_network_one_activation_per_hidden_layer():
    # Cada capa oculta añade Linear + activación; la salida solo Linear
    connections = [(3, 2, "T"), (2, 4, "S"), (4, 1, "G"), (1, 3, "L")]
    network, _ = _build_network(connections)

    linear_layers = [module for module in network if isinstance(module, nn.Linear)]
    assert len(linear_layers) == len(connections)
    assert len(network) == 2 * len(connections) - 1


# =============================================================================
# evaluate_population: validación de la arquitectura
# =============================================================================

# Población de 4 individuos para la arquitectura nominal (2467 parámetros)
NOMINAL_POPULATION = np.zeros((4, 2467), dtype=np.float32)


def test_evaluate_population_is_public():
    assert evaluator_package.evaluate_population is evaluate_population


def test_parameter_count_is_public():
    assert evaluator_package.parameter_count is evaluator_module.parameter_count


@pytest.mark.parametrize(
    "architecture, expected",
    [
        (NOMINAL_ARCHITECTURE, 304 * 8 + 8 + 8 * 3 + 3),
        ("Rn", 304 * 1 + 1 + 1 * 3 + 3),
        ("T" + "n" * 16 + "R" + "n" * 8, 304 * 16 + 16 + 16 * 8 + 8 + 8 * 3 + 3),
    ],
)
def test_parameter_count(architecture, expected):
    assert evaluator_module.parameter_count(architecture) == expected


def test_parameter_count_is_the_population_width():
    # Una población con parameter_count columnas se acepta sin error
    architecture = "G" + "n" * 5 + "S" + "n" * 2
    population = np.zeros((2, evaluator_module.parameter_count(architecture)), dtype=np.float32)
    fitness = evaluate_population(architecture, population, games=1, seed=0, workers=1)
    assert fitness.shape == (2,)


def test_parameter_count_rejects_invalid_architecture():
    with pytest.raises(ValueError, match="Arquitectura no válida"):
        evaluator_module.parameter_count("nnn")


def test_evaluate_population_rejects_invalid_architecture():
    with pytest.raises(ValueError, match="Arquitectura no válida"):
        evaluate_population("nnn", NOMINAL_POPULATION)


def test_evaluate_population_returns_one_fitness_per_individual():
    fitness = evaluate_population(NOMINAL_ARCHITECTURE, NOMINAL_POPULATION, seed=0)
    assert isinstance(fitness, np.ndarray)
    assert fitness.shape == (len(NOMINAL_POPULATION),)
    assert np.all(fitness >= 0)


# =============================================================================
# evaluate_population: validación de la población
# =============================================================================

@pytest.mark.parametrize(
    "population",
    [
        pytest.param(np.zeros(2467), id="vector"),
        pytest.param(np.zeros((2, 4, 2467)), id="3d"),
    ],
)
def test_evaluate_population_rejects_non_matrix(population):
    with pytest.raises(ValueError, match="matriz"):
        evaluate_population(NOMINAL_ARCHITECTURE, population)


@pytest.mark.parametrize("columns", [2466, 2468, 0])
def test_evaluate_population_rejects_wrong_parameter_count(columns):
    with pytest.raises(ValueError, match="2467 parámetros"):
        evaluate_population(NOMINAL_ARCHITECTURE, np.zeros((4, columns)))


def test_evaluate_population_empty_returns_empty_vector():
    fitness = evaluate_population(NOMINAL_ARCHITECTURE, np.zeros((0, 2467)))
    assert isinstance(fitness, np.ndarray)
    assert fitness.shape == (0,)


def test_evaluate_population_empty_still_checks_parameter_count():
    with pytest.raises(ValueError, match="parámetros"):
        evaluate_population(NOMINAL_ARCHITECTURE, np.zeros((0, 10)))


# =============================================================================
# _weights_to_parameters
# =============================================================================

def test_weights_to_parameters_shapes():
    network, count = _build_network([(304, 8, "R"), (8, 3, "L")])
    parameters = _weights_to_parameters(network, np.zeros((5, count)))

    assert list(parameters) == ["0.weight", "0.bias", "2.weight", "2.bias"]
    assert parameters["0.weight"].shape == (5, 8, 304)
    assert parameters["0.bias"].shape == (5, 8)
    assert parameters["2.weight"].shape == (5, 3, 8)
    assert parameters["2.bias"].shape == (5, 3)


def test_weights_to_parameters_follows_pytorch_order():
    # Para cada individuo, el resultado debe coincidir con cargar su fila
    # en la red con la función de PyTorch que define el orden de referencia
    network, count = _build_network(_decode_architecture("TnnnnnSnnnXnnnn"))
    rng = np.random.default_rng(0)
    weights = rng.standard_normal((4, count)).astype(np.float32)

    parameters = _weights_to_parameters(network, weights)

    for individual in range(len(weights)):
        nn.utils.vector_to_parameters(torch.from_numpy(weights[individual]), network.parameters())
        for name, expected in network.named_parameters():
            assert torch.equal(parameters[name][individual], expected.detach())


def test_weights_to_parameters_uses_every_weight_once():
    network, count = _build_network(_decode_architecture("RnnnnGnnn"))
    weights = np.arange(2 * count, dtype=np.float32).reshape(2, count)

    parameters = _weights_to_parameters(network, weights)

    # Al aplanar los parámetros de cada individuo se recupera su fila exacta
    for individual in range(2):
        flat = torch.cat([p[individual].flatten() for p in parameters.values()])
        assert torch.equal(flat, torch.from_numpy(weights[individual]))


def test_weights_to_parameters_type_and_device():
    network, count = _build_network([(304, 8, "R"), (8, 3, "L")])
    # Pesos en float64, como los generaría NumPy por defecto
    parameters = _weights_to_parameters(network, np.ones((3, count), dtype=np.float64))

    for tensor in parameters.values():
        assert tensor.dtype == torch.float32
        assert tensor.device == DEVICE


# =============================================================================
# _run_networks
# =============================================================================

def make_batch(architecture, individuals, seed=0):
    """Red, pesos y observaciones aleatorias para probar _run_networks."""
    rng = np.random.default_rng(seed)
    network, count = _build_network(_decode_architecture(architecture))
    weights = rng.standard_normal((individuals, count)).astype(np.float32)
    observations = torch.as_tensor(
        rng.integers(0, 2, (individuals, INPUT_SIZE)), dtype=torch.float32, device=DEVICE
    )
    return network, weights, observations


def test_run_networks_output_shape():
    network, weights, observations = make_batch(NOMINAL_ARCHITECTURE, 6)
    parameters = _weights_to_parameters(network, weights)

    output = _run_networks(network, parameters, observations)

    assert output.shape == (6, OUTPUT_SIZE)
    assert output.dtype == torch.float32
    assert output.device == DEVICE


@pytest.mark.parametrize(
    "architecture",
    [
        pytest.param(NOMINAL_ARCHITECTURE, id="nominal"),
        pytest.param("SnnnnTnnnRnnnnnEnnXnnnnGnnnWnnMnnnnn", id="all-activations"),
        pytest.param("R" + "n" * 100 + "T" + "n" * 64, id="large"),
    ],
)
def test_run_networks_matches_pytorch_network(architecture):
    # Para cada individuo, el resultado en lote debe coincidir con cargar
    # sus pesos en la nn.Sequential y ejecutarla de forma normal
    network, weights, observations = make_batch(architecture, 5)
    parameters = _weights_to_parameters(network, weights)

    with torch.inference_mode():
        output = _run_networks(network, parameters, observations)

    for individual in range(len(weights)):
        nn.utils.vector_to_parameters(torch.from_numpy(weights[individual]), network.parameters())
        with torch.inference_mode():
            expected = network(observations[individual])
        torch.testing.assert_close(output[individual], expected)


def test_run_networks_individuals_are_independent():
    # Cambiar los pesos de un individuo no debe afectar a la salida de otro
    network, weights, observations = make_batch(NOMINAL_ARCHITECTURE, 3)
    before = _run_networks(network, _weights_to_parameters(network, weights), observations)

    weights[1] += 10.0
    after = _run_networks(network, _weights_to_parameters(network, weights), observations)

    torch.testing.assert_close(after[0], before[0])
    torch.testing.assert_close(after[2], before[2])
    assert not torch.allclose(after[1], before[1])


def test_run_networks_single_individual():
    network, weights, observations = make_batch(NOMINAL_ARCHITECTURE, 1)
    output = _run_networks(network, _weights_to_parameters(network, weights), observations)
    assert output.shape == (1, OUTPUT_SIZE)


# =============================================================================
# _flatten_observation
# =============================================================================

def test_flatten_observation_shape_and_type():
    observation, _ = SnakeEnv().reset(seed=0)
    flat = _flatten_observation(observation)
    assert flat.shape == (INPUT_SIZE,)
    assert flat.dtype == np.float32


def test_flatten_observation_order():
    # Primero el tablero aplanado por filas y después la dirección
    observation, _ = SnakeEnv().reset(seed=0)
    flat = _flatten_observation(observation)
    np.testing.assert_array_equal(flat[:300], observation["grid"].ravel())
    np.testing.assert_array_equal(flat[300:], observation["direction"])


# =============================================================================
# _choose_actions
# =============================================================================

@pytest.mark.parametrize(
    "scores, coin, expected",
    [
        pytest.param([3.0, 1.0, 2.0], True, ACTION_LEFT, id="unique-left"),
        pytest.param([1.0, 3.0, 2.0], True, ACTION_STRAIGHT, id="unique-straight"),
        pytest.param([1.0, 2.0, 3.0], True, ACTION_RIGHT, id="unique-right"),
        pytest.param([2.0, 2.0, 1.0], False, ACTION_STRAIGHT, id="tie-left-straight"),
        pytest.param([1.0, 2.0, 2.0], True, ACTION_STRAIGHT, id="tie-straight-right"),
        pytest.param([2.0, 2.0, 2.0], True, ACTION_STRAIGHT, id="tie-all"),
        pytest.param([2.0, 1.0, 2.0], True, ACTION_LEFT, id="tie-left-right-coin-true"),
        pytest.param([2.0, 1.0, 2.0], False, ACTION_RIGHT, id="tie-left-right-coin-false"),
    ],
)
def test_choose_actions(scores, coin, expected):
    actions = _choose_actions(torch.tensor([scores]), coin)
    assert actions.tolist() == [expected]


def test_choose_actions_each_individual_independently():
    scores = torch.tensor([[3.0, 1.0, 2.0], [1.0, 1.0, 1.0], [2.0, 0.0, 2.0]])
    assert _choose_actions(scores, coin=False).tolist() == [ACTION_LEFT, ACTION_STRAIGHT, ACTION_RIGHT]


# =============================================================================
# _play_game
# =============================================================================

def make_population(architecture, individuals, seed=0):
    """Red y pesos aleatorios Normal(0, 1), como la población inicial."""
    network, count = _build_network(_decode_architecture(architecture))
    weights = np.random.default_rng(seed).standard_normal((individuals, count)).astype(np.float32)
    return network, weights


def play_always_straight(game_seed):
    """Puntuación de una partida en la que siempre se sigue recto."""
    game = SnakeEnv()
    game.reset(seed=game_seed)
    while True:
        _, _, terminated, truncated, info = game.step(ACTION_STRAIGHT)
        if terminated or truncated:
            return info["score"]


def test_play_game_returns_one_score_per_individual():
    network, weights = make_population(NOMINAL_ARCHITECTURE, 6)
    scores = _play_game(network, _weights_to_parameters(network, weights), game_seed=3)
    assert scores.shape == (6,)
    assert np.all(scores >= 0)


def test_play_game_matches_manual_game():
    # Con todos los pesos a cero, las 3 salidas empatan y siempre se elige
    # recto: el resultado debe coincidir con jugar a mano siempre recto
    network, count = _build_network(_decode_architecture(NOMINAL_ARCHITECTURE))
    parameters = _weights_to_parameters(network, np.zeros((2, count)))
    for game_seed in range(5):
        expected = play_always_straight(game_seed)
        np.testing.assert_array_equal(_play_game(network, parameters, game_seed), [expected, expected])


def test_play_game_is_reproducible():
    network, weights = make_population(NOMINAL_ARCHITECTURE, 8)
    parameters = _weights_to_parameters(network, weights)
    np.testing.assert_array_equal(
        _play_game(network, parameters, game_seed=7),
        _play_game(network, parameters, game_seed=7),
    )


def test_play_game_score_does_not_depend_on_the_batch():
    # Cada individuo obtiene lo mismo jugando solo que dentro de un lote:
    # el resultado no depende de cómo se reparta la población
    network, weights = make_population("TnnnnnnRnnnn", 10, seed=1)
    together = _play_game(network, _weights_to_parameters(network, weights), game_seed=11)
    for individual in range(len(weights)):
        alone = _play_game(network, _weights_to_parameters(network, weights[individual:individual + 1]), 11)
        assert alone[0] == together[individual]


def test_play_game_identical_individuals_get_identical_scores():
    network, weights = make_population(NOMINAL_ARCHITECTURE, 1)
    parameters = _weights_to_parameters(network, np.repeat(weights, 4, axis=0))
    scores = _play_game(network, parameters, game_seed=5)
    assert len(set(scores.tolist())) == 1


# =============================================================================
# _evaluate_batch y evaluate_population: partidas, media y semillas
# =============================================================================

def test_evaluate_batch_is_mean_of_games():
    network, weights = make_population(NOMINAL_ARCHITECTURE, 4)
    connections = _decode_architecture(NOMINAL_ARCHITECTURE)
    game_seeds = [10, 20, 30]

    fitness = _evaluate_batch(connections, weights, game_seeds)

    parameters = _weights_to_parameters(network, weights)
    expected = np.mean([_play_game(network, parameters, seed) for seed in game_seeds], axis=0)
    np.testing.assert_array_equal(fitness, expected)


def test_evaluate_population_same_seed_same_fitness():
    _, weights = make_population(NOMINAL_ARCHITECTURE, 6)
    first = evaluate_population(NOMINAL_ARCHITECTURE, weights, seed=42)
    second = evaluate_population(NOMINAL_ARCHITECTURE, weights, seed=42)
    np.testing.assert_array_equal(first, second)


def test_evaluate_population_uses_requested_number_of_games(monkeypatch):
    # Se cuenta cuántas partidas se juegan por evaluación
    import snaketics.evaluator.evaluator as module

    played = []
    original = module._play_game

    def counting_play_game(network, parameters, game_seed):
        played.append(game_seed)
        return original(network, parameters, game_seed)

    monkeypatch.setattr(module, "_play_game", counting_play_game)

    # Con un solo proceso, para que el contador vea todas las partidas
    evaluate_population(NOMINAL_ARCHITECTURE, NOMINAL_POPULATION, seed=0, workers=1)
    assert len(played) == DEFAULT_GAMES

    played.clear()
    evaluate_population(NOMINAL_ARCHITECTURE, NOMINAL_POPULATION, games=2, seed=0, workers=1)
    assert len(played) == 2


def test_evaluate_population_all_individuals_play_same_games():
    # Dos individuos idénticos en una población deben tener el mismo fitness
    _, weights = make_population(NOMINAL_ARCHITECTURE, 1)
    population = np.repeat(weights, 3, axis=0)
    fitness = evaluate_population(NOMINAL_ARCHITECTURE, population, seed=9)
    assert len(set(fitness.tolist())) == 1


@pytest.mark.parametrize("games", [0, -1])
def test_evaluate_population_rejects_invalid_games(games):
    with pytest.raises(ValueError, match="al menos una partida"):
        evaluate_population(NOMINAL_ARCHITECTURE, NOMINAL_POPULATION, games=games)


# =============================================================================
# evaluate_population: reparto entre procesos y pool persistente
# =============================================================================

@pytest.fixture(scope="module", autouse=True)
def close_pool_at_end():
    # Los tests de este módulo pueden dejar el pool abierto: se cierra al final
    yield
    evaluator_module.shutdown()


@pytest.mark.parametrize(
    "workers, individuals",
    [
        (2, 10),
        (3, 10),   # trozos de tamaño distinto (4, 3, 3)
        (4, 3),    # más procesos que individuos
        (2, 1),    # un único individuo
    ],
)
def test_evaluate_population_parallel_matches_single_process(workers, individuals):
    _, weights = make_population(NOMINAL_ARCHITECTURE, individuals, seed=3)
    single = evaluate_population(NOMINAL_ARCHITECTURE, weights, seed=11, workers=1)
    parallel = evaluate_population(NOMINAL_ARCHITECTURE, weights, seed=11, workers=workers)
    np.testing.assert_array_equal(parallel, single)


def test_evaluate_population_parallel_keeps_population_order():
    # Individuos distintos en cada posición: si el orden se alterase al
    # recomponer los trozos, el resultado no coincidiría con el de 1 proceso
    _, weights = make_population("Tnnnn", 12, seed=8)
    single = evaluate_population("Tnnnn", weights, seed=4, workers=1)
    assert len(set(single.tolist())) > 1, "la prueba necesita fitness distintos"
    parallel = evaluate_population("Tnnnn", weights, seed=4, workers=5)
    np.testing.assert_array_equal(parallel, single)


@pytest.mark.parametrize("workers", [0, -2])
def test_evaluate_population_rejects_invalid_workers(workers):
    with pytest.raises(ValueError, match="al menos un proceso"):
        evaluate_population(NOMINAL_ARCHITECTURE, NOMINAL_POPULATION, workers=workers)


def test_single_worker_does_not_create_pool():
    evaluator_module.shutdown()
    evaluate_population(NOMINAL_ARCHITECTURE, NOMINAL_POPULATION, seed=0, workers=1)
    assert evaluator_module._pool is None


@pytest.mark.parametrize("cpu_count, expected", [(6, 6), (None, 1)])
def test_default_workers_is_cpu_count(monkeypatch, cpu_count, expected):
    requested = []
    monkeypatch.setattr(evaluator_module.os, "cpu_count", lambda: cpu_count)
    monkeypatch.setattr(
        evaluator_module,
        "_evaluate_in_pool",
        lambda connections, population, game_seeds, workers: requested.append(workers),
    )
    monkeypatch.setattr(
        evaluator_module,
        "_evaluate_batch",
        lambda connections, population, game_seeds: requested.append(1),
    )
    evaluate_population(NOMINAL_ARCHITECTURE, NOMINAL_POPULATION, seed=0)
    assert requested == [expected]


def test_pool_is_reused_between_calls():
    evaluate_population(NOMINAL_ARCHITECTURE, NOMINAL_POPULATION, seed=0, workers=2)
    first_pool = evaluator_module._pool
    evaluate_population(NOMINAL_ARCHITECTURE, NOMINAL_POPULATION, seed=1, workers=2)
    assert first_pool is not None
    assert evaluator_module._pool is first_pool


def test_pool_is_recreated_with_different_workers():
    evaluate_population(NOMINAL_ARCHITECTURE, NOMINAL_POPULATION, seed=0, workers=2)
    first_pool = evaluator_module._pool
    evaluate_population(NOMINAL_ARCHITECTURE, NOMINAL_POPULATION, seed=0, workers=3)
    assert evaluator_module._pool is not first_pool
    assert evaluator_module._pool_workers == 3


def test_shutdown_closes_pool_and_next_call_recreates_it():
    evaluate_population(NOMINAL_ARCHITECTURE, NOMINAL_POPULATION, seed=0, workers=2)
    evaluator_module.shutdown()
    assert evaluator_module._pool is None
    # Cerrar dos veces no falla
    evaluator_module.shutdown()

    fitness = evaluate_population(NOMINAL_ARCHITECTURE, NOMINAL_POPULATION, seed=0, workers=2)
    assert fitness.shape == (len(NOMINAL_POPULATION),)
    assert evaluator_module._pool is not None


def test_shutdown_is_public():
    assert evaluator_package.shutdown is evaluator_module.shutdown
