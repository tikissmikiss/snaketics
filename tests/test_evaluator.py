import pytest
from torch import nn

from snaketics.evaluator.evaluator import (
    ACTIVATION_MODULES,
    HIDDEN_ACTIVATIONS,
    INPUT_SIZE,
    OUTPUT_SIZE,
    _build_network,
    _decode_architecture,
    evaluate,
)

# Arquitectura nominal del tablero 10x10: 304 -> 8 ReLU -> 3 lineal
NOMINAL_ARCHITECTURE = "n" * 304 + "R" + "n" * 8 + "L" + "n" * 3


# =============================================================================
# _decode_architecture
# =============================================================================


# --- Arquitecturas válidas ---------------------------------------------------

@pytest.mark.parametrize(
    "architecture, expected",
    [
        (NOMINAL_ARCHITECTURE, [(304, 8, "R"), (8, 3, "L")]),
        # Capa oculta mínima (una neurona)
        ("nnRnLnn", [(2, 1, "R"), (1, 2, "L")]),
        # Varias capas ocultas con activaciones distintas
        (
            "nnTnnnMnLnnn",
            [(2, 3, "T"), (3, 1, "M"), (1, 3, "L")],
        ),
    ],
)
def test_decode_valid_architecture(architecture, expected):
    assert _decode_architecture(architecture) == expected


@pytest.mark.parametrize("activation", list(HIDDEN_ACTIVATIONS))
def test_decode_accepts_every_hidden_activation(activation):
    architecture = "nnn" + activation + "nn" + "L" + "nnn"
    assert _decode_architecture(architecture) == [(3, 2, activation), (2, 3, "L")]


def test_decode_connections_are_chained():
    # La salida de cada conexión debe ser la entrada de la siguiente
    connections = _decode_architecture("nnnnSnnnXnnGnnnnnLnnn")
    for current, following in zip(connections, connections[1:]):
        assert current[1] == following[0]


def test_decode_last_activation_is_linear():
    connections = _decode_architecture("nnnnEnnWnLnnn")
    assert connections[-1][2] == "L"


# --- Arquitecturas no válidas ------------------------------------------------

@pytest.mark.parametrize(
    "architecture",
    [
        pytest.param("", id="empty"),
        pytest.param("nnnLnn", id="no-hidden-layer"),
        pytest.param("nnRnn", id="no-output-activation"),
        pytest.param("nnRnnRnn", id="hidden-activation-at-output"),
        pytest.param("nnRnLnnLnn", id="two-output-activations"),
        pytest.param("nnLnRnn", id="output-activation-before-hidden"),
        pytest.param("nnRRnLnn", id="empty-hidden-layer"),
        pytest.param("RnnLnn", id="missing-input-layer"),
        pytest.param("nnRnnL", id="missing-output-layer"),
        pytest.param("nnDnLnn", id="removed-softmax-symbol"),
        pytest.param("nnZnLnn", id="unknown-symbol"),
        pytest.param("NNRNLNN", id="uppercase-neurons"),
        pytest.param("nnrnLnn", id="lowercase-activation"),
        pytest.param("nnRnLnn ", id="trailing-space"),
        pytest.param(" nnRnLnn", id="leading-space"),
        pytest.param("nnRnLnn\n", id="trailing-newline"),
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
    network, parameter_count = _build_network(_decode_architecture("nnnnSnnnXnnGnnnnnLnnn"))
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
# evaluate: validación de la arquitectura
# =============================================================================

def test_evaluate_rejects_invalid_architecture():
    with pytest.raises(ValueError, match="Arquitectura no válida"):
        evaluate("nnnLnn", [])


def test_evaluate_rejects_wrong_input_size():
    architecture = "n" * (INPUT_SIZE - 1) + "R" + "n" * 8 + "L" + "n" * OUTPUT_SIZE
    with pytest.raises(ValueError, match="capa de entrada"):
        evaluate(architecture, [])


def test_evaluate_rejects_wrong_output_size():
    architecture = "n" * INPUT_SIZE + "R" + "n" * 8 + "L" + "n" * (OUTPUT_SIZE + 1)
    with pytest.raises(ValueError, match="capa de salida"):
        evaluate(architecture, [])


def test_evaluate_accepts_nominal_dimensions():
    # Con dimensiones correctas no hay ValueError.
    # Provisional: evaluate aún no juega y lanza NotImplementedError;
    # hay que actualizar este test cuando se implemente.
    with pytest.raises(NotImplementedError):
        evaluate(NOMINAL_ARCHITECTURE, [])
