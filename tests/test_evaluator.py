import pytest

from snaketics.evaluator.evaluator import (
    HIDDEN_ACTIVATIONS,
    _decode_architecture,
)


# --- Arquitecturas válidas ---------------------------------------------------

@pytest.mark.parametrize(
    "architecture, expected",
    [
        # Arquitectura nominal del tablero 10x10: 304 -> 8 ReLU -> 3 lineal
        ("n" * 304 + "R" + "n" * 8 + "L" + "n" * 3, [(304, 8, "R"), (8, 3, "L")]),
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
