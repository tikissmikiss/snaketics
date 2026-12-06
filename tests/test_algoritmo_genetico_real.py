"""Pruebas de la selección y la mutación del algoritmo genético real.

El módulo se carga directamente desde su ruta porque el directorio
``algoritmo-Genetico-Real`` no es un paquete Python importable (contiene
guiones y no tiene ``__init__.py``).

Contrato que se comprueba
-------------------------
Selección (``seleccion_proporcional``, ``seleccion_ruleta`` y
``seleccion_torneo``):

* devuelven exactamente ``tam`` individuos;
* todos los individuos devueltos pertenecen a la población de entrada;
* los individuos con mayor fitness se eligen con más frecuencia;
* si el fitness total es cero no deben fallar (reparto uniforme).

Mutación (``mutacion``):

* devuelve un ``Individuo`` nuevo con la misma longitud de genes;
* conserva el multiconjunto de genes (intercambia dos posiciones);
* no modifica el individuo original ni su lista de genes;
* nunca usa índices fuera de rango.
"""

from collections import Counter
import importlib.util
from pathlib import Path
import random
import subprocess
import sys

import pytest


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "snaketics"
    / "algoritmo-Genetico-Real"
    / "AlgoritmoGeneticoReal.py"
)

_spec = importlib.util.spec_from_file_location("algoritmo_genetico_real", MODULE_PATH)
agr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agr)


SELECCION_FUNCIONES = [
    pytest.param(agr.seleccion_proporcional, id="proporcional"),
    pytest.param(agr.seleccion_ruleta, id="ruleta"),
    pytest.param(agr.seleccion_torneo, id="torneo"),
]


@pytest.fixture(autouse=True)
def _estado_aleatorio():
    """Fija la semilla y restaura el estado global al terminar cada test."""
    estado = random.getstate()
    random.seed(12345)
    try:
        yield
    finally:
        random.setstate(estado)


def crear_poblacion(fitnesses):
    """Crea una población con genes distintos y los fitness indicados."""
    poblacion = []
    for i, fitness in enumerate(fitnesses):
        individuo = agr.Individuo([float(i), float(i + 10)])
        individuo.fitness = float(fitness)
        poblacion.append(individuo)
    return poblacion


# =============================================================================
# Selección
# =============================================================================


@pytest.mark.parametrize("funcion", SELECCION_FUNCIONES)
def test_seleccion_devuelve_tam_individuos(funcion):
    poblacion = crear_poblacion([1, 2, 3, 4])

    seleccionados = funcion(poblacion, tam=6)

    assert len(seleccionados) == 6


@pytest.mark.parametrize("funcion", SELECCION_FUNCIONES)
def test_seleccion_solo_elige_miembros_de_la_poblacion(funcion):
    poblacion = crear_poblacion([1, 2, 3, 4])
    ids_validos = {id(individuo) for individuo in poblacion}

    seleccionados = funcion(poblacion, tam=20)

    for individuo in seleccionados:
        assert id(individuo) in ids_validos


@pytest.mark.parametrize("funcion", SELECCION_FUNCIONES)
def test_seleccion_favorece_mayor_fitness(funcion):
    poblacion = crear_poblacion([1, 2, 3, 4])
    peor, mejor = poblacion[0], poblacion[-1]
    cuenta_mejor = 0
    cuenta_peor = 0

    for _ in range(2000):
        elegido = funcion(poblacion, tam=1)[0]
        if elegido is mejor:
            cuenta_mejor += 1
        elif elegido is peor:
            cuenta_peor += 1

    assert cuenta_mejor > cuenta_peor, (
        f"El individuo con mayor fitness fue elegido {cuenta_mejor} veces y el "
        f"de menor fitness {cuenta_peor}."
    )


@pytest.mark.parametrize(
    "funcion",
    [
        pytest.param(agr.seleccion_proporcional, id="proporcional"),
        pytest.param(agr.seleccion_ruleta, id="ruleta"),
    ],
)
def test_seleccion_con_fitness_total_cero_no_falla(funcion):
    poblacion = crear_poblacion([0, 0, 0, 0])

    seleccionados = funcion(poblacion, tam=5)

    assert len(seleccionados) == 5


def test_seleccion_ruleta_envuelve_los_marcadores(monkeypatch):
    """Los punteros de la ruleta deben dar la vuelta al pasar de 1.0.

    Con un marcador inicial de 0.99 y ``tam=4`` los punteros son
    0.99, 1.24, 1.49 y 1.74; tras aplicar módulo 1.0 quedan en
    0.99, 0.24, 0.49 y 0.74, que caen en los sectores
    [0.1, 0.3, 0.6, 1.0] -> individuos 3, 1, 2 y 3.
    """
    poblacion = crear_poblacion([1, 2, 3, 4])
    monkeypatch.setattr(agr.random, "random", lambda: 0.99)

    seleccionados = agr.seleccion_ruleta(poblacion, tam=4)

    indices = [poblacion.index(individuo) for individuo in seleccionados]
    assert indices == [3, 1, 2, 3]


def test_seleccion_torneo_respeta_el_parametro_k(monkeypatch):
    poblacion = crear_poblacion([1, 2, 3, 4])
    tamanos_usados = []

    def fake_choices(population, *, k):
        tamanos_usados.append(k)
        return list(population)[:k]

    monkeypatch.setattr(agr.random, "choices", fake_choices)

    agr.seleccion_torneo(poblacion, tam=3, k=2)

    assert tamanos_usados == [2, 2, 2]


# =============================================================================
# Mutación
# =============================================================================


def test_mutacion_devuelve_un_individuo():
    original = agr.Individuo([1.0, 2.0, 3.0, 4.0])

    mutado = agr.mutacion(original)

    assert isinstance(mutado, agr.Individuo)


def test_mutacion_conserva_la_longitud_de_los_genes():
    original = agr.Individuo([1.0, 2.0, 3.0, 4.0])

    mutado = agr.mutacion(original)

    assert len(mutado.genes) == len(original.genes)


def test_mutacion_no_modifica_el_individuo_original():
    original = agr.Individuo([1.0, 2.0, 3.0, 4.0])
    genes_antes = list(original.genes)

    agr.mutacion(original)

    assert original.genes == genes_antes


def test_mutacion_conserva_el_multiconjunto_de_genes():
    genes = [1.0, 2.0, 3.0, 4.0, 5.0]
    original = agr.Individuo(list(genes))

    mutado = agr.mutacion(original)

    assert Counter(mutado.genes) == Counter(genes)


def test_mutacion_intercambia_dos_posiciones():
    genes = [1.0, 2.0, 3.0, 4.0, 5.0]
    original = agr.Individuo(list(genes))

    mutado = agr.mutacion(original)

    posiciones_cambiadas = sum(
        1 for antes, despues in zip(genes, mutado.genes) if antes != despues
    )
    assert posiciones_cambiadas == 2


def test_mutacion_nunca_usa_indices_fuera_de_rango():
    genes = [1.0, 2.0, 3.0, 4.0]

    # Varias repeticiones para ejercitar el límite superior del índice.
    for _ in range(1000):
        original = agr.Individuo(list(genes))
        agr.mutacion(original)  # no debe lanzar IndexError


def test_mutacion_con_un_solo_gen_no_se_cuelga():
    """Con un único gen no existe otro índice que intercambiar.

    Se ejecuta en un subproceso para poder abortar si entra en bucle
    infinito sin bloquear la suite de tests.
    """
    codigo = (
        "import importlib.util;"
        f"spec = importlib.util.spec_from_file_location('agr', {str(MODULE_PATH)!r});"
        "mod = importlib.util.module_from_spec(spec);"
        "spec.loader.exec_module(mod);"
        "mod.mutacion(mod.Individuo([1.0]))"
    )
    try:
        completado = subprocess.run(
            [sys.executable, "-c", codigo],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("mutacion se cuelga con un individuo de un solo gen")
    assert completado.returncode == 0, completado.stderr
