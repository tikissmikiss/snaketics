"""Ejecución de tareas en un pool de procesos persistente.

El pool se crea la primera vez que se necesita y se reutiliza en las
llamadas siguientes, para no pagar en cada generación el arranque de los
procesos (cargar Python y PyTorch). Este módulo no sabe nada de Snake ni
de redes: solo ejecuta funciones con sus argumentos y devuelve los
resultados en orden.
"""
from __future__ import annotations

import atexit
import multiprocessing
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Any

import torch

# Pool de procesos persistente y su número de procesos
_pool: ProcessPoolExecutor | None = None
_pool_workers = 0


def run_tasks(function: Callable[..., Any], tasks: list[tuple], workers: int) -> list:
    """Ejecuta `function(*args)` para cada tupla de `tasks` en el pool.

    Si el pool no existe, o tiene un número de procesos distinto de
    `workers`, se crea uno nuevo; si no, se reutiliza el actual.

    Args:
        function: función a ejecutar. Debe estar definida a nivel de módulo
            (no una lambda ni una función anidada), porque se envía a los
            procesos por su nombre.
        tasks: argumentos de cada tarea, como tuplas.
        workers: número de procesos del pool.

    Returns:
        Lista con el resultado de cada tarea, en el mismo orden que `tasks`.

    Raises:
        BrokenProcessPool: si un proceso del pool ha muerto. El pool se
            descarta y la siguiente llamada crea uno nuevo.
    """
    pool = _get_pool(workers)
    futures = [pool.submit(function, *args) for args in tasks]
    try:
        return [future.result() for future in futures]
    except BrokenProcessPool:
        # Un pool con un proceso muerto ya no sirve: se descarta
        shutdown()
        raise


def shutdown() -> None:
    """Cierra el pool de procesos, si está abierto.

    No es obligatorio llamarla: el pool se cierra solo al terminar el
    programa. Sirve para liberar los procesos antes. La siguiente llamada
    a `run_tasks` vuelve a crear el pool.
    """
    global _pool, _pool_workers
    if _pool is not None:
        _pool.shutdown()
        _pool = None
        _pool_workers = 0


# El pool se cierra al terminar el programa
atexit.register(shutdown)


def _get_pool(workers: int) -> ProcessPoolExecutor:
    """Devuelve el pool persistente con `workers` procesos, creándolo si
    aún no existe o si el actual tiene otro número de procesos."""
    global _pool, _pool_workers
    if _pool is None or _pool_workers != workers:
        shutdown()
        _pool = ProcessPoolExecutor(
            max_workers=workers,
            # 'spawn' en todos los sistemas: mismo comportamiento en Windows
            # y Linux, y seguro si se pasa a ejecutar las redes en la GPU
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
        )
        _pool_workers = workers
    return _pool


def _init_worker() -> None:
    """Prepara cada proceso del pool al arrancar.

    Cada proceso usa un solo hilo de PyTorch: el paralelismo lo dan los
    procesos, y si cada uno abriera varios hilos competirían por las CPUs.
    """
    torch.set_num_threads(1)
