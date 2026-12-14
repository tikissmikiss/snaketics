import os
from concurrent.futures.process import BrokenProcessPool

import pytest
import torch

import snaketics.evaluator as evaluator_package
from snaketics.evaluator import parallel


# Arrancar un pool cuesta varios segundos, así que los tests comparten el
# pool de 2 procesos siempre que pueden, y solo se cierra al final.
WORKERS = 2


@pytest.fixture(scope="module", autouse=True)
def close_pool_at_end():
    yield
    parallel.shutdown()


def test_shutdown_is_public():
    assert evaluator_package.shutdown is parallel.shutdown


def test_run_tasks_returns_results_in_task_order():
    tasks = [(base, 2) for base in range(10)]
    assert parallel.run_tasks(pow, tasks, workers=WORKERS) == [base**2 for base in range(10)]


def test_run_tasks_with_no_tasks():
    assert parallel.run_tasks(pow, [], workers=WORKERS) == []


def test_workers_use_a_single_torch_thread():
    threads = parallel.run_tasks(torch.get_num_threads, [()] * 4, workers=WORKERS)
    assert threads == [1, 1, 1, 1]


def test_pool_is_reused_between_calls():
    parallel.run_tasks(pow, [(2, 3)], workers=WORKERS)
    first_pool = parallel._pool
    parallel.run_tasks(pow, [(2, 3)], workers=WORKERS)
    assert first_pool is not None
    assert parallel._pool is first_pool


def test_pool_is_recreated_with_different_workers():
    parallel.run_tasks(pow, [(2, 3)], workers=WORKERS)
    first_pool = parallel._pool
    parallel.run_tasks(pow, [(2, 3)], workers=WORKERS + 1)
    assert parallel._pool is not first_pool
    assert parallel._pool_workers == WORKERS + 1


def test_shutdown_closes_pool_and_next_call_recreates_it():
    parallel.run_tasks(pow, [(2, 3)], workers=WORKERS)
    parallel.shutdown()
    assert parallel._pool is None
    # Cerrar dos veces no falla
    parallel.shutdown()

    assert parallel.run_tasks(pow, [(2, 3)], workers=WORKERS) == [8]
    assert parallel._pool is not None


def test_broken_pool_is_discarded():
    # Una tarea que mata su proceso rompe el pool
    with pytest.raises(BrokenProcessPool):
        parallel.run_tasks(os._exit, [(1,)], workers=WORKERS)
    assert parallel._pool is None
    # La siguiente llamada crea un pool nuevo y funciona
    assert parallel.run_tasks(pow, [(2, 3)], workers=WORKERS) == [8]
