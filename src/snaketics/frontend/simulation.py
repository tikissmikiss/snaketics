from __future__ import annotations
from collections.abc import Sequence
from typing import NamedTuple
import numpy as np
import torch

from snaketics.evaluator.evaluator import (
    DEVICE,
    _build_network,
    _choose_actions,
    _decode_architecture,
    _flatten_observation,
    _run_networks,
    _weights_to_parameters,
)
from snaketics.game import SnakeEnv
from .backend_data import Individual

MAX_INDIVIDUALS = 10

class Snapshot(NamedTuple):
    body: list[tuple[int, int]]
    direction: tuple[int, int]
    apple: tuple[int, int] | None
    alive: bool
    score: int = 0


class Run:
    def __init__(self, individual: Individual, game_seed: int, network):
        self.individual = individual
        self._network = network
        self._parameters = _weights_to_parameters(network, individual.weights[None])
        self._tie_rng = np.random.default_rng([game_seed, 1])  # sorteos de desempate, como el evaluador
        self.game = SnakeEnv()
        self._observation, info = self.game.reset(seed=game_seed)
        self.score = info["score"]
        self.alive = True
        self.previous = self.snapshot()

    def snapshot(self) -> Snapshot:
        apple = None if self.game.apple is None else tuple(map(int, self.game.apple))
        body = [(int(x), int(y)) for x, y in self.game.body]
        return Snapshot(body, (int(self.game.dx), int(self.game.dy)), apple, self.alive, int(self.score))

    def step(self) -> None:
        self.previous = self.snapshot()
        if not self.alive:
            return
        inputs = torch.as_tensor(_flatten_observation(self._observation)[None], device=DEVICE)
        with torch.inference_mode():
            outputs = _run_networks(self._network, self._parameters, inputs)
        action = int(_choose_actions(outputs, coin=self._tie_rng.random() < 0.5)[0])
        self._observation, _, terminated, truncated, info = self.game.step(action)
        self.score = info["score"]
        self.alive = not (terminated or truncated)


class Simulation:
    def __init__(self, individuals: Sequence[Individual], game_seed: int):
        if len(individuals) > MAX_INDIVIDUALS:
            raise ValueError(f"Como mucho {MAX_INDIVIDUALS} individuos a la vez, llegan {len(individuals)}")
        networks = {}
        self.runs = []
        for individual in individuals:
            if individual.architecture not in networks:
                networks[individual.architecture], _ = _build_network(_decode_architecture(individual.architecture))
            self.runs.append(Run(individual, game_seed, networks[individual.architecture]))
        self.steps = 0
        self.history: list[list[Snapshot]] = [[run.snapshot() for run in self.runs]]

    @property
    def finished(self) -> bool:
        return not any(run.alive for run in self.runs)

    @property
    def last_frame(self) -> int:
        return len(self.history) - 1

    def step(self) -> None:
        for run in self.runs:
            run.step()
        self.steps += 1
        self.history.append([run.snapshot() for run in self.runs])

    def frame(self, t: int) -> int:
        t = max(0, t)
        while t > self.last_frame and not self.finished:
            self.step()
        return min(t, self.last_frame)
