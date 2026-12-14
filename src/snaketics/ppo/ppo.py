"""Entrenamiento con PPO de una arquitectura, como alternativa al genético real.

Lo usa scripts/run.py con --trainer ppo. Adaptado del antiguo scripts/train_rl.py.

    from snaketics.ppo import PPOSettings, entrenamiento_ppo
    resultado = entrenamiento_ppo("R" + "n" * 256, PPOSettings(total_steps=1_500_000))
    resultado.genes, resultado.fitness

- La política es exactamente la red que construye el evaluador
  (`_build_network`): sus 3 salidas son los logits de izquierda, recto y
  derecha. Al jugar con el evaluador o en el frontend se elige su argmax, así
  que los pesos entrenados tienen el mismo formato que los del genético.
- El crítico es una red aparte con las mismas capas ocultas y una salida.
  Solo se usa durante el entrenamiento.
- El backend no se modifica: `RLSnakeWrapper` adapta el reward para el RL.

Cada `eval_every` actualizaciones se evalúa la política con
`evaluate_population` (el mismo fitness que el genético) y se guarda una
instantánea. El resultado es la mejor instantánea.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import gymnasium
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from snaketics.evaluator import evaluate_population
from snaketics.evaluator.evaluator import _build_network, _decode_architecture, _flatten_observation
from snaketics.game import SnakeEnv

APPLE_POINTS = 1000
MAX_STEPS = 5000


class RLSnakeWrapper(gymnasium.Wrapper):
    """Adapta el reward de SnakeEnv al aprendizaje por refuerzo.

    1. Reward por paso: lo ganado en ese paso, no la puntuación acumulada
       que devuelve el backend.
    2. Coste del hambre: cada paso que la serpiente se mueve sin comer da
       −hunger_cost en lugar del +1 por moverse. Sin este coste, PPO aprende
       a dar vueltas sin comer, que con el fitness del backend sale gratis.
    3. Morir (chocar) resta `death_penalty`.
    4. Los límites de pasos (5000 en total, 100 sin comer) se tratan como
       truncated, no como una muerte.

    El reward se multiplica por `reward_scale` (con 1/1000, comer = 1).
    `info["score"]` sigue siendo la puntuación del backend.
    """

    def __init__(self, env: SnakeEnv, death_penalty: float, reward_scale: float, hunger_cost: float):
        super().__init__(env)
        self.death_penalty = death_penalty
        self.reward_scale = reward_scale
        self.hunger_cost = hunger_cost

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self._previous_score = info["score"]
        self._previous_steps = self.env.unwrapped.stepCount
        return observation, info

    def step(self, action):
        observation, _, terminated, truncated, info = self.env.step(action)
        game = self.env.unwrapped

        reward = info["score"] - self._previous_score
        # El backend solo cuenta el paso si la serpiente llegó a moverse
        moved = game.stepCount > self._previous_steps
        self._previous_score = info["score"]
        self._previous_steps = game.stepCount

        if self.hunger_cost and moved and reward < APPLE_POINTS:
            reward = -self.hunger_cost

        if terminated and game.apple is not None:
            if moved:
                # Se movió sin chocar y terminó: límite de pasos
                terminated, truncated = False, True
            else:
                reward -= self.death_penalty

        return observation, reward * self.reward_scale, terminated, truncated, info


@dataclass
class PPOSettings:
    total_steps: int = 1_500_000
    envs: int = 32
    rollout: int = 128
    epochs: int = 4
    minibatches: int = 4
    lr: float = 2.5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy: float = 0.01
    value_coef: float = 0.5
    death_penalty: float = 1000.0
    reward_scale: float = 1 / 1000
    hunger_cost: float = 10.0
    eval_every: int = 20
    eval_games: int = 5
    seed: int = 2026


@dataclass
class PPOResult:
    """Mejor instantánea. `fitness` y `genes` imitan al Individuo del genético
    real, para que DesignModule y run.py lo traten igual."""
    genes: np.ndarray
    fitness: float
    history: list[float]


def _initialize(network: nn.Sequential, output_gain: float) -> None:
    """Ortogonal, sesgos a 0 y ganancia pequeña en la salida de la política."""
    linears = [module for module in network if isinstance(module, nn.Linear)]
    for layer in linears:
        nn.init.orthogonal_(layer.weight, output_gain if layer is linears[-1] else np.sqrt(2))
        nn.init.zeros_(layer.bias)


def _policy_weights(actor: nn.Sequential) -> np.ndarray:
    """Pesos de la política en el formato del evaluador (orden de PyTorch)."""
    return nn.utils.parameters_to_vector(actor.parameters()).detach().cpu().numpy().astype(np.float32)


def entrenamiento_ppo(architecture: str, settings: PPOSettings, verbose: bool = False) -> PPOResult:
    """Entrena la arquitectura con PPO y devuelve su mejor instantánea."""
    s = settings
    torch.manual_seed(s.seed)
    seed_rng = np.random.default_rng(s.seed)

    def new_game_seed() -> int:
        return int(seed_rng.integers(0, 2**31))

    connections = _decode_architecture(architecture)
    actor, _ = _build_network(connections)
    critic, _ = _build_network(connections[:-1] + [(connections[-1][0], 1, connections[-1][2])])
    _initialize(actor, output_gain=0.01)
    _initialize(critic, output_gain=1.0)
    parameters = [*actor.parameters(), *critic.parameters()]
    optimizer = torch.optim.Adam(parameters, lr=s.lr, eps=1e-5)

    games = [RLSnakeWrapper(SnakeEnv(), s.death_penalty, s.reward_scale, s.hunger_cost) for _ in range(s.envs)]
    observations = np.stack([_flatten_observation(game.reset(seed=new_game_seed())[0]) for game in games])

    steps_per_update = s.envs * s.rollout
    updates = max(1, s.total_steps // steps_per_update)
    minibatch_size = max(1, steps_per_update // s.minibatches)
    shape = (s.rollout, s.envs)
    buffer_observations = np.zeros(shape + (observations.shape[1],), dtype=np.float32)
    buffer_actions = np.zeros(shape, dtype=np.int64)
    buffer_log_probs = np.zeros(shape, dtype=np.float32)
    buffer_rewards = np.zeros(shape, dtype=np.float32)
    buffer_dones = np.zeros(shape, dtype=np.float32)
    buffer_values = np.zeros(shape, dtype=np.float32)

    best_weights, best_fitness, history = None, -np.inf, []
    start = time.perf_counter()

    for update in range(1, updates + 1):
        for group in optimizer.param_groups:           # decae linealmente hasta 0
            group["lr"] = s.lr * (1 - (update - 1) / updates)

        # --- Recoger experiencia -----------------------------------------
        for t in range(s.rollout):
            with torch.no_grad():
                inputs = torch.from_numpy(observations)
                distribution = Categorical(logits=actor(inputs))
                actions = distribution.sample()
                buffer_log_probs[t] = distribution.log_prob(actions).numpy()
                buffer_values[t] = critic(inputs).squeeze(-1).numpy()
            buffer_observations[t] = observations
            buffer_actions[t] = actions.numpy()

            truncated_games, truncated_observations = [], []
            for i, (game, action) in enumerate(zip(games, actions.tolist())):
                observation, reward, terminated, truncated, _ = game.step(action)
                buffer_rewards[t, i] = reward
                buffer_dones[t, i] = float(terminated or truncated)
                if truncated:
                    # Truncar no es morir: se suma el valor del estado donde se cortó
                    truncated_games.append(i)
                    truncated_observations.append(_flatten_observation(observation))
                if terminated or truncated:
                    observation, _ = game.reset(seed=new_game_seed())
                observations[i] = _flatten_observation(observation)

            if truncated_games:
                with torch.no_grad():
                    final_values = critic(torch.from_numpy(np.stack(truncated_observations))).squeeze(-1).numpy()
                buffer_rewards[t, truncated_games] += s.gamma * final_values

        # --- Ventajas con GAE --------------------------------------------
        with torch.no_grad():
            next_values = critic(torch.from_numpy(observations)).squeeze(-1).numpy()
        advantages = np.zeros(shape, dtype=np.float32)
        last_advantage = np.zeros(s.envs, dtype=np.float32)
        for t in reversed(range(s.rollout)):
            following_values = next_values if t == s.rollout - 1 else buffer_values[t + 1]
            not_done = 1.0 - buffer_dones[t]
            delta = buffer_rewards[t] + s.gamma * following_values * not_done - buffer_values[t]
            last_advantage = delta + s.gamma * s.gae_lambda * not_done * last_advantage
            advantages[t] = last_advantage
        returns = advantages + buffer_values

        # --- Actualizar política y crítico -------------------------------
        batch_observations = torch.from_numpy(buffer_observations.reshape(steps_per_update, -1))
        batch_actions = torch.from_numpy(buffer_actions.reshape(-1))
        batch_log_probs = torch.from_numpy(buffer_log_probs.reshape(-1))
        batch_advantages = torch.from_numpy(advantages.reshape(-1))
        batch_returns = torch.from_numpy(returns.reshape(-1))
        for _ in range(s.epochs):
            for indices in torch.randperm(steps_per_update).split(minibatch_size):
                distribution = Categorical(logits=actor(batch_observations[indices]))
                ratio = (distribution.log_prob(batch_actions[indices]) - batch_log_probs[indices]).exp()
                adv = batch_advantages[indices]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8) if len(adv) > 1 else adv
                policy_loss = -torch.min(ratio * adv, ratio.clamp(1 - s.clip, 1 + s.clip) * adv).mean()
                values = critic(batch_observations[indices]).squeeze(-1)
                value_loss = 0.5 * (values - batch_returns[indices]).pow(2).mean()
                loss = policy_loss + s.value_coef * value_loss - s.entropy * distribution.entropy().mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(parameters, 0.5)
                optimizer.step()

        # --- Evaluar con el fitness del proyecto -------------------------
        if update % s.eval_every == 0 or update == updates:
            weights = _policy_weights(actor)
            fitness = float(evaluate_population(architecture, weights[None], games=s.eval_games,
                                                seed=s.seed, workers=1)[0])
            history.append(fitness)
            if fitness > best_fitness:
                best_weights, best_fitness = weights, fitness
            if verbose:
                print(f"      PPO {update * steps_per_update:>9} pasos | score {fitness:8.1f} | "
                      f"mejor {best_fitness:8.1f} | {time.perf_counter() - start:4.0f} s", flush=True)

    return PPOResult(best_weights, best_fitness, history)
