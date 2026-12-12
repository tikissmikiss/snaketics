"""Entrena con PPO una red de snaketics y guarda sus pesos para verla en el visor.

Experimento fuera del alcance del proyecto: comprueba si las mismas redes que
evalúa el evaluador (misma cadena de arquitectura, mismos pesos, misma forma
de elegir la acción) aprenden a jugar por aprendizaje por refuerzo.

- La red de la política es exactamente la que construye el evaluador
  (`_build_network`): sus 3 salidas son los logits de izquierda, recto y
  derecha. Al jugar con el evaluador o en el visor se elige su argmax.
- El crítico (estimador del valor) es una red aparte con las mismas capas
  ocultas y una sola salida. Solo se usa durante el entrenamiento.
- El backend no se modifica: `RLSnakeWrapper` corrige lo necesario para el RL.

Cada cierto número de actualizaciones se evalúa la política con
`evaluate_population` (el fitness del proyecto) y se guarda una instantánea
de sus pesos. El fichero .npy resultante es una "población" de instantáneas
que el visor puede reproducir:

    python scripts/train_rl.py
    python scripts/watch_networks.py --architecture <la misma> --population rl_snapshots.npy --top 5

Uso:
    python scripts/train_rl.py --architecture RnnnnTnnnn --total-steps 5000000
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import gymnasium
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from snaketics.evaluator import evaluate_population
from snaketics.evaluator.evaluator import _build_network, _decode_architecture, _flatten_observation
from snaketics.game import SnakeEnv

# Bonus por llenar el tablero: el que da el backend y el de la especificación
BACKEND_WIN_BONUS = 10_000
SPEC_WIN_BONUS = 100_000


class RLSnakeWrapper(gymnasium.Wrapper):
    """Adapta SnakeEnv al aprendizaje por refuerzo sin modificar el backend.

    Correcciones respecto al backend:
      1. Reward por paso: lo ganado en ese paso (1 por moverse, 1000 por
         comer...), no la puntuación acumulada que devuelve el backend.
      2. Límites como truncated: el límite de 5000 pasos termina la partida
         con truncated=True y terminated=False, para que el RL no lo trate
         como una muerte. El de 100 pasos sin comer también, salvo que
         `penalize_hunger` sea True: entonces cuenta como una muerte (para
         que dar vueltas sin comer no salga gratis).
      3. Bonus de victoria de la especificación: +100 000 en lugar de +10 000.
      4. Penalización por morir: se resta `death_penalty` al chocar.
      5. Coste del hambre (opcional): si `hunger_cost` > 0, cada paso que la
         serpiente se mueve sin comer da −hunger_cost en lugar del +1 por
         moverse. Dar vueltas cuesta así en cada paso, no solo al final.

    El reward se multiplica por `reward_scale` para que sus valores sean
    manejables por la red (con 1/1000: comer = 1, moverse = 0,001).
    `info["score"]` sigue siendo la puntuación del backend, sin cambios.
    """

    def __init__(self, env: SnakeEnv, death_penalty: float, reward_scale: float, penalize_hunger: bool = False,
                 hunger_cost: float = 0.0, hunger_terminal: bool = False):
        super().__init__(env)
        self.death_penalty = death_penalty
        self.reward_scale = reward_scale
        self.penalize_hunger = penalize_hunger
        self.hunger_cost = hunger_cost
        # Los 100 pasos sin comer terminan la partida (sin sumar valor futuro)
        # pero sin la penalización de muerte
        self.hunger_terminal = hunger_terminal

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self._previous_score = info["score"]
        self._previous_steps = self.env.unwrapped.stepCount
        return observation, info

    def step(self, action):
        observation, _, terminated, truncated, info = self.env.step(action)
        game = self.env.unwrapped

        # 1. Lo ganado en este paso
        reward = info["score"] - self._previous_score
        # El backend solo cuenta el paso si la serpiente llegó a moverse
        # (al chocar devuelve antes de contarlo)
        moved = game.stepCount > self._previous_steps
        self._previous_score = info["score"]
        self._previous_steps = game.stepCount

        # 5. Moverse sin comer cuesta en lugar de sumar (comer da +1000 o más)
        if self.hunger_cost and moved and reward < 1000:
            reward = -self.hunger_cost

        if terminated:
            if game.apple is None:
                # 3. Tablero completo
                reward += SPEC_WIN_BONUS - BACKEND_WIN_BONUS
            elif moved:
                # 2. Se movió sin chocar y aun así terminó: límite de pasos.
                # El backend comprueba antes el de 5000 pasos que el de
                # pasos sin comer.
                hungry = game.stepCount < 5000 and game.stepFromApple >= game.width * game.height
                if hungry and self.penalize_hunger:
                    reward -= self.death_penalty
                elif hungry and self.hunger_terminal:
                    pass  # final de partida, sin penalización
                else:
                    terminated, truncated = False, True
            else:
                # 4. Choque contra la pared o contra sí misma
                reward -= self.death_penalty

        return observation, reward * self.reward_scale, terminated, truncated, info


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--architecture", default="R" + "n" * 256 + "R" + "n" * 128,
                        help="capas ocultas, mismo formato que el evaluador")
    parser.add_argument("--total-steps", type=int, default=3_000_000, help="pasos de juego en total")
    parser.add_argument("--envs", type=int, default=32, help="partidas simultáneas")
    parser.add_argument("--rollout", type=int, default=128, help="pasos por partida en cada actualización")
    parser.add_argument("--epochs", type=int, default=4, help="pasadas sobre cada lote de experiencia")
    parser.add_argument("--minibatches", type=int, default=4, help="minilotes por pasada")
    parser.add_argument("--lr", type=float, default=2.5e-4, help="tasa de aprendizaje inicial (decae a 0)")
    parser.add_argument("--gamma", type=float, default=0.99, help="factor de descuento")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="lambda de GAE")
    parser.add_argument("--clip", type=float, default=0.2, help="recorte de PPO")
    parser.add_argument("--entropy", type=float, default=0.01, help="peso de la entropía")
    parser.add_argument("--value-coef", type=float, default=0.5, help="peso de la pérdida del crítico")
    parser.add_argument("--death-penalty", type=float, default=1000, help="puntos que se restan al chocar")
    parser.add_argument("--reward-scale", type=float, default=1 / 1000, help="factor que escala el reward")
    parser.add_argument("--penalize-hunger", action=argparse.BooleanOptionalAction, default=False,
                        help="los 100 pasos sin comer cuentan como una muerte (con su penalización)")
    parser.add_argument("--hunger-cost", type=float, default=0.0,
                        help="puntos que cuesta cada paso sin comer, en lugar del +1 por moverse (0 = sin coste)")
    parser.add_argument("--hunger-terminal", action=argparse.BooleanOptionalAction, default=False,
                        help="los 100 pasos sin comer terminan la partida sin penalización (no truncated)")
    parser.add_argument("--eval-every", type=int, default=20, help="actualizaciones entre evaluaciones")
    parser.add_argument("--eval-games", type=int, default=5, help="partidas de cada evaluación")
    parser.add_argument("--seed", type=int, default=2026, help="semilla del entrenamiento y de la evaluación")
    parser.add_argument("--output", type=Path, default=Path("rl_snapshots.npy"),
                        help="fichero .npy con las instantáneas de pesos (una por fila)")
    return parser.parse_args(argv)


def initialize(network: nn.Sequential, output_gain: float) -> None:
    """Inicialización habitual en PPO: ortogonal, sesgos a 0 y una ganancia
    pequeña en la salida de la política para empezar casi uniforme."""
    linears = [module for module in network if isinstance(module, nn.Linear)]
    for layer in linears:
        gain = output_gain if layer is linears[-1] else np.sqrt(2)
        nn.init.orthogonal_(layer.weight, gain)
        nn.init.zeros_(layer.bias)


def policy_weights(actor: nn.Sequential) -> np.ndarray:
    """Pesos de la política como una fila del formato del evaluador
    (orden de PyTorch: capa a capa, weight y luego bias)."""
    return nn.utils.parameters_to_vector(actor.parameters()).detach().cpu().numpy().astype(np.float32)


def train_ppo(arguments: argparse.Namespace, verbose: bool = True,
              history: list[dict] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Entrena con PPO la arquitectura `arguments.architecture`.

    Cada `eval_every` actualizaciones evalúa la política con el evaluador
    (`eval_games` partidas, semilla `seed`) y guarda una instantánea. Si
    `arguments.output` no es None, las instantáneas se van guardando en ese
    fichero .npy.

    Returns:
        Tupla (instantáneas, fitness): matriz (instantáneas, parámetros) con
        los pesos de la política y el fitness del evaluador de cada una.
    """
    torch.manual_seed(arguments.seed)
    seed_rng = np.random.default_rng(arguments.seed)

    def new_game_seed() -> int:
        return int(seed_rng.integers(0, 2**31))

    # Política: la red del evaluador. Crítico: mismas capas ocultas, 1 salida.
    connections = _decode_architecture(arguments.architecture)
    actor, parameter_count = _build_network(connections)
    last_inputs = connections[-1][0]
    critic, _ = _build_network(connections[:-1] + [(last_inputs, 1, connections[-1][2])])
    initialize(actor, output_gain=0.01)
    initialize(critic, output_gain=1.0)
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=arguments.lr, eps=1e-5)

    games = [RLSnakeWrapper(SnakeEnv(), arguments.death_penalty, arguments.reward_scale, arguments.penalize_hunger,
                            arguments.hunger_cost, arguments.hunger_terminal)
             for _ in range(arguments.envs)]
    observations = np.stack([_flatten_observation(game.reset(seed=new_game_seed())[0]) for game in games])

    steps_per_update = arguments.envs * arguments.rollout
    updates = arguments.total_steps // steps_per_update
    minibatch_size = steps_per_update // arguments.minibatches
    shape = (arguments.rollout, arguments.envs)
    buffer_observations = np.zeros(shape + (observations.shape[1],), dtype=np.float32)
    buffer_actions = np.zeros(shape, dtype=np.int64)
    buffer_log_probs = np.zeros(shape, dtype=np.float32)
    buffer_rewards = np.zeros(shape, dtype=np.float32)
    buffer_dones = np.zeros(shape, dtype=np.float32)
    buffer_values = np.zeros(shape, dtype=np.float32)

    finished_scores: list[int] = []
    finished_lengths: list[int] = []
    finished_hungry: list[bool] = []
    lengths = np.zeros(arguments.envs, dtype=np.int64)
    snapshots: list[np.ndarray] = []
    snapshot_fitness: list[float] = []
    start = time.perf_counter()

    if verbose:
        print(f"Arquitectura {arguments.architecture[:40]}{'...' if len(arguments.architecture) > 40 else ''} "
              f"({parameter_count} parámetros), {updates} actualizaciones de {steps_per_update} pasos")
        print("actualización,pasos,segundos,score_medio_entrenando,pasos_medios,fitness_evaluador")

    for update in range(1, updates + 1):
        # La tasa de aprendizaje decae linealmente hasta 0
        for group in optimizer.param_groups:
            group["lr"] = arguments.lr * (1 - (update - 1) / updates)

        # --- Recoger experiencia ---------------------------------------------
        for t in range(arguments.rollout):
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
                observation, reward, terminated, truncated, info = game.step(action)
                lengths[i] += 1
                buffer_rewards[t, i] = reward
                buffer_dones[t, i] = float(terminated or truncated)
                if truncated:
                    # Truncar no es morir: se suma el valor estimado del estado
                    # en el que se cortó la partida
                    truncated_games.append(i)
                    truncated_observations.append(_flatten_observation(observation))
                if terminated or truncated:
                    finished_scores.append(info["score"])
                    finished_lengths.append(int(lengths[i]))
                    finished_hungry.append(game.unwrapped.stepFromApple >= game.unwrapped.width * game.unwrapped.height)
                    lengths[i] = 0
                    observation, _ = game.reset(seed=new_game_seed())
                observations[i] = _flatten_observation(observation)

            if truncated_games:
                with torch.no_grad():
                    final_values = critic(torch.from_numpy(np.stack(truncated_observations))).squeeze(-1).numpy()
                buffer_rewards[t, truncated_games] += arguments.gamma * final_values

        # --- Ventajas con GAE ----------------------------------------------
        with torch.no_grad():
            next_values = critic(torch.from_numpy(observations)).squeeze(-1).numpy()
        advantages = np.zeros(shape, dtype=np.float32)
        last_advantage = np.zeros(arguments.envs, dtype=np.float32)
        for t in reversed(range(arguments.rollout)):
            following_values = next_values if t == arguments.rollout - 1 else buffer_values[t + 1]
            not_done = 1.0 - buffer_dones[t]
            delta = buffer_rewards[t] + arguments.gamma * following_values * not_done - buffer_values[t]
            last_advantage = delta + arguments.gamma * arguments.gae_lambda * not_done * last_advantage
            advantages[t] = last_advantage
        returns = advantages + buffer_values

        # --- Actualizar la política y el crítico -----------------------------
        batch_observations = torch.from_numpy(buffer_observations.reshape(steps_per_update, -1))
        batch_actions = torch.from_numpy(buffer_actions.reshape(-1))
        batch_log_probs = torch.from_numpy(buffer_log_probs.reshape(-1))
        batch_advantages = torch.from_numpy(advantages.reshape(-1))
        batch_returns = torch.from_numpy(returns.reshape(-1))
        for _ in range(arguments.epochs):
            for indices in torch.randperm(steps_per_update).split(minibatch_size):
                distribution = Categorical(logits=actor(batch_observations[indices]))
                new_log_probs = distribution.log_prob(batch_actions[indices])
                ratio = (new_log_probs - batch_log_probs[indices]).exp()
                minibatch_advantages = batch_advantages[indices]
                minibatch_advantages = (minibatch_advantages - minibatch_advantages.mean()) / (
                    minibatch_advantages.std() + 1e-8)
                policy_loss = -torch.min(
                    ratio * minibatch_advantages,
                    ratio.clamp(1 - arguments.clip, 1 + arguments.clip) * minibatch_advantages,
                ).mean()
                values = critic(batch_observations[indices]).squeeze(-1)
                value_loss = 0.5 * (values - batch_returns[indices]).pow(2).mean()
                loss = policy_loss + arguments.value_coef * value_loss - arguments.entropy * distribution.entropy().mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], 0.5)
                optimizer.step()

        # --- Evaluar con el evaluador del proyecto y guardar instantánea ----
        if update % arguments.eval_every == 0 or update == updates:
            weights = policy_weights(actor)
            fitness = evaluate_population(arguments.architecture, weights[None], games=arguments.eval_games,
                                          seed=arguments.seed, workers=1)[0]
            snapshots.append(weights)
            snapshot_fitness.append(fitness)
            if history is not None:
                # Cómo juega la política al entrenar (eligiendo al azar), en
                # las últimas 200 partidas, y cuánto duda (entropía)
                with torch.no_grad():
                    entropy = Categorical(logits=actor(batch_observations)).entropy().mean().item()
                history.append({
                    "steps": update * steps_per_update,
                    "fitness": float(fitness),
                    "train_apples": float(np.mean(np.array(finished_scores[-200:] or [0]) // 1000)),
                    "train_length": float(np.mean(finished_lengths[-200:] or [0])),
                    "train_hungry": float(np.mean(finished_hungry[-200:] or [0])),
                    "entropy": entropy,
                })
            if arguments.output is not None:
                np.save(arguments.output, np.stack(snapshots))
            if verbose:
                recent_scores = finished_scores[-200:] or [0]
                recent_lengths = finished_lengths[-200:] or [0]
                print(f"{update},{update * steps_per_update},{time.perf_counter() - start:.0f},"
                      f"{np.mean(recent_scores):.0f},{np.mean(recent_lengths):.0f},{fitness:.1f}", flush=True)

    return np.stack(snapshots), np.array(snapshot_fitness)


def main() -> None:
    arguments = parse_arguments()
    _, fitness = train_ppo(arguments)
    print(f"Mejor fitness del evaluador: {fitness.max():.1f}")
    print(f"{len(fitness)} instantáneas guardadas en {arguments.output.resolve()}")


if __name__ == "__main__":
    main()
