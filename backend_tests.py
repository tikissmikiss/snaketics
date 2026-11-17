from collections import deque

import numpy as np
from gymnasium import spaces
from gymnasium.utils.env_checker import check_env

from backend import SnakeEnv

results = []


def check(name, condition):
    condition = bool(condition)
    results.append(condition)
    print(f"{'PASS' if condition else 'FAIL'}  {name}")


# ---------------------------------------------------------------- constructor
env = SnakeEnv(width=10, height=10)
check("observation_space is a Box", isinstance(env.observation_space, spaces.Box))
check("observation shape is (height, width)", env.observation_space.shape == (10, 10))
check("observation dtype is int8", env.observation_space.dtype == np.dtype(np.int8))
check("action_space is Discrete(3)", isinstance(env.action_space, spaces.Discrete) and env.action_space.n == 3)

# ---------------------------------------------------------------------- reset
obs, info = env.reset(seed=42)
apple_after_reset = env.apple
check("reset returns obs in observation_space", env.observation_space.contains(obs))
check("info contains score 0", info == {"score": 0})
check("initial head is (5, 5)", env.head == (5, 5))
check("initial body is [head, tail]", list(env.body) == [(5, 5), (5, 4)])
check("initial direction is (0, 1)", (int(env.dx), int(env.dy)) == (0, 1))
check("freeSpaces has width*height - 3 cells", len(env.freeSpaces) == 10 * 10 - 3)
check("apple is not on the body", env.apple not in env.body)
check("apple is not in freeSpaces", env.apple not in env.freeSpaces)
check("head marker in observation", obs[env.head[1]][env.head[0]] == 2)
check("tail marker in observation", obs[env.body[1][1]][env.body[1][0]] == 1)
check("apple marker in observation", obs[env.apple[1]][env.apple[0]] == 3)
check("exactly one head marker", np.count_nonzero(obs == 2) == 1)
check("exactly one apple marker", np.count_nonzero(obs == 3) == 1)
check("body markers match body length", np.count_nonzero(obs == 1) == len(env.body) - 1)

# ------------------------------------------------------------ seeded reusability
a = SnakeEnv(10, 10)
b = SnakeEnv(10, 10)
obs_a, _ = a.reset(seed=7)
obs_b, _ = b.reset(seed=7)
check("same seed gives same apple", a.apple == b.apple)
check("same seed gives same observation", np.array_equal(obs_a, obs_b))

# ----------------------------------------------------------- straight step (1)
env = SnakeEnv(10, 10)
env.reset(seed=42)
result = env.step(1)
check("step returns a 5-tuple", isinstance(result, tuple) and len(result) == 5)
obs, reward, terminated, truncated, info = result
check("step observation in space", env.observation_space.contains(obs))
check("straight moves head to (5, 6)", env.head == (5, 6))
check("straight keeps direction", (int(env.dx), int(env.dy)) == (0, 1))
check("normal reward is 1.0", reward == 1.0)
check("normal step is not terminated", terminated is False)
check("normal step is not truncated", truncated is False)
check("info score increments", info == {"score": 1})
check("body length stays 2", len(env.body) == 2)
check("body follows the head", list(env.body) == [(5, 6), (5, 5)])
check("freeSpaces size is unchanged", len(env.freeSpaces) == 97)
check("old tail cell is free again", (5, 4) in env.freeSpaces)
check("new head cell is occupied", (5, 6) not in env.freeSpaces)
check("apple did not move", env.apple == apple_after_reset)
check("observation shows the new head", obs[6][5] == 2)
check("observation shows the old head as body", obs[5][5] == 1)

# ------------------------------------------------------------- turn left (0)
env = SnakeEnv(10, 10)
env.reset(seed=42)
env.step(0)
check("left turns from (0, 1) to (1, 0)", (int(env.dx), int(env.dy)) == (1, 0))
check("left moves head to (6, 5)", env.head == (6, 5))

# ------------------------------------------------------------ turn right (2)
env = SnakeEnv(10, 10)
env.reset(seed=42)
env.step(2)
check("right turns from (0, 1) to (-1, 0)", (int(env.dx), int(env.dy)) == (-1, 0))
check("right moves head to (4, 5)", env.head == (4, 5))

# --------------------------------------------------------------- eating apple
env = SnakeEnv(10, 10)
env.reset(seed=42)
eaten_cell = (env.head[0], env.head[1] + 1)
env.freeSpaces.append(env.apple)          # put the old apple back
env.apple = eaten_cell                    # force the next cell to be the apple
if eaten_cell in env.freeSpaces:
    env.freeSpaces.remove(eaten_cell)
obs, reward, terminated, truncated, info = env.step(1)
check("eating gives reward 50", reward == 50.0)
check("eating adds 50 to score", info == {"score": 50})
check("eating grows the snake", len(env.body) == 3)
check("head is the eaten cell", env.head == eaten_cell)
check("a new apple is spawned", env.apple != eaten_cell)
check("new apple is on a valid cell", env.apple not in env.body and env.apple not in env.freeSpaces)
check("freeSpaces matches remaining cells", len(env.freeSpaces) == 100 - len(env.body) - 1)
check("new apple appears in observation", obs[env.apple[1]][env.apple[0]] == 3)

# ------------------------------------------------------------------ wall death
env = SnakeEnv(width=4, height=4)
env.reset(seed=1)
obs_before, _, reached_wall, _, _ = env.step(1)   # head -> (2, 3), still inside
check("first step on small board survives", reached_wall is False)
obs_after, reward, terminated, truncated, info = env.step(1)  # head -> (2, 4), outside
check("wall terminates the episode", terminated is True)
check("wall gives reward -10", reward == -10.0)
check("wall does not truncate", truncated is False)
check("observation is unchanged on death", np.array_equal(obs_before, obs_after))
check("head is unchanged on death", env.head == (2, 3))

# ------------------------------------------------------------- self collision
env = SnakeEnv(10, 10)
env.reset(seed=0)
env.body = deque([(5, 5), (4, 5), (4, 6), (5, 6), (6, 6), (6, 5), (7, 5)])
env.head = env.body[0]
env.dx, env.dy = 1, 0                     # facing east; next cell (6, 5) is the body
env.apple = (0, 0)
env.freeSpaces = [
    (x, y)
    for x in range(10)
    for y in range(10)
    if (x, y) not in env.body and (x, y) != env.apple
]
obs, reward, terminated, truncated, info = env.step(1)
check("self collision terminates", terminated is True)
check("self collision gives reward -10", reward == -10.0)
check("head is unchanged on self collision", env.head == (5, 5))
check("body is unchanged on self collision", len(env.body) == 7)

# ------------------------------------------------------------- board is full
env = SnakeEnv(10, 10)
env.reset(seed=0)
apple_cell = (0, 0)
head = (0, 1)                              # moving up into the last apple
env.body = deque(
    [head]
    + [
        (x, y)
        for x in range(10)
        for y in range(10)
        if (x, y) not in (head, apple_cell)
    ]
)
env.head = head
env.dx, env.dy = 0, -1
env.apple = apple_cell
env.freeSpaces = []
obs, reward, terminated, truncated, info = env.step(1)
check("full board terminates", terminated is True)
check("full board does not truncate", truncated is False)
check("full board gives the win reward", reward == 500.0)
check("full board score is the apple score", info == {"score": 50})
check("snake fills the board", len(env.body) == 10 * 10)
check("head reached the last cell", env.head == apple_cell)
check("apple is cleared on a full board", env.apple is None)
check("freeSpaces stays empty", env.freeSpaces == [])
check("final observation in space", env.observation_space.contains(obs))
check("final observation has no empty cells", np.count_nonzero(obs == 0) == 0)
check("final observation shows the head", obs[apple_cell[1]][apple_cell[0]] == 2)
check("final observation has one head marker", np.count_nonzero(obs == 2) == 1)
check("final observation has no apple marker", np.count_nonzero(obs == 3) == 0)
check("final observation shows 99 body cells", np.count_nonzero(obs == 1) == 99)

# --------------------------------------------- reset after a full-board win
obs, info = env.reset(seed=1)
check("reset restores an apple after win", env.apple is not None)
check("restored apple is on a valid cell", env.apple not in env.body and env.apple not in env.freeSpaces)
check("reset restores the apple marker", obs[env.apple[1]][env.apple[0]] == 3)
check("reset restores the score", info == {"score": 0})
check("reset restores the body length", len(env.body) == 2)
check("reset observation in space", env.observation_space.contains(obs))

# ------------------------------------------- one free cell left after eating
env = SnakeEnv(10, 10)
env.reset(seed=0)
apple_cell = (0, 0)
head = (0, 1)
last_free = (9, 9)
env.body = deque(
    [head]
    + [
        (x, y)
        for x in range(10)
        for y in range(10)
        if (x, y) not in (head, apple_cell, last_free)
    ]
)
env.head = head
env.dx, env.dy = 0, -1
env.apple = apple_cell
env.freeSpaces = [last_free]
obs, reward, terminated, truncated, info = env.step(1)
check("eating with one cell left continues", terminated is False)
check("eating with one cell left gives 50", reward == 50.0)
check("last free cell becomes the apple", env.apple == last_free)
check("freeSpaces is now empty", env.freeSpaces == [])
check("body has 99 cells", len(env.body) == 100 - 1)
check("observation still in space", env.observation_space.contains(obs))

# ---------------------------------------------------------- gymnasium checker
try:
    check_env(SnakeEnv(10, 10), skip_render_check=True)
    check("gymnasium check_env passes", True)
except Exception as exc:
    check("gymnasium check_env passes", False)
    print(f"       {type(exc).__name__}: {exc}")

passed = sum(results)
print(f"\n{passed}/{len(results)} checks passed")
if passed != len(results):
    raise SystemExit(1)
