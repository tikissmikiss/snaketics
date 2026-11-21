from collections import deque

import numpy as np
from gymnasium import spaces
from gymnasium.utils.env_checker import check_env

from snaketics.backend import SnakeEnv

results = []


def check(name, condition):
    condition = bool(condition)
    results.append(condition)
    print(f"{'PASS' if condition else 'FAIL'}  {name}")


def unpack_reset(result):
    """Accept the Gymnasium (obs, info) API and the current obs-only API."""
    if isinstance(result, tuple) and len(result) == 2:
        return result
    return result, None


def unpack_step(result):
    """Accept the Gymnasium 5-tuple and the current 4-tuple."""
    if len(result) == 5:
        return result
    obs, reward, terminated, truncated = result
    return obs, reward, terminated, truncated, None


def do_step(env, action):
    return unpack_step(env.step(action))


def obs_equal(a, b):
    return np.array_equal(a["grid"], b["grid"]) and np.array_equal(a["direction"], b["direction"])


def one_hot_at(vector, index):
    return (
        isinstance(vector, np.ndarray)
        and vector.shape == (4,)
        and np.all(np.isin(vector, (0, 1)))
        and np.sum(vector) == 1
        and vector[index] == 1
    )


def make_env(seed=42, width=10, height=10):
    env = SnakeEnv(width=width, height=height)
    env.reset(seed=seed)
    return env


def force_apple_next(env):
    """Put the apple in the cell the head will move into next."""
    eaten = (env.head[0] + int(env.dx), env.head[1] + int(env.dy))
    env.freeSpaces.append(env.apple)
    env.apple = eaten
    if eaten in env.freeSpaces:
        env.freeSpaces.remove(eaten)
    return eaten


def full_board_env():
    env = make_env(seed=0)
    apple_cell = (0, 0)
    head = (0, 1)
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
    return env, apple_cell


# ---------------------------------------------------------------- constructor
env = SnakeEnv(width=10, height=10)
check("observation_space is a Dict", isinstance(env.observation_space, spaces.Dict))
check("observation keys are grid and direction", set(env.observation_space.spaces) == {"grid", "direction"})
check("grid subspace is Box(0, 1, (H, W, 3))", isinstance(env.observation_space["grid"], spaces.Box) and env.observation_space["grid"].shape == (10, 10, 3))
check("grid dtype is int8", env.observation_space["grid"].dtype == np.dtype(np.int8))
check("direction subspace is Box(0, 1, (4,))", isinstance(env.observation_space["direction"], spaces.Box) and env.observation_space["direction"].shape == (4,))
check("action_space is Discrete(3)", isinstance(env.action_space, spaces.Discrete) and env.action_space.n == 3)

# ---------------------------------------------------------------------- reset
raw = env.reset(seed=42)
check("reset returns a (obs, info) tuple", isinstance(raw, tuple) and len(raw) == 2)
obs, info = unpack_reset(raw)
grid, direction = obs["grid"], obs["direction"]
check("reset observation in space", env.observation_space.contains(obs))
check("info is a dict with score 0", isinstance(info, dict) and info.get("score") == 0)
check("score starts at 0", env.score == 0)
check("stepCount starts at 0", env.stepCount == 0)
check("stepFromApple starts at 0", env.stepFromApple == 0)
check("initial head is (5, 5)", env.head == (5, 5))
check("initial body is [head, tail]", list(env.body) == [(5, 5), (5, 4)])
check("freeSpaces has H*W - 3 cells", len(env.freeSpaces) == 10 * 10 - 3)
check("apple is valid", env.apple not in env.body and env.apple not in env.freeSpaces)
check("head channel set at head", grid[env.head[1]][env.head[0]][1] == 1)
check("body channel set at tail", grid[env.body[1][1]][env.body[1][0]][0] == 1)
check("apple channel set at apple", grid[env.apple[1]][env.apple[0]][2] == 1)
check("head is not in the body channel", grid[env.head[1]][env.head[0]][0] == 0)
check("state channels are mutually exclusive", np.all(grid.sum(axis=-1) <= 1))
check("initial direction is one-hot down (index 2)", one_hot_at(direction, 2))

# ------------------------------------------------------------ seeded reusability
a, b = SnakeEnv(10, 10), SnakeEnv(10, 10)
obs_a, _ = unpack_reset(a.reset(seed=7))
obs_b, _ = unpack_reset(b.reset(seed=7))
check("same seed gives same apple", a.apple == b.apple)
check("same seed gives same observation", obs_equal(obs_a, obs_b))

# ------------------------------------------------ step API and safe movement
env = make_env()
result = env.step(1)
check("step returns a 5-tuple", isinstance(result, tuple) and len(result) == 5)
obs, reward, terminated, truncated, info = unpack_step(result)
grid, direction = obs["grid"], obs["direction"]
check("step observation in space", env.observation_space.contains(obs))
check("straight moves head to (5, 6)", env.head == (5, 6))
check("direction stays one-hot down (index 2)", one_hot_at(direction, 2))
check("after one safe move score is 1", env.score == 1)
check("after one safe move counters are 1", env.stepCount == 1 and env.stepFromApple == 1)
check("reward is the cumulative score (1)", reward == env.score)
check("safe move does not terminate", terminated is False and truncated is False)

obs, reward, _, _, _ = do_step(env, 1)
check("score accumulates +1 per safe move", env.score == 2)
check("reward is the cumulative score after two moves (2)", reward == env.score == 2)
check("counters accumulate", env.stepCount == 2 and env.stepFromApple == 2)

# ------------------------------------------------------------- turn mechanics
env = make_env()
obs, _, _, _, _ = do_step(env, 0)
check("left turns from down to right", (int(env.dx), int(env.dy)) == (1, 0))
check("left moves head to (6, 5)", env.head == (6, 5))
check("left direction is one-hot right (index 1)", one_hot_at(obs["direction"], 1))

env = make_env()
obs, _, _, _, _ = do_step(env, 2)
check("right turns from down to left", (int(env.dx), int(env.dy)) == (-1, 0))
check("right moves head to (4, 5)", env.head == (4, 5))
check("right direction is one-hot left (index 3)", one_hot_at(obs["direction"], 3))

# ---------------------------------------------------------------- eating apple
env = make_env()
eaten_cell = force_apple_next(env)
obs, reward, terminated, truncated, _ = do_step(env, 1)
check("eating adds 1000 to score", env.score == 1000)
check("eating gives the cumulative score as reward (1000)", reward == env.score == 1000)
check("eating resets stepFromApple", env.stepFromApple == 0)
check("eating also counts as a step (stepCount == 1)", env.stepCount == 1)
check("eating grows the snake", len(env.body) == 3)
check("head is the eaten cell", env.head == eaten_cell)
check("a new valid apple is spawned", env.apple != eaten_cell and env.apple not in env.body and env.apple not in env.freeSpaces)
check("freeSpaces matches remaining cells", len(env.freeSpaces) == 100 - len(env.body) - 1)
check("new apple channel is set", obs["grid"][env.apple[1]][env.apple[0]][2] == 1)
check("eating does not terminate", terminated is False and truncated is False)

env.freeSpaces.append(env.apple)
env.apple = (9, 9)
if (9, 9) in env.freeSpaces:
    env.freeSpaces.remove((9, 9))
obs, reward, _, _, _ = do_step(env, 1)
check("reward stays cumulative after eating then moving (1001)", reward == env.score == 1001)
check("starve counter resumes after eating", env.stepFromApple == 1)

# --------------------------------------------------- 100 steps without an apple
env = make_env()
env.stepFromApple = 99
obs, _, terminated, _, _ = do_step(env, 1)
check("100th step without apple terminates", terminated is True)
check("stepFromApple reaches 100", env.stepFromApple == 100)

env = make_env()
env.stepFromApple = 99
force_apple_next(env)
obs, _, terminated, _, _ = do_step(env, 1)
check("eating on the 100th step survives", terminated is False)
check("eating resets the starve counter", env.stepFromApple == 0)

# -------------------------------------------------------- 5000 steps in total
env = make_env()
env.stepCount = 4999
obs, _, terminated, _, _ = do_step(env, 1)
check("5000th total step terminates", terminated is True)
check("stepCount reaches 5000", env.stepCount == 5000)

# ------------------------------------------------------------------ collision
env = make_env(width=4, height=4)
unpack_reset(env.reset(seed=1))
obs, _, first_term, _, _ = do_step(env, 1)
check("first step on small board survives", first_term is False)
obs_before_collision = obs
obs_after, reward, terminated, truncated, _ = do_step(env, 1)
check("wall collision terminates", terminated is True)
check("wall collision does not truncate", truncated is False)
check("collision awards no move point", env.score == 1)
check("collision returns the cumulative score as reward", reward == env.score == 1)
check("collision does not advance counters", env.stepCount == 1 and env.stepFromApple == 1)
check("grid is unchanged on collision", np.array_equal(obs_before_collision["grid"], obs_after["grid"]))

env = make_env()
env.body = deque([(5, 5), (4, 5), (4, 6), (5, 6), (6, 6), (6, 5), (7, 5)])
env.head = env.body[0]
env.dx, env.dy = 1, 0
env.apple = (0, 0)
env.freeSpaces = [(x, y) for x in range(10) for y in range(10) if (x, y) not in env.body and (x, y) != env.apple]
obs, _, terminated, _, _ = do_step(env, 1)
check("self collision terminates", terminated is True)
check("head is unchanged on self collision", env.head == (5, 5))
check("body is unchanged on self collision", len(env.body) == 7)

# ------------------------------------------------------------------ full board
env, apple_cell = full_board_env()
score_before = env.score
obs, reward, terminated, truncated, _ = do_step(env, 1)
grid, direction = obs["grid"], obs["direction"]
check("full board terminates", terminated is True)
check("full board does not truncate", truncated is False)
check("snake fills the board", len(env.body) == 100)
check("head reached the last cell", env.head == apple_cell)
check("apple is cleared on a full board", env.apple is None)
check("final observation in space", env.observation_space.contains(obs))
check("final grid has no empty cells", np.all(grid.sum(axis=-1) > 0))
check("final grid shows one head", np.count_nonzero(grid[:, :, 1]) == 1)
check("final grid has 99 body cells", np.count_nonzero(grid[:, :, 0]) == 99)
check("final grid has no apple", np.count_nonzero(grid[:, :, 2]) == 0)
check("final direction is one-hot up (index 0)", one_hot_at(direction, 0))
check("full board returns the cumulative score as reward", reward == env.score)
check("full board adds 1000 for the apple and 10000 for winning", env.score == score_before + 1000 + 10000)

# ------------------------------------------------------------- reset after win
obs, _ = unpack_reset(env.reset(seed=1))
check("reset restores an apple", env.apple is not None)
check("reset clears score and counters", env.score == 0 and env.stepCount == 0 and env.stepFromApple == 0)
check("reset restores body length", len(env.body) == 2)
check("reset observation in space", env.observation_space.contains(obs))
check("reset restores one-hot down (index 2)", one_hot_at(obs["direction"], 2))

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
