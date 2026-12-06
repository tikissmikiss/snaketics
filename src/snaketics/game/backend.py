from __future__ import annotations

from collections import deque
from typing import Any, SupportsFloat

import gymnasium
import numpy as np
from gymnasium import spaces


class SnakeEnv(gymnasium.Env):
    metadata = {"render_modes": []}

    def __init__(self, width: int = 10, height: int = 10):
        self.width = width
        self.height = height
        self.observation_space = spaces.Dict(
            {
                "grid": spaces.Box(low=0, high=1, shape=(self.height, self.width, 3), dtype=np.int8),
                "direction": spaces.Box(low=0, high=1, shape=(4,), dtype=np.int8) # up, right, down, left
            }
        )
        self.action_space = spaces.Discrete(3) # left, straight, right

    def __newApple(self):
        self.apple = self.freeSpaces[self.np_random.integers(0, len(self.freeSpaces))]
        self.freeSpaces.remove(self.apple)

    def __generateObservation(self):
        # grid channels: 0 = body, 1 = head, 2 = apple
        grid = np.zeros((self.height, self.width, 3), dtype=np.int8)
        for (x,y) in self.body:
            grid[y][x][0] = 1 # body
        grid[self.head[1]][self.head[0]][0] = 0 # remove head from body
        grid[self.head[1]][self.head[0]][1] = 1 # head
        if self.apple is not None:
            grid[self.apple[1]][self.apple[0]][2] = 1 # apple
        # direction: 0 up, 1 right, 2 down, 3 left
        direction = np.zeros(4, dtype=np.int8)
        direction[{(0, -1): 0, (1, 0): 1, (0, 1): 2, (-1, 0): 3}[(int(self.dx), int(self.dy))]] = 1
        return {"grid": grid, "direction": direction}
    
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.head = (self.width // 2, self.height // 2)
        tail = (self.width // 2, self.height // 2 - 1)
        self.body = deque([self.head, tail])
        self.dx, self.dy = np.subtract(self.body[0], self.body[1])

        self.freeSpaces = []
        for i in range(self.width):
            for j in range(self.height):
                if (i,j) not in self.body:
                    self.freeSpaces.append((i,j))
        self.__newApple()
        self.score = 0
        self.stepCount = 0
        self.stepFromApple = 0
        return self.__generateObservation(), {"score": self.score}



    def step(self, action: int) -> tuple[np.ndarray, SupportsFloat, bool, bool, dict[str, Any]]:
        if action == 0:        # left
            self.dx, self.dy = self.dy, -self.dx
        elif action == 2:      # right
            self.dx, self.dy = -self.dy, self.dx

        head = (self.body[0][0] + self.dx, self.body[0][1] + self.dy)
        if head[0] < 0 or head[0] >= self.width or head[1] < 0 or head[1] >= self.height or head in self.body:
            return self.__generateObservation(), self.score, True, False, {"score": self.score}

        self.stepCount += 1
        self.stepFromApple += 1

        self.head = head
        self.body.appendleft(self.head)
        if self.body[0] == self.apple:
            self.score += 1000 # Comer una manzana
            self.stepFromApple = 0
            if not self.freeSpaces:
                self.apple = None
                self.score += 10000 # Ganar la partida (no hay huecos libres)
                return self.__generateObservation(), self.score, True, False, {"score": self.score}
            self.__newApple()
            return self.__generateObservation(), self.score, False, False, {"score": self.score}

        if (self.stepCount >= 5000): # Tras 5000 pasos termina la partida
            return self.__generateObservation(), self.score, True, False, {"score": self.score}

        if (self.stepFromApple >= self.width*self.height): # Tras nº casillas del tablero sin comer manzana termina la partida
            return self.__generateObservation(), self.score, True, False, {"score": self.score}

  
        self.score += 1 # Movimiento sin estrellarse
        self.freeSpaces.append(self.body.pop())
        self.freeSpaces.remove(self.head)
        return self.__generateObservation(), self.score, False, False, {"score": self.score}