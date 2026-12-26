"""Discrete duel interface and a local training environment."""

from enum import IntEnum
from random import Random
from typing import NamedTuple, Protocol


class Action(IntEnum):
    ADVANCE = 0
    RETREAT = 1
    ATTACK = 2
    WAIT = 3


class State(NamedTuple):
    hp: int
    enemy_hp: int
    distance: int
    warning: bool


class Step(NamedTuple):
    state: State
    reward: float
    terminated: bool
    truncated: bool


class DuelEnv(Protocol):
    def reset(self, *, seed: int) -> State: ...
    def step(self, action: Action) -> Step: ...


class LocalDuel:
    """The enemy alternates between preparing and striking at close range."""

    def __init__(self, max_steps: int = 24):
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.max_steps = max_steps
        self._active = False

    def reset(self, *, seed: int) -> State:
        rng = Random(seed)
        self._state = State(3, 3, rng.randint(1, 3), rng.choice([False, True]))
        self._steps = 0
        self._active = True
        return self._state

    def step(self, action: Action) -> Step:
        if not self._active:
            raise RuntimeError("Call reset() before starting a new duel")
        action = Action(action)
        hp, enemy_hp, distance, warning = self._state
        if action == Action.ADVANCE:
            distance = max(1, distance - 1)
        elif action == Action.RETREAT:
            distance = min(3, distance + 1)
        elif action == Action.ATTACK and distance == 1:
            enemy_hp -= 1

        # Resolve movement before the enemy strike. A lethal hit cancels it.
        if warning and distance == 1 and enemy_hp:
            hp = max(0, hp - 2)
        elif not warning:
            distance = max(1, distance - 1)

        self._steps += 1
        self._state = State(hp, enemy_hp, distance, not warning)
        terminated = hp == 0 or enemy_hp == 0
        truncated = not terminated and self._steps >= self.max_steps
        self._active = not (terminated or truncated)
        reward = 1.0 if enemy_hp == 0 else -1.0 if hp == 0 else -0.01
        return Step(self._state, reward, terminated, truncated)
