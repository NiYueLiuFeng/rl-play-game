import json
from pathlib import Path
from random import Random

from .env import Action, DuelEnv, State, Step


class QAgent:
    def __init__(self):
        self.table: dict[State, list[float]] = {}

    def choose(self, state: State, rng: Random, epsilon: float = 0.0) -> Action:
        if rng.random() < epsilon:
            return rng.choice(list(Action))
        values = self.table.get(state, [0.0] * len(Action))
        best = max(values)
        return rng.choice([a for a in Action if values[a] == best])

    def update(self, state: State, action: Action, result: Step) -> None:
        values = self.table.setdefault(state, [0.0] * len(Action))
        target = result.reward
        # Time limits interrupt a continuing duel, so retain the future value.
        if not result.terminated:
            target += 0.95 * max(self.table.get(result.state, [0.0]))
        values[action] += 0.2 * (target - values[action])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(list(self.table.items())), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "QAgent":
        agent = cls()
        for state, values in json.loads(path.read_text(encoding="utf-8")):
            if len(values) != len(Action):
                raise ValueError("Incompatible action count")
            agent.table[State(*state)] = values
        return agent


def train(env: DuelEnv, episodes: int, seed: int) -> QAgent:
    rng = Random(seed)
    agent = QAgent()
    for i in range(episodes):
        state = env.reset(seed=seed + i)
        epsilon = max(0.05, 1 - i / episodes)
        while True:
            action = agent.choose(state, rng, epsilon)
            result = env.step(action)
            agent.update(state, action, result)
            if result.terminated or result.truncated:
                break
            state = result.state
    return agent


def evaluate(env: DuelEnv, agent: QAgent, episodes: int, seed: int) -> dict:
    rng = Random(seed)
    wins = losses = 0
    total = 0.0
    for i in range(episodes):
        state = env.reset(seed=seed + i)
        while True:
            result = env.step(agent.choose(state, rng))
            state = result.state
            total += result.reward
            if result.terminated or result.truncated:
                wins += state.enemy_hp == 0
                losses += state.hp == 0
                break
    return dict(episodes=episodes, wins=wins, losses=losses,
                timeouts=episodes - wins - losses, win_rate=wins / episodes,
                mean_return=round(total / episodes, 4))
