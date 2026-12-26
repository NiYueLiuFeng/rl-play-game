import tempfile
import unittest
from pathlib import Path

from rl_play_game.agent import QAgent, evaluate, train
from rl_play_game.env import Action, LocalDuel, State, Step


class DuelTests(unittest.TestCase):
    def test_reset_and_timeout(self):
        env = LocalDuel(max_steps=1)
        with self.assertRaises(RuntimeError):
            env.step(Action.WAIT)
        initial = env.reset(seed=42)
        result = env.step(Action.WAIT)
        self.assertTrue(result.truncated)
        self.assertFalse(result.terminated)
        with self.assertRaises(RuntimeError):
            env.step(Action.WAIT)
        self.assertEqual(env.reset(seed=42), initial)

    def test_retreat_avoids_strike(self):
        env = LocalDuel()
        for seed in range(100):
            if env.reset(seed=seed) == State(3, 3, 1, True):
                break
        else:
            self.fail("Missing close-range opening")
        self.assertEqual(env.step(Action.RETREAT).state.hp, 3)
        env.reset(seed=seed)
        self.assertEqual(env.step(Action.WAIT).state.hp, 1)
        env.step(Action.WAIT)
        result = env.step(Action.WAIT)
        self.assertTrue(result.terminated)
        self.assertEqual(result.reward, -1)

    def test_terminal_and_timeout_targets(self):
        state = State(1, 1, 1, True)
        for terminal, expected in [(True, 0.2), (False, 0.39)]:
            agent = QAgent()
            next_state = State(1, 0 if terminal else 1, 1, False)
            agent.table[next_state] = [1.0] * len(Action)
            agent.update(state, Action.ATTACK, Step(next_state, 1, terminal, not terminal))
            self.assertAlmostEqual(agent.table[state][Action.ATTACK], expected)

    def test_round_trip_and_evaluation(self):
        env = LocalDuel()
        agent = train(env, 3000, 42)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            agent.save(path)
            loaded = QAgent.load(path)
        scores = evaluate(env, loaded, 100, 100000)
        self.assertEqual(agent.table, loaded.table)
        self.assertGreater(scores["win_rate"], 0.9)
        self.assertGreater(scores["wins"], evaluate(env, QAgent(), 100, 100000)["wins"])
