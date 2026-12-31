import unittest
from unittest.mock import Mock

try:
    import gymnasium
    from PIL import Image, ImageDraw
    from src.vision.env import MOVES, PhoneEnv
except ModuleNotFoundError as exc:
    if exc.name not in {"gymnasium", "PIL", "numpy"}:
        raise
    raise unittest.SkipTest(str(exc))


class PhoneEnvTests(unittest.TestCase):
    def test_farm_priorities_and_rewards(self):
        import numpy as np
        from src.vision.farm import FARM, FarmReward, read_farm
        from src.vision.train_move import legal
        moves = ["attack", *FARM]
        a = read_farm(Image.new("RGB", (1170, 540)))
        a.update(upgrades=[1, 1, 1], buy=1, lane=[30], bars=[.9], ready=[0]*3)
        self.assertEqual(legal(a, moves), [moves.index("upgrade3")])
        b = dict(a, upgrades=[0]*3)
        self.assertEqual(legal(b, moves), [moves.index("buy")])
        tracker = FarmReward()
        self.assertEqual(tracker.update(a, "upgrade3", b)["upgrade"], .4)
        self.assertEqual(tracker.update(b, "buy", b)["purchase"], 0)
        c = dict(b, buy=0, balance=np.ones_like(b["balance"]))
        self.assertEqual(tracker.update(b, "buy", c)["purchase"], .35)
        d = dict(c, lane=[27], minions=2)
        self.assertAlmostEqual(tracker.update(c, "up", d)["lane"], .62)
        self.assertEqual(tracker.update(c, "up", d)["lane"], 0)
        self.assertEqual(tracker.update(d, "attack", c)["last_hit"], 0)
        e = dict(c, gold_popup=1)
        self.assertEqual(tracker.update(d, "attack", e)["last_hit"], .6)
        self.assertEqual(tracker.update(d, "attack", e)["last_hit"], 0)

    def test_tower_confirmation(self):
        import numpy as np
        from src.vision.combat import tower_bars, TowerReward
        def reading(width):
            a = np.full((40, 140, 3), 80, dtype=np.uint8)
            a[10:16, 10:112] = 0
            a[10:16, 10:10+width] = (220, 50, 40)
            a[11, 10+width] = 80
            return tower_bars(a)
        tracker = TowerReward()
        high, low = reading(82), reading(72)
        self.assertAlmostEqual(high[0, 2], 82/102, places=5)
        self.assertEqual(tracker.update(high, high), 0)
        self.assertAlmostEqual(tracker.update(low, low), 20/102, places=5)
        self.assertEqual(tracker.update(high, high), 0)
        self.assertEqual(tracker.update(low, low), 0)
        self.assertEqual(tracker.update(low, reading(0)), 0)
        self.assertEqual(tracker.update(reading(30), reading(30)), 0)
        defender = TowerReward()
        defender.update(high[::-1], high[::-1])
        self.assertAlmostEqual(defender.update(low[::-1], low[::-1]), -20/102, places=5)

    def test_combat_buttons(self):
        from src.vision.combat import TAPS
        from src.vision.train_move import legal
        phone = Mock()
        frame = Image.new("RGB", (1170, 540))
        draw = ImageDraw.Draw(frame)
        for x, y in [(1098, 22), (1054, 30), (234, 171)]:
            draw.rectangle((x-10, y-10, x+10, y+10), fill="cyan")
        draw.rectangle((543, 197, 589, 204), fill="lime")
        draw.rectangle((855, 455, 897, 490), fill="orange")
        phone.capture.return_value = frame
        with PhoneEnv(phone=phone, controls=MOVES | TAPS) as env:
            obs, _ = env.reset()
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(legal(obs, list(TAPS)), [0, 1])
            with self.assertRaises(ValueError):
                env.step(env.actions.index("skill2"))
            phone.gesture.assert_not_called()
            env.step(env.actions.index("skill1"))
            phone.gesture.assert_called_once_with(TAPS["skill1"])

    def test_movement_reward(self):
        import numpy as np
        from src.vision.train_move import displacement, score
        rgb = np.random.default_rng(12).integers(0, 256, (3, 96, 192), dtype=np.uint8)
        before = {"rgb": rgb, "bars": [.8]}
        after = {"rgb": np.roll(rgb, -5, axis=2), "bars": [.8]}
        offset = displacement(before, after)
        self.assertEqual(offset, (5, 0))
        self.assertAlmostEqual(score(before, after, offset), .48)
        before["bars"] = [.3]
        self.assertLess(score(before, after, offset), 0)
        self.assertIsNone(displacement({"rgb": rgb * 0}, after))

    def test_battle_bars_and_movement(self):
        phone = Mock()
        frame = Image.new("RGB", (1170, 540))
        draw = ImageDraw.Draw(frame)
        for x, y in [(1098, 22), (1054, 30), (234, 171)]:
            draw.rectangle((x-10, y-10, x+10, y+10), fill="cyan")
        draw.rectangle((543, 197, 589, 204), fill="lime")
        draw.rectangle((543, 207, 565, 210), fill="blue")
        phone.capture.return_value = frame
        with PhoneEnv(phone=phone, controls=MOVES) as env:
            obs, info = env.reset()
            self.assertEqual(info["scene"], "battle")
            self.assertAlmostEqual(obs["bars"][0], .5)
            self.assertAlmostEqual(obs["bars"][1], .25, delta=.02)
            env.step(env.actions.index("right"))
            phone.gesture.assert_called_once_with(MOVES["right"])
            phone.capture.return_value = Image.new("RGB", frame.size)
            obs, info = env.reset()
            self.assertIsNone(info["hp_ratio"])
            with self.assertRaises(ValueError):
                env.step(1)
            self.assertEqual(phone.gesture.call_count, 1)

    def test_observation_window(self):
        phone = Mock()
        black = Image.new("RGB", (624, 288))
        white = Image.new("RGB", black.size, "white")
        phone.capture.side_effect = [black, white, black]
        with PhoneEnv(phone=phone, max_steps=1) as env:
            obs, _ = env.reset()
            self.assertTrue(env.observation_space.contains(obs))
            obs, reward, done, truncated, info = env.step(0)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual((reward, done, truncated), (0, False, True))
            self.assertEqual(info["motion_mean"], 1)
            self.assertEqual(obs["skills"].min(), 255)
            with self.assertRaises(gymnasium.error.ResetNeeded):
                env.step(0)
            self.assertFalse(env.reset()[0]["motion"].any())
            phone.gesture.assert_not_called()

    def test_lobby(self):
        phone = Mock()
        frame = Image.new("RGB", (312, 144))
        draw = ImageDraw.Draw(frame)
        draw.rectangle((80, 100, 232, 116), fill="blue")
        draw.rectangle((112, 100, 199, 116), fill=(165, 121, 65))
        phone.capture.return_value = frame
        with PhoneEnv(phone=phone, controls={"attack": [.8, .8]}) as env:
            obs, info = env.reset()
            self.assertEqual(info["scene"], "lobby")
            self.assertFalse(obs["skills"].any())
            with self.assertRaises(ValueError):
                env.step(1)
            phone.gesture.assert_not_called()

    def test_custom_reward(self):
        phone = Mock()
        phone.capture.return_value = Image.new("RGB", (624, 288))
        with PhoneEnv(phone=phone, controls={"custom": [.8, .8]},
                      outcome=lambda prev, name, obs: (1, name == "custom")) as env:
            env.reset()
            self.assertEqual(env.step(1)[1:4], (1, True, False))
            phone.gesture.assert_called_once_with([.8, .8])
