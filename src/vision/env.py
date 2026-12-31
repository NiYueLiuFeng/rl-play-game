"""Gymnasium observations from a live Android game session."""
import argparse
from contextlib import ExitStack
import time

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from PIL import Image

from .phone import LiveAndroid
from .combat import TAPS, TowerReward, inspect_hud
from .farm import FARM, FarmReward, read_farm


def lobby_visible(rgb):
    """Check both gold menu buttons and their blue neighbours on the 1v1 client."""
    def fraction(left, right, gold):
        region = rgb[100:116, left:right].astype(np.int16)
        r, g, b = region.transpose(2, 0, 1)
        mask = ((r > g + 10) & (g > b + 18) & (r > 85) if gold
                else (b > r + 32) & (b > g + 10))
        return mask.mean()

    return (fraction(112, 140, True) > .45 and fraction(171, 199, True) > .45
            and fraction(80, 104, False) > .45 and fraction(208, 232, False) > .45)


def mode_menu_visible(rgb):
    """Look for the gold training tab and the row of large white mode titles."""
    r, g, b = rgb[5:13, 233:263].astype(np.int16).transpose(2, 0, 1)
    if ((r > g + 10) & (g > b + 16)).mean() < .25:
        return False
    return all((rgb[88:100, x:x+40].min(axis=2) > 160).mean() > .10
               for x in (39, 88, 136, 184))


def battle_visible(rgb):
    # Blue settings gear, scoreboard list and map zoom button on MI 9 SE.
    def blue(x, y, radius):
        r, g, b = rgb[y-radius:y+radius, x-radius:x+radius].astype(np.int16).transpose(2, 0, 1)
        return ((b > r + 48) & (g > 80) & (b > 130)).mean()

    return bool(blue(293, 6, 4) > .22 and blue(281, 8, 3) > .05
                and blue(62, 46, 4) > .075)


def player_bars(frame):
    """Estimate visible fill lengths on the centered hero. -1 means unreadable."""
    w, h = frame.size
    box = (543*w/1170, 194*h/540, 637*w/1170, 213*h/540)
    patch = frame.resize((94, 19), Image.Resampling.BILINEAR, box=box)
    r, g, b = np.asarray(patch, dtype=np.int16).transpose(2, 0, 1)

    def fill(mask):
        columns = np.flatnonzero(mask.mean(axis=0) >= .5)
        if not len(columns) or columns[0] > 3:
            return -1.
        gaps = np.flatnonzero(np.diff(columns) > 4)
        return float(columns[gaps[0] if len(gaps) else -1] + 1) / mask.shape[1]

    hp = fill(((g > 110) & (g > r + 42) & (g > b + 42))[4:10])
    if hp < 0:
        return -1., -1.
    resource = fill(((b > 110) & (b > r + 45) & (b > g + 18))[13:16])
    return hp, resource


MOVES = {
    "left": [.148, .796, .070, .796], "right": [.148, .796, .226, .796],
    "up": [.148, .796, .148, .63], "down": [.148, .796, .148, .962],
}


class PhoneEnv(gym.Env):
    """One episode is a local observation window. The game runs independently."""

    def __init__(self, serial=None, *, phone=None, max_steps=1000, controls=None,
                 outcome=None):
        super().__init__()
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.serial = serial
        self._source = phone
        self._stack = ExitStack()
        self.phone = None
        self.max_steps = max_steps
        self.outcome = outcome
        self.controls = dict(controls or {})
        self.controls.pop("wait", None)
        if self.controls and not serial and phone is None:
            raise ValueError("A device serial is required for touch controls")
        self.actions = ("wait", *self.controls)
        self.farm = bool(self.controls.keys() & FARM.keys())
        self.combat = self.farm or bool(self.controls.keys() & TAPS.keys())
        self.action_space = spaces.Discrete(len(self.actions))
        self.observation_space = spaces.Dict({
            "rgb": spaces.Box(0, 255, (3, 96, 192), np.uint8),
            "minimap": spaces.Box(0, 255, (3, 80, 80), np.uint8),
            "skills": spaces.Box(0, 255, (3, 80, 128), np.uint8),
            "motion": spaces.Box(0, 255, (1, 96, 192), np.uint8),
            "lobby": spaces.Discrete(2),
            "mode_menu": spaces.Discrete(2),
            "battle": spaces.Discrete(2),
            "bars": spaces.Box(-1, 1, (2,), np.float32),
        })
        self._previous = None
        if self.combat:
            self.observation_space["ready"] = spaces.MultiBinary(3)
            self.observation_space["tower_hp"] = spaces.Box(-1, 1, (2,), np.float32)
        if self.farm:
            self.observation_space.spaces.update(
                upgrades=spaces.MultiBinary(3), buy=spaces.Discrete(2),
                lane=spaces.Box(-1, 200, (1,), np.float32), minions=spaces.Discrete(11),
                gold_popup=spaces.Discrete(2), item=spaces.Box(0, 15, (9, 13, 3), np.uint8),
                balance=spaces.MultiBinary((14, 48)))

    def _observe(self, confirm=False):
        frame = self.phone.capture()
        first = None
        if confirm:
            first = inspect_hud(frame)[1]
            frame = self.phone.capture()
        now = time.monotonic()
        small = frame.resize((312, 144), Image.Resampling.BILINEAR).convert("RGB")
        lobby = bool(lobby_visible(np.asarray(small)))
        menu = not lobby and mode_menu_visible(np.asarray(small))
        battle = not (lobby or menu) and battle_visible(np.asarray(small))
        hp, resource = player_bars(frame) if battle else (-1., -1.)
        view = small.resize((192, 96), Image.Resampling.BILINEAR)
        gray = np.asarray(view.convert("L"), dtype=np.int16)
        delta = np.zeros_like(gray) if self._previous is None else abs(gray - self._gray)

        def crop(box, size):
            if lobby or menu:
                return np.zeros((3, size[1], size[0]), dtype=np.uint8)
            pixels = frame.resize(size, Image.Resampling.BILINEAR, box=box)
            return np.asarray(pixels.convert("RGB")).transpose(2, 0, 1).copy()

        w, h = frame.size
        obs = {
            "rgb": np.asarray(view).transpose(2, 0, 1).copy(),
            "minimap": crop((.04*w, 0, .185*w, .317*h), (80, 80)),
            "skills": crop((.645*w, .50*h, .95*w, .97*h), (128, 80)),
            "motion": delta[None].astype(np.uint8),
            "lobby": int(lobby),
            "mode_menu": int(menu),
            "battle": int(battle),
            "bars": np.array([hp, resource], dtype=np.float32),
        }
        info = {
            "scene": "lobby" if lobby else "mode_menu" if menu else "battle" if battle else "unknown",
            "hp_ratio": hp if hp >= 0 else None,
            "resource_ratio": resource if resource >= 0 else None,
            "size": frame.size, "step": self.steps,
            "dt": 0.0 if self._previous is None else now - self._time,
            "motion_mean": float(delta.mean() / 255),
        }
        self._gray, self._time = gray, now
        if self.combat:
            ready, towers = (inspect_hud(frame) if battle else
                             (np.zeros(3, np.int8), np.full((2, 3), -1, np.float32)))
            obs["ready"] = ready
            obs["tower_hp"] = towers[:, 2].copy()
            info["tower_reward"] = self.towers.update(first, towers) if confirm else 0.
            info["tower_hp"] = obs["tower_hp"].tolist()
            info["ready"] = ready.tolist()
        if self.farm:
            obs.update(read_farm(frame if battle else Image.new("RGB", (1170, 540))))
            info.update(upgrades=obs["upgrades"].tolist(), buy=obs["buy"],
                        lane=float(obs["lane"][0]), minions=obs["minions"])
        return obs, info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.phone is None:
            self.phone = (self._source if self._source is not None else
                          self._stack.enter_context(LiveAndroid(self.serial)))
        self.steps = 0
        self._previous = None
        self.towers = TowerReward()
        self.farm_reward = FarmReward()
        obs, info = self._observe(self.combat)
        self._previous = obs.copy()
        return obs, info

    def step(self, action):
        if self._previous is None:
            raise gym.error.ResetNeeded("Call reset() before stepping")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        previous = self._previous
        name = self.actions[int(action)]
        if name != "wait":
            if previous["lobby"] or previous["mode_menu"]:
                raise ValueError("Touches disabled in menus")
            if name in MOVES and not previous["battle"]:
                raise ValueError("Movement requires a visible battle HUD")
            if name in TAPS or name in FARM:
                if not previous["battle"] or previous["bars"][0] <= 0:
                    raise ValueError("Combat requires a visible hero in battle")
                if name.startswith("skill") and not previous["ready"][int(name[-1])-1]:
                    raise ValueError("Skill appears unavailable")
                if name == "buy" and not previous["buy"]:
                    raise ValueError("No recommended equipment")
                if name.startswith("upgrade") and not previous["upgrades"][int(name[-1])-1]:
                    raise ValueError("No visible skill upgrade")
            self.phone.gesture(self.controls[name])
            # Drain the latest buffered frame that may predate the swipe.
            if isinstance(self.phone, LiveAndroid):
                self.phone.capture()
        self.steps += 1
        obs, info = self._observe(self.combat)
        reward, terminated = (self.outcome(previous, name, obs) if self.outcome
                              else (0.0, False))
        if self.farm and previous["battle"] and obs["battle"]:
            info["farm_reward"] = self.farm_reward.update(previous, name, obs)
            reward += sum(info["farm_reward"].values())
        truncated = self.steps >= self.max_steps and not terminated
        self._previous = None if terminated or truncated else obs.copy()
        return obs, float(reward) + info.get("tower_reward", 0.), bool(terminated), truncated, info

    def close(self):
        self._stack.close()
        self.phone = self._previous = None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--move", choices=MOVES, help="Swipe the joystick once on the first step")
    args = parser.parse_args()
    with PhoneEnv(args.serial, max_steps=args.steps, controls=MOVES if args.move else None) as env:
        obs, info = env.reset()
        print({key: np.shape(value) for key, value in obs.items()}, info)
        start = time.monotonic()
        for i in range(args.steps):
            action = env.actions.index(args.move) if args.move and i == 0 else 0
            obs, reward, done, truncated, info = env.step(action)
            if not env.observation_space.contains(obs):
                raise RuntimeError("Invalid observation")
            if i % 30 == 0 or done or truncated:
                print(info, flush=True)
            if done or truncated:
                break
        print(f"{(i + 1) / (time.monotonic() - start):.1f} observations/s")
