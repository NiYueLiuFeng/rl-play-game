"""Online tabular Q-learning for short joystick movements on a live phone."""
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np

from .env import MOVES, PhoneEnv
from .combat import TAPS
from .farm import FARM, priority


def displacement(before, after):
    """Estimate camera motion from matching terrain patches outside the hero/HUD."""
    old, new = [o["rgb"].mean(axis=0, dtype=np.float32) for o in (before, after)]
    matches = []
    for y in (22, 42, 62):
        for x in (52, 72, 112, 132):
            tile = old[y:y+12, x:x+12]
            if tile.std() < 5:
                continue
            search = new[y-10:y+22, x-10:x+22]
            windows = np.lib.stride_tricks.sliding_window_view(search, tile.shape)
            error = np.abs(windows - tile).mean(axis=(-2, -1))
            row, col = np.unravel_index(error.argmin(), error.shape)
            if error[row, col] < min(14, tile.std() * .8):
                matches.append((10-int(col), 10-int(row)))
    if len(matches) < 3:
        return None
    median = np.median(matches, axis=0)
    good = np.max(np.abs(np.asarray(matches) - median), axis=1) <= 1
    if good.sum() < max(3, len(matches)*.6):
        return None
    return tuple(map(float, median))


def valid(obs):
    return bool(obs["battle"] and obs["bars"][0] > 0)


def state(obs, blocked):
    key = ("retreat" if obs["bars"][0] < .4 else "advance") + ":" + blocked
    if "tower_hp" in obs:
        key += ":tower" if obs["tower_hp"][0] >= 0 else ":field"
    if "upgrades" in obs:
        key += ":" + (priority(obs, FARM) or ("wave" if obs["minions"] else "travel"))
    return key


def legal(obs, moves):
    if "upgrades" in obs:
        first = priority(obs, moves)
        if first:
            return [moves.index(first)]
    return [i for i, name in enumerate(moves)
            if name not in FARM and (not name.startswith("skill") or obs["ready"][int(name[-1])-1])]


def score(before, after, offset):
    hp, next_hp = float(before["bars"][0]), float(after["bars"][0])
    dx, dy = offset
    progress = (dx - dy) / 10
    return (-progress if hp < .4 else progress) - 3 * max(0, hp-next_hp) - .02


def train(env, path, steps, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    moves = list(env.actions[1:])
    data = json.loads(path.read_text()) if path.exists() else {
        "actions": moves, "updates": 0, "q": {}, "visits": {}}
    if data["actions"] != moves:
        raise ValueError("Checkpoint actions differ")
    rng = random.Random(seed + data["updates"])
    q = data["q"]
    start = data["updates"]
    blocked = "none"
    unconfirmed = 0
    obs, info = env.reset()
    print("Initial", info, flush=True)
    if info["size"] != (2340, 1080):
        raise ValueError("Recalibrate controls for this screen")
    with path.with_suffix(".jsonl").open("a", encoding="utf8") as log:
        for step in range(steps):
            if not valid(obs):
                print("Stopped: no visible battle or player HP")
                break
            key = state(obs, blocked)
            values = q.setdefault(key, [0.] * len(moves))
            counts = data["visits"].setdefault(key, [0] * len(moves))
            allowed = legal(obs, moves)
            choices = [i for i in allowed if not counts[i]]
            if not choices:
                best = max(values[i] for i in allowed)
                choices = allowed if rng.random() < .25 else [i for i in allowed if values[i] == best]
            index = rng.choice(choices)
            name = moves[index]
            after, bonus, done, cut, info = env.step(env.actions.index(name))
            if not valid(after):
                print("Stopped: lost battle or player HP", info)
                break
            offset = displacement(obs, after) if name in MOVES else None
            reward = None
            if offset is not None or env.combat:
                travel = offset or (0, 0)
                if env.combat:
                    travel = tuple(v * .05 for v in travel)
                reward = score(obs, after, travel) + bonus
                blocked = name if offset is not None and max(map(abs, offset)) < 1 else "none"
                row = q.get(state(after, blocked), [0.] * len(moves))
                future = 0 if done else max(row[i] for i in legal(after, moves))
                values[index] += .3 * (reward + .8 * future - values[index])
                counts[index] += 1
                data["updates"] += 1
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(data, indent=2))
                tmp.replace(path)
            record = dict(time=time.time(), step=step, action=name, state=key,
                          hp=info["hp_ratio"], offset=offset, reward=reward,
                          dt=info["dt"], updates=data["updates"], tower_reward=info.get("tower_reward"),
                          farm_reward=info.get("farm_reward"), lane=info.get("lane"),
                          minions=info.get("minions"), buy=info.get("buy"), upgrades=info.get("upgrades"),
                          tower_hp=info.get("tower_hp"), ready=info.get("ready"))
            print(json.dumps(record), file=log, flush=True)
            print(step+1, name, offset, reward, data["updates"], flush=True)
            if name in FARM and not any(info.get("farm_reward", {}).values()):
                unconfirmed += 1
                if unconfirmed >= 3:
                    print("Stopped: three unconfirmed upgrades or purchases")
                    break
            else:
                unconfirmed = 0
            obs = after
            if done or cut:
                break
    print("New updates:", data["updates"]-start, "total:", data["updates"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--combat", action="store_true")
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    model = args.model or Path("runs/vision", "farm-q.json" if args.combat else "move-q.json")
    with PhoneEnv(args.serial, controls=MOVES | TAPS | FARM if args.combat else MOVES, max_steps=args.steps) as env:
        train(env, model, args.steps, args.seed)
