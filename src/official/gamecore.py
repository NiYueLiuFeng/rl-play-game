"""Python 3.9 process for the native 1v1 SDK. One JSON response per command."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def create_env():
    sys.path.insert(0, str(ROOT / "hok_env/hok_env"))
    from hok.common.gamecore_client import GamecoreClient
    from hok.hok1v1 import HoK1v1
    from hok.hok1v1.env1v1 import interface_default_config
    from hok.hok1v1.hero_config import get_default_hero_config
    from hok.hok1v1.lib import interface

    processor = interface.Interface()
    processor.Init(interface_default_config)
    launcher = GamecoreClient(
        server_addr=os.getenv("GAMECORE_SERVER_ADDR", "127.0.0.1:23432"),
        default_hero_config=get_default_hero_config(),
    )
    return HoK1v1(
        "rl-1v1-{}".format(os.getpid()), launcher, processor,
        ["tcp://0.0.0.0:35150", "tcp://0.0.0.0:35151"],
        aiserver_ip=os.getenv("AI_SERVER_ADDR", "127.0.0.1"),
    )


def serve(env, commands, output):
    active = False
    try:
        for line in commands:
            action = json.loads(line)
            if action == "reset" and not active:
                active = True
                camp = {"mode": "1v1", "heroes": [[{"hero_id": 169}], [{"hero_id": 169}]]}
                result = env.reset(camp, use_common_ai=[False, True], eval=False)
            elif active and isinstance(action, list) and len(action) == 6:
                result = env.step([tuple(action), None])
            else:
                raise ValueError("Expected reset or six action indices")
            _, _, done, states = result
            state = states[0]
            reply = {"reward": float(state["reward"][-1]), "done": bool(any(done))}
            if reply["done"]:
                env.close_game()
                active = False
            else:
                # Match the hero one-hot encoding in aiarena/1v1/actor/custom.py.
                hero = [0] * 20
                hero[13] = 1  # Hou Yi, config_id 169
                reply.update(
                    features=state["observation"].tolist() + hero,
                    legal=state["legal_action"].tolist(),
                    weights={int(k): v.tolist() for k, v in state["sub_action_mask"].items()},
                )
            print(json.dumps(reply, allow_nan=False), file=output, flush=True)
    finally:
        if active:
            env.game_launcher.stop_game(env.runtime_id)


if __name__ == "__main__":
    # Keep native library stdout and log messages off the protocol pipe.
    with os.fdopen(os.dup(1), "w") as output:
        os.dup2(2, 1)
        env = create_env()
        if sys.argv[1:] == ["--check"]:
            print("HoK1v1 initialized", env.action_space(), file=output)
        else:
            serve(env, sys.stdin, output)
