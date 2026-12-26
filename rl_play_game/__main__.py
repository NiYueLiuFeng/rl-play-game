import argparse
import json
from pathlib import Path

from .agent import QAgent, evaluate, train
from .env import LocalDuel


def main() -> None:
    parser = argparse.ArgumentParser(description="Local duel Q-learning baseline")
    parser.add_argument("mode", choices=["train", "eval", "random"])
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--model", type=Path, default=Path("runs/q_table.json"))
    args = parser.parse_args()
    training = args.mode == "train"
    episodes = args.episodes if args.episodes is not None else (3000 if training else 100)
    seed = args.seed if args.seed is not None else (42 if training else 100000)
    if episodes < 1:
        parser.error("--episodes must be positive")

    env = LocalDuel()
    if training:
        agent = train(env, episodes, seed)
        agent.save(args.model)
        print(f"Saved {len(agent.table)} states to {args.model}")
    else:
        try:
            agent = QAgent.load(args.model) if args.mode == "eval" else QAgent()
        except FileNotFoundError:
            parser.error(f"Model missing: {args.model}. Run train first.")
        print(json.dumps(evaluate(env, agent, episodes, seed)))


if __name__ == "__main__":
    main()
