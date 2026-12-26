"""Test a complete PPO update with synthetic SDK observations, without Gamecore."""
import argparse

import torch

from train import Algorithm, Config, collect, update


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. CPU is only supported for this offline check.")

    torch.set_num_threads(1)
    torch.manual_seed(42)
    actor = Algorithm()
    learner = Algorithm().to(args.device)
    actor.load_state_dict(learner.state_dict())
    optimizer = torch.optim.Adam(learner.parameters(), lr=Config.INIT_LEARNING_RATE_START)
    frames = 0

    def request(command):
        nonlocal frames
        if command != "reset":
            if command[-1] != command[0] % 8:
                raise AssertionError("Illegal button/target combination")
            frames += 1
        return {
            "done": frames == 2 * Config.LSTM_TIME_STEPS + 3,
            "reward": 0.1,
            "features": [0.0] * actor.feature_dim,
            "legal": [1] * 76 + [int(i % 8 == j) for i in range(12) for j in range(8)],
            "weights": {str(i): [1] * 6 for i in range(12)},
        }

    rows, initial, reward = collect(actor, request)
    loss = update(learner, optimizer, rows, initial)
    if all(torch.equal(a, b.cpu()) for a, b in zip(actor.parameters(), learner.parameters())):
        raise AssertionError("Parameters did not change")
    print(f"1v1 PPO synthetic data: device={args.device} frames={frames} "
          f"return={reward:.2f} last_loss={loss:.5f} parameters_updated=True")


if __name__ == "__main__":
    main()
