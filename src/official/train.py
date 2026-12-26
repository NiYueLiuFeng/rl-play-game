"""Single-GPU 1v1 PPO against Gamecore's built-in opponent."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import select
import shutil
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "hok_env/aiarena/1v1"))
from common.algorithm_torch import Algorithm
from common.config import Config


@contextmanager
def gamecore(python, work):
    work.mkdir(parents=True, exist_ok=True)
    config = work / "config.json"
    if not config.exists():
        shutil.copyfile(ROOT / "hok_env/aiarena/1v1/actor/config.json", config)
    proc = subprocess.Popen(
        [python, ROOT / "gamecore.py"], cwd=work, text=True,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    )

    def request(command):
        print(json.dumps(command), file=proc.stdin, flush=True)
        if not select.select([proc.stdout], [], [], 120)[0]:
            raise TimeoutError("No SDK response for 120s. Check Gamecore and AI_SERVER_ADDR.")
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("SDK process exited. Check its stderr and Gamecore connection.")
        return json.loads(line)

    try:
        yield request
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()


def sample(logits, legal):
    # The last head (target) has a separate legal mask for each button.
    masks = list(legal.split(Config.LEGAL_ACTION_SIZE_LIST))
    actions, probs = [], []
    for i, scores in enumerate(logits.split(Config.LABEL_SIZE_LIST)):
        if i == len(masks) - 1:
            masks[i] = masks[i].view(-1, scores.numel())[actions[0]]
        if not masks[i].any():
            raise ValueError(f"No legal action for head {i}")
        p = scores.masked_fill(masks[i] == 0, -torch.inf).softmax(0)
        actions.append(torch.multinomial(p, 1).item())
        probs.append(p)
    return actions, probs, torch.cat(masks)


@torch.no_grad()
def collect(model, request):
    model.eval()
    model.lstm_time_steps = 1
    hidden = cell = torch.zeros(1, Config.LSTM_UNIT_SIZE)
    state = request("reset")
    rows, rewards, values, initial = [], [], [], []
    while not state["done"]:
        if len(rows) % Config.LSTM_TIME_STEPS == 0:
            initial.append((hidden, cell))
        features = torch.tensor(state["features"], dtype=torch.float32).view(1, model.feature_dim)
        legal = torch.tensor(state["legal"], dtype=torch.float32)
        logits, value, cell, hidden = model([features, legal, (hidden, cell)], inference=True)
        hidden, cell = hidden.squeeze(0), cell.squeeze(0)
        action, probs, mask = sample(logits[0], legal)
        weights = state["weights"][str(action[0])]
        # Order follows the upstream learner's DATA_SPLIT_SHAPE.
        rows.append(torch.cat([
            features[0], mask, torch.zeros(2), torch.tensor(action), *probs,
            torch.tensor(weights), torch.ones(1),
        ]))
        values.append(value.item())
        state = request(action)
        rewards.append(state["reward"])

    if not rows:
        raise RuntimeError("Gamecore returned an empty episode")
    advantage = next_value = 0.0
    offset = Config.DATA_SPLIT_SHAPE[0]
    for i in reversed(range(len(rows))):
        delta = rewards[i] + Config.GAMMA * next_value - values[i]
        advantage = delta + Config.GAMMA * Config.LAMDA * advantage
        rows[i][offset] = advantage + values[i]
        rows[i][offset + 1] = advantage
        next_value = values[i]
    return torch.stack(rows), initial, sum(rewards)


def update(model, optimizer, rows, initial):
    model.train()
    device = next(model.parameters()).device
    steps = Config.LSTM_TIME_STEPS
    # Keep recurrent sequences intact. Train the last short sequence separately
    # because the upstream value loss includes every frame, even padded ones.
    chunks = list(rows.split(steps))
    full = len(rows) // steps
    groups = [range(i, min(i + 32, full)) for i in range(0, full, 32)]
    if len(chunks) > full:
        groups.append(range(full, full + 1))
    for group in groups:
        model.lstm_time_steps = len(chunks[group[0]])
        data = torch.cat([chunks[i] for i in group]).to(device)
        fields = list(data.split(Config.DATA_SPLIT_SHAPE[:-2], dim=1))
        h, c = (torch.cat(part).to(device) for part in zip(*(initial[i] for i in group)))
        features = fields[0][:, :model.feature_dim]
        batch = (fields + [c, h], [features, fields[0][:, model.feature_dim:], (h, c)])
        loss, _ = model.compute_loss(batch, model(batch))
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite PPO loss")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
        optimizer.step()
    return loss.item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-python", type=Path, default=Path(".venv/sdk/bin/python"))
    parser.add_argument("--output", type=Path, default=Path("runs/official"))
    parser.add_argument("--episodes", type=int, default=1)
    args = parser.parse_args()
    if args.episodes < 1 or not args.sdk_python.is_file():
        parser.error("Need a positive episode count and a working --sdk-python")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_num_threads(1)
    actor = Algorithm()
    learner = Algorithm().cuda()
    optimizer = torch.optim.Adam(learner.parameters(), lr=Config.INIT_LEARNING_RATE_START)
    with gamecore(args.sdk_python.absolute(), args.output) as request:
        for episode in range(1, args.episodes + 1):
            actor.load_state_dict(learner.state_dict())
            rows, initial, reward = collect(actor, request)
            loss = update(learner, optimizer, rows, initial)
            print(f"episode={episode} frames={len(rows)} return={reward:.3f} last_loss={loss:.4f}")
            torch.save(learner.state_dict(), args.output / "policy.pt")


if __name__ == "__main__":
    main()
