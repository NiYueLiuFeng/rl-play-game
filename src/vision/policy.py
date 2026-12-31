"""Bootstrap a 1v1 visual policy from labelled PNG frames and run on a host PC."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .phone import LiveAndroid, Phone


def encode(frame):
    pixels = np.array(frame.convert("RGB").resize((192, 96)), dtype=np.float32)
    return torch.from_numpy(pixels).permute(2, 0, 1) / 255.0


class Frames(Dataset):
    def __init__(self, root):
        self.files = sorted(root.glob("*/*.png"))
        self.labels = sorted({p.parent.name for p in self.files})
        if len(self.labels) < 2:
            raise ValueError("Expected at least two classes at DATA/action/*.png")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        with Image.open(path) as frame:
            return encode(frame), self.labels.index(path.parent.name)


def network(classes):
    return nn.Sequential(
        nn.Conv2d(3, 16, 5, stride=3), nn.ReLU(),
        nn.Conv2d(16, 32, 3, stride=2), nn.ReLU(),
        nn.Conv2d(32, 64, 3, stride=2), nn.ReLU(),
        nn.AdaptiveAvgPool2d((3, 6)), nn.Flatten(), nn.Linear(64 * 3 * 6, classes),
    )


def train(data, output, epochs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")
    frames = Frames(data)
    loader = DataLoader(frames, batch_size=32, shuffle=True)
    model = network(len(frames.labels)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(epochs):
        total = 0.0
        for images, labels in loader:
            loss = nn.functional.cross_entropy(model(images.to(device)), labels.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(labels)
        print(f"epoch={epoch + 1} loss={total / len(frames):.4f}")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"labels": frames.labels, "model": model.state_dict()}, output)


@torch.inference_mode()
def play(phone: Phone, checkpoint, steps, controls=None):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    labels = saved["labels"]
    model = network(len(labels)).eval()
    model.load_state_dict(saved["model"])
    if controls is not None and not set(labels).issubset(controls):
        raise ValueError("Every model action needs a calibrated gesture")
    for _ in range(steps):
        scores = model(encode(phone.capture()).unsqueeze(0))
        action = labels[scores.argmax().item()]
        print(action, flush=True)
        if controls is not None:
            phone.gesture(controls[action])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "play"])
    parser.add_argument("--model", type=Path, default=Path("runs/vision/policy.pt"))
    parser.add_argument("--data", type=Path, default=Path("runs/vision/demos"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--serial")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--execute", type=Path, metavar="CONTROLS_JSON",
                        help="Send gestures using a calibrated layout. Default: preview only.")
    args = parser.parse_args()
    if args.steps < 1 or args.epochs < 1:
        parser.error("steps and epochs must be positive")
    if args.mode == "train":
        train(args.data, args.model, args.epochs)
    else:
        if not args.serial:
            parser.error("play requires --serial")
        controls = json.loads(args.execute.read_text()) if args.execute else None
        with LiveAndroid(args.serial) as phone:
            play(phone, args.model, args.steps, controls)


if __name__ == "__main__":
    main()
