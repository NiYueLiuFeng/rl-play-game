"""Android SDK Platform-Tools adapter for a landscape 1v1 test device."""
import argparse
from io import BytesIO
from pathlib import Path
import subprocess
from typing import Protocol

from PIL import Image


class Phone(Protocol):
    def capture(self) -> Image.Image: ...
    def gesture(self, coords: list[float]) -> None: ...


class Android:
    def __init__(self, serial: str):
        self.serial = serial
        self.size = None

    def _adb(self, *args):
        try:
            return subprocess.run(
                ["adb", "-s", self.serial, *args],
                stdout=subprocess.PIPE, check=True, timeout=10,
            ).stdout
        except FileNotFoundError:
            raise SystemExit("Install Android SDK Platform-Tools and put adb on PATH")

    def capture(self):
        data = self._adb("exec-out", "screencap", "-p")
        with Image.open(BytesIO(data), formats=["PNG"]) as image:
            if image.width <= image.height:
                raise ValueError("Expected a landscape game screen")
            if self.size and image.size != self.size:
                raise ValueError("Display size changed. Check control calibration.")
            self.size = image.size
            return image.convert("RGB")

    def gesture(self, coords):
        if not coords:
            return
        if not self.size:
            raise RuntimeError("Capture a frame before issuing a gesture")
        if len(coords) not in (2, 4) or not all(0 <= x <= 1 for x in coords):
            raise ValueError("Expected one or two normalized (x, y) points")
        pixels = [str(round(x * (self.size[i % 2] - 1))) for i, x in enumerate(coords)]
        if len(pixels) == 2:
            self._adb("shell", "input", "tap", *pixels)
        else:
            self._adb("shell", "input", "swipe", *pixels, "180")


class LiveAndroid(Android):
    def __enter__(self):
        from .live import frames, video_command
        self.stream = frames(video_command(self.serial))
        return self

    def __exit__(self, *exc):
        self.stream.close()

    def capture(self):
        frame = next(self.stream)
        if frame.width <= frame.height:
            raise ValueError("Expected a landscape game screen")
        size = frame.width, frame.height
        if self.size and size != self.size:
            raise ValueError("Display size changed. Check control calibration.")
        self.size = size
        return frame.to_image()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/vision/screen.png"))
    args = parser.parse_args()
    frame = Android(args.serial).capture()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.save(args.output)
    print(args.output, frame.size)
