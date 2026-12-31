# /// script
# requires-python = ">=3.10"
# dependencies = ["av", "pygame-ce"]
# ///
"""Android live preview. Run with uv run src/vision/live.py."""
import argparse
from collections import deque
from pathlib import Path
import shutil
import subprocess
import threading
import time

import av
from contextlib import closing


def decode(pipe, latest, errors):
    try:
        codec = av.CodecContext.create("h264", "r")
        codec.thread_count = 1
        while chunk := pipe.read1(65536):
            for packet in codec.parse(chunk):
                latest.extend(codec.decode(packet))
    except Exception as exc:
        errors.append(exc)


def video_command(serial=None):
    local = Path(__file__).resolve().parents[2] / "runs/tools/platform-tools/adb.exe"
    adb = str(local) if local.exists() else shutil.which("adb")
    if not adb:
        raise SystemExit("Install Android Platform-Tools and add adb to PATH")
    device = ["-s", serial] if serial else []
    return [adb, *device, "exec-out", "screenrecord", "--output-format=h264",
            "--bit-rate", "6000000", "-"]


def frames(command, poll=None):
    """Keep only the newest decoded frame and renew timed-out recording sessions."""
    while True:
        latest = deque(maxlen=1)
        errors = []
        received = False
        with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
            worker = threading.Thread(target=decode, args=(process.stdout, latest, errors))
            worker.start()
            try:
                deadline = time.monotonic() + 12
                while worker.is_alive() or latest:
                    if poll and not poll():
                        return
                    if latest:
                        received = True
                        yield latest.pop()
                        deadline = time.monotonic() + 12
                    elif time.monotonic() > deadline:
                        raise TimeoutError("No video for 12 seconds. Check adb devices.")
                    else:
                        time.sleep(0.004)
                if not errors:
                    process.wait(timeout=3)
            finally:
                if process.poll() is None:
                    process.terminate()
                worker.join()
            if errors:
                raise errors[0]
            if process.wait() or not received:
                raise RuntimeError("Video stream failed. Check USB debugging and adb devices.")


def preview(command, limit):
    import pygame

    def running():
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q)
            ):
                return False
        return True

    pygame.display.init()
    window = None
    count = 0
    start = sample = time.monotonic()
    previous = 0
    try:
        with closing(frames(command, running)) as stream:
            for frame in stream:
                last = time.monotonic()
                if last - sample >= 1:
                    fps = (count - previous) / (last - sample)
                    pygame.display.set_caption(f"Android Live | {fps:.1f} FPS | Q / Esc to quit")
                    previous, sample = count, last
                size = frame.width, frame.height
                if window is None:
                    scale = min(1200 / frame.width, 720 / frame.height, 1)
                    window = pygame.display.set_mode(
                        tuple(round(n * scale) for n in size), pygame.RESIZABLE
                    )
                    pygame.display.set_caption("Android Live | Q / Esc to quit")
                pixels = frame.to_rgb()
                plane = pixels.planes[0]
                data = bytes(plane)
                stride = plane.line_size
                if stride != frame.width * 3:
                    data = b"".join(data[i:i + frame.width * 3]
                                    for i in range(0, stride * frame.height, stride))
                surface = pygame.image.frombuffer(data, size, "RGB")
                rect = surface.get_rect().fit(window.get_rect())
                window.fill("black")
                window.blit(pygame.transform.scale(surface, rect.size), rect)
                pygame.display.flip()
                count += 1
                if count == limit:
                    print(size, count, "frames in", round(last - start, 2), "seconds")
                    return
    finally:
        pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", help="Device ID when multiple phones are connected")
    parser.add_argument("--frames", type=int, default=0, help="Exit after N frames (default unlimited)")
    args = parser.parse_args()
    preview(video_command(args.serial), args.frames)
