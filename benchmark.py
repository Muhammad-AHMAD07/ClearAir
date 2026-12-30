"""Speed at each resolution, and steadiness on a real clip.

  python benchmark.py            speed only
  python benchmark.py clip.mp4   also compares flicker with the classic method
"""
import sys
import time

import cv2
import numpy as np

from clearair import Dehazer, baselines, synthetic
from clearair.worker import shrink


def speed():
    rng = np.random.default_rng(0)
    print("| Resolution | ClearAir | Classic Dark Channel Prior |\n|---|---|---|")
    for width, height in ((854, 480), (1280, 720), (1920, 1080)):
        clear = cv2.resize(rng.integers(0, 255, (18, 32, 3), np.uint8), (width, height))
        depth = np.linspace(60, 3, height, dtype=np.float32)[:, None].repeat(width, 1)
        frame = synthetic.add_haze(clear, depth, "fog", 0.6)
        dehazer, cells = Dehazer(), []
        for method in (lambda f: dehazer.process(f), baselines.dark_channel_prior):
            times = []
            for _ in range(25):
                start = time.perf_counter()
                method(frame)
                times.append((time.perf_counter() - start) * 1000)
            ms = float(np.median(times))
            cells.append(f"{ms:.0f} ms ({1000 / ms:.0f} fps)")
        print(f"| {width} x {height} | {cells[0]} | {cells[1]} |")


def flicker(path):
    """Mean jump in overall brightness from one frame to the next, in grey levels of 255."""
    capture, dehazer, rows = cv2.VideoCapture(path), Dehazer(), []
    while len(rows) < 100:
        ok, frame = capture.read()
        if not ok:
            break
        frame = shrink(frame, 480)
        images = frame, dehazer.process(frame).image, baselines.dark_channel_prior(frame)
        rows.append([cv2.cvtColor(i, cv2.COLOR_BGR2GRAY).mean() for i in images])
    jumps = np.abs(np.diff(rows, axis=0)).mean(axis=0)
    print(f"{path}: original {jumps[0]:.2f}, ClearAir {jumps[1]:.2f}, classic {jumps[2]:.2f}")


if __name__ == "__main__":
    speed()
    for clip in sys.argv[1:]:
        flicker(clip)
