"""Score every method, on your own hazy/clear pairs or on DIODE photos with added haze.

  python evaluate.py --pairs hazy_folder clear_folder   (same file names in both)
  python evaluate.py --diode folder                     (*.png, *_depth.npy, *_depth_mask.npy)
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from clearair import Dehazer, Settings, baselines, metrics, synthetic

METHODS = {
    "No processing": lambda i: i,
    "Histogram equalisation": baselines.histogram_equalisation,
    "CLAHE": baselines.clahe,
    "Dark Channel Prior (classic)": baselines.dark_channel_prior,
    "ClearAir, haze removal only": lambda i: Dehazer(Settings(brighten=0, contrast=0, sharpen=0)).process(i).image,
    "ClearAir, default look": lambda i: Dehazer().process(i).image,
}


def diode_pairs(folder):
    for path in sorted(Path(folder).glob("*.png")):
        stem = str(path)[:-4]
        clear = cv2.imread(str(path))
        valid = np.load(stem + "_depth_mask.npy") > 0
        if valid.mean() < 0.4:
            continue
        depth = synthetic.fill_depth(np.load(stem + "_depth.npy").squeeze(), valid)
        for kind in ("fog", "smog"):
            for density in (0.5, 0.75):
                yield f"{kind} {density:.0%}", synthetic.add_haze(clear, depth, kind, density), clear


def folder_pairs(hazy, clear):
    for path in sorted(Path(hazy).iterdir()):
        a, b = cv2.imread(str(path)), cv2.imread(str(Path(clear) / path.name))
        if a is None or b is None or a.shape != b.shape:
            print(f"skipped {path.name}: no clear image of the same name and size")
            continue
        yield "pairs", a, b


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--diode")
    source.add_argument("--pairs", nargs=2, metavar=("HAZY", "CLEAR"))
    args = parser.parse_args()

    scores = {}
    for group, hazy, clear in diode_pairs(args.diode) if args.diode else folder_pairs(*args.pairs):
        for name, method in METHODS.items():
            start = time.perf_counter()
            out = method(hazy)
            ms = (time.perf_counter() - start) * 1000
            scores.setdefault(group, {}).setdefault(name, []).append(
                (metrics.psnr(out, clear), metrics.ssim(out, clear), ms))
    if not scores:
        raise SystemExit("No image pairs found.")
    for group, table in scores.items():
        print(f"\n{group} ({len(table['CLAHE'])} images)\n\n| Method | PSNR (dB) | SSIM | ms |\n|---|---|---|---|")
        for name, rows in table.items():
            p, q, ms = np.mean(rows, axis=0)
            print(f"| {name} | {p:.2f} | {q:.3f} | {ms:.0f} |")


if __name__ == "__main__":
    main()
