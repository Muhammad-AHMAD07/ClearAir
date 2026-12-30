"""Adds physically modelled fog or smog to a clear photo with known depth."""
import cv2
import numpy as np

HAZE_COLOURS = {  # BGR airlight, 0..1
    "fog": (0.90, 0.90, 0.90),
    "smog": (0.62, 0.76, 0.86),
}


def fill_depth(depth, valid):
    """Fill gaps in a laser scan. Small gaps copy a neighbour, large ones are sky."""
    depth = np.where(valid, depth, 0).astype(np.float32)
    distance, labels = cv2.distanceTransformWithLabels(
        (~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lookup = np.zeros(labels.max() + 1, np.float32)
    lookup[labels[valid]] = depth[valid]
    far = max(float(depth.max()), 1.0) * 2
    return np.where(distance <= 25, lookup[labels], far)


def add_haze(clear, depth, kind, density, noise=1.5, seed=0):
    """I = J * t + A * (1 - t), t = exp(-beta * depth), plus camera noise.

    density is the share of light lost at the median depth, 0..1.
    """
    beta = -np.log(1 - density) / max(float(np.median(depth)), 1e-3)
    t = np.exp(-beta * depth)[..., None]
    airlight = np.array(HAZE_COLOURS[kind]) * 255.0
    hazy = clear * t + airlight * (1 - t)
    hazy += np.random.default_rng(seed).normal(0, noise, clear.shape)
    return np.clip(hazy, 0, 255).astype(np.uint8)
