"""Standard methods to compare against. All take and return a BGR uint8 image."""
import cv2
import numpy as np

from .engine import dark_channel, guided_coefficients


def histogram_equalisation(image):
    y, cr, cb = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb))
    return cv2.cvtColor(cv2.merge((cv2.equalizeHist(y), cr, cb)), cv2.COLOR_YCrCb2BGR)


def clahe(image):
    y, cr, cb = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb))
    y = cv2.createCLAHE(2.0, (8, 8)).apply(y)
    return cv2.cvtColor(cv2.merge((y, cr, cb)), cv2.COLOR_YCrCb2BGR)


def dark_channel_prior(image, omega=0.95, floor=0.1, patch=15, radius=40):
    """He, Sun and Tang (2009) at full size with the paper's constants.

    The haze map is refined with a guided filter instead of the original matting.
    """
    scene = image.astype(np.float32) / 255.0
    dark = dark_channel(scene, patch).ravel()
    count = max(dark.size // 1000, 1)
    index = np.argpartition(dark, -count)[-count:]
    pixels = scene.reshape(-1, 3)
    airlight = np.maximum(pixels[index[np.argmax(pixels[index].sum(axis=1))]], 0.05)
    t = 1 - omega * dark_channel(scene / airlight, patch)
    gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
    a, b = guided_coefficients(gray, t, radius, 1e-3)
    t = np.maximum(a * gray + b, floor)[..., None]
    return (np.clip((scene - airlight) / t + airlight, 0, 1) * 255).astype(np.uint8)
