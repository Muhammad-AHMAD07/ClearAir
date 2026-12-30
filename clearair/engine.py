"""Real-time haze removal for video.

Haze model:   I = J * t + A * (1 - t)
    I  what the camera sees          J  the clear scene we want
    A  airlight, the haze colour     t  transmission, 1 = clear, 0 = opaque

Everything expensive (A and t) is estimated on a small copy of the frame. The
small transmission map is brought back to full size with a fast guided filter,
so it follows the edges of the full-size picture and leaves no halos.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

SMOG_WARMTH = 0.06  # airlight warmth (R - B, scaled by brightness) that counts as smog


LUMA = np.array([0.114, 0.587, 0.299], np.float32)  # BGR weights
SKY_TRANSMISSION = 0.60  # gentlest correction, used on plain sky
PLAIN_TRANSMISSION = 0.50  # used where there is no detail at all


@dataclass
class Settings:
    haze_type: str = "auto"      # "auto", "fog" or "smog"
    strength: float = 0.95       # share of the haze to remove, 0..1
    brighten: float = 1.0        # lift for results that turn out dark, 0..1
    contrast: float = 0.35       # blend of local contrast (CLAHE), 0..1
    sharpen: float = 0.30        # 0..1
    denoise: bool = True
    min_transmission: float = 0.20  # caps the correction at 1 / 0.20 = 5x
    smoothing: float = 0.80      # how much of the previous haze map to keep, 0..1
    map_width: int = 320         # width of the small copy used for estimation


@dataclass
class Result:
    image: np.ndarray            # cleared frame, BGR uint8
    transmission: np.ndarray     # full-size float32 map, 1 = clear air
    airlight: np.ndarray         # BGR, 0..1
    haze_type: str               # "fog" or "smog", after auto detection
    haze_level: float            # mean haze density, 0..1
    milliseconds: float


def dark_channel(image: np.ndarray, patch: int) -> np.ndarray:
    """Darkest colour value in the neighbourhood of each pixel."""
    b, g, r = cv2.split(image)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    return cv2.erode(cv2.min(cv2.min(b, g), r), kernel)


def estimate_airlight(small: np.ndarray) -> np.ndarray:
    """Colour of the haze: a bright pixel among those with the brightest dark channel.

    The wide patch ignores small bright things such as headlights and road paint.
    """
    dark = dark_channel(small, 15).ravel()
    count = max(dark.size // 500, 1)
    index = np.argpartition(dark, -count)[-count:]
    return np.clip(np.percentile(small.reshape(-1, 3)[index], 90, axis=0), 0.05, 1.0).astype(np.float32)


def classify(airlight: np.ndarray) -> str:
    """Fog scatters all colours alike (grey-white). Smog is yellow-brown."""
    blue, _, red = airlight
    return "smog" if (red - blue) / float(airlight.max()) > SMOG_WARMTH else "fog"


def guided_coefficients(guide: np.ndarray, target: np.ndarray, radius: int, eps: float):
    """Linear model target = a * guide + b in each window (He et al., 2013)."""
    size = (2 * radius + 1, 2 * radius + 1)
    mean_g = cv2.blur(guide, size)
    mean_t = cv2.blur(target, size)
    var = cv2.blur(guide * guide, size) - mean_g * mean_g
    cov = cv2.blur(guide * target, size) - mean_g * mean_t
    a = cov / (var + eps)
    b = mean_t - a * mean_g
    return cv2.blur(a, size), cv2.blur(b, size)


class Dehazer:
    """Clears frames one at a time and keeps the haze estimate steady between them."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.reset()

    def reset(self) -> None:
        """Forget earlier frames. Call this when the video source changes."""
        self._airlight = None
        self._transmission = None
        self._gray = None
        self._light = None
        self._density = None
        self._gamma = 1.0

    def process(self, frame: np.ndarray) -> Result:
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8 \
                or min(frame.shape[:2]) < 8:
            raise ValueError("frame must be a BGR uint8 image of at least 8 x 8 pixels")
        start = time.perf_counter()
        s = self.settings
        height, width = frame.shape[:2]

        scale = min(1.0, s.map_width / max(height, width))
        small_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        small8 = cv2.resize(frame, small_size, interpolation=cv2.INTER_AREA)
        small = small8.astype(np.float32) / 255.0
        small_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        keep = self._memory(small_gray)
        airlight = self._smooth_airlight(estimate_airlight(small), keep)
        haze_type = classify(airlight) if s.haze_type == "auto" else s.haze_type
        t_small, density = self._transmission_map(small, airlight, keep)
        self._gray = small_gray

        light = cv2.resize(self._local_light(small_gray, t_small, airlight, keep), (width, height))

        a, b = guided_coefficients(small_gray, t_small, radius=10, eps=1e-3)
        full = (width, height)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        t = cv2.multiply(cv2.resize(a, full), gray, scale=1 / 255.0, dtype=cv2.CV_32F)
        t = cv2.add(t, cv2.resize(b, full))
        t = cv2.min(cv2.max(t, s.min_transmission), 1.0)

        source = cv2.bilateralFilter(frame, 5, 12, 2) if s.denoise else frame
        image = self._recover(source, t, airlight, light, cv2.resize(density, full), haze_type)
        image = self._finish(image, t, keep is None)

        elapsed = (time.perf_counter() - start) * 1000
        return Result(image, t, airlight, haze_type, float(density.mean()), elapsed)

    def _memory(self, gray: np.ndarray):
        """Per-pixel weight for the previous frame: high where still, low where moving."""
        if self._gray is None or self._gray.shape != gray.shape:
            return None
        change = cv2.absdiff(gray, self._gray)
        if float(change.mean()) > 0.15:  # a cut to another scene
            return None
        return self.settings.smoothing * np.exp(-cv2.blur(change, (5, 5)) / 0.05)

    def _smooth_airlight(self, airlight: np.ndarray, keep) -> np.ndarray:
        if keep is not None and self._airlight is not None:
            airlight = 0.95 * self._airlight + 0.05 * airlight
        self._airlight = airlight.astype(np.float32)
        return self._airlight

    def _transmission_map(self, small: np.ndarray, airlight: np.ndarray, keep):
        """Transmission to use for recovery, and the haze density before any capping."""
        s = self.settings
        density = np.clip(s.strength * dark_channel(small / airlight, 5), 0, 1)
        t = 1.0 - density
        # Sky breaks the dark channel assumption: pushing it hard only amplifies
        # compression bands. Smooth areas close to the haze colour get a gentler cap,
        # and so does any area with no visible detail to bring out.
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        mean = cv2.blur(gray, (15, 15))
        spread = np.sqrt(np.maximum(cv2.blur(gray * gray, (15, 15)) - mean * mean, 0))
        distance = cv2.blur(np.abs(small - airlight).max(axis=2), (15, 15))
        sky = np.exp(-((spread / 0.02) ** 2) - (distance / 0.12) ** 2)
        plain = np.exp(-((spread / 0.012) ** 2))
        t = np.maximum(t, np.maximum(SKY_TRANSMISSION * sky, PLAIN_TRANSMISSION * plain))
        t = np.clip(t, s.min_transmission, 1.0).astype(np.float32)
        if keep is not None and self._transmission is not None:
            t = (keep * self._transmission + (1 - keep) * t).astype(np.float32)
        self._transmission = t
        density = cv2.blur(density, (15, 15))
        if keep is not None and self._density is not None:
            density = (keep * self._density + (1 - keep) * density).astype(np.float32)
        self._density = density
        return t, density

    def _local_light(self, gray, t, airlight, keep) -> np.ndarray:
        """Brightness of the haze in each area, relative to the airlight (0.6..1).

        Haze is rarely lit evenly: it is brighter overhead than at the horizon, and
        at night it glows around lamps. One global A turns that slope into a dark
        band, so A follows the slope, but only where the haze is thick.
        """
        level = float(airlight @ LUMA)
        bright = cv2.dilate(gray, np.ones((15, 15), np.uint8))
        relative = np.clip(cv2.blur(bright, (31, 31)) / level, 0.6, 1.0)
        thick = np.clip((0.40 - cv2.blur(t, (15, 15))) / 0.20, 0.0, 1.0)
        light = cv2.blur(1.0 - thick * (1.0 - relative), (31, 31)).astype(np.float32)
        if keep is not None and self._light is not None:
            light = 0.9 * self._light + 0.1 * light
        self._light = light
        return light

    @staticmethod
    def _recover(frame, t, airlight, light, density, haze_type) -> np.ndarray:
        """J = (I - A) / t + A with A scaled by the local light, plus a colour fix for haze that could not be removed.

        Subtracting the coloured A already removes the tint from what we recover.
        The leftover haze keeps its yellow cast, so it is moved towards neutral
        grey in proportion to haze density. Nearby objects keep their own colour.
        """
        neutral = float(airlight @ LUMA)
        amount = 1.0 if haze_type == "smog" else 0.3
        gain = cv2.divide(1.0, t)
        channels = []
        for channel, a in zip(cv2.split(frame), airlight * 255.0):
            tint = amount * (neutral * 255.0 - float(a))
            local = cv2.multiply(light, float(a))
            out = cv2.multiply(cv2.subtract(channel, local, dtype=cv2.CV_32F), gain)
            out = cv2.add(out, cv2.addWeighted(local, 1.0, density, tint, 0))
            channels.append(cv2.convertScaleAbs(cv2.max(out, 0.0)))
        return cv2.merge(channels)

    def _finish(self, image: np.ndarray, t: np.ndarray, first: bool) -> np.ndarray:
        """Brightness, local contrast and sharpening on luma; colour noise control."""
        s = self.settings
        y, cr, cb = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb))

        # Removing haze removes light, so lift dark results towards a mid tone.
        mean = float(np.clip(y[::8, ::8].mean() / 255.0, 0.05, 0.95))
        gamma = float(np.clip(np.log(0.42) / np.log(mean), 0.65, 1.0))
        gamma = 1.0 + s.brighten * (gamma - 1.0)
        self._gamma = gamma if first else 0.9 * self._gamma + 0.1 * gamma
        curve = 255.0 * (np.arange(256) / 255.0) ** self._gamma
        y = cv2.LUT(y, curve.astype(np.uint8))

        if s.contrast > 0:
            y = cv2.addWeighted(self._clahe.apply(y), s.contrast, y, 1 - s.contrast, 0)
        if s.sharpen > 0:
            y = cv2.addWeighted(y, 1 + s.sharpen, cv2.GaussianBlur(y, (0, 0), 1.5), -s.sharpen, 0)

        # In dense haze the camera records almost no true colour. Amplifying it
        # gives purple and green blotches, so colour gain is limited there.
        keep = cv2.min(cv2.multiply(t, 2.0), 1.0)
        cr, cb = (
            cv2.convertScaleAbs(cv2.add(cv2.multiply(cv2.subtract(c, 128, dtype=cv2.CV_32F), keep), 128))
            for c in (cr, cb)
        )
        return cv2.cvtColor(cv2.merge((y, cr, cb)), cv2.COLOR_YCrCb2BGR)
