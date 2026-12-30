import numpy as np
import pytest

from clearair import Dehazer, Settings, metrics, synthetic
from clearair.engine import classify


def scene(seed=1):
    """A textured scene whose depth grows from the bottom to the top of the frame."""
    rng = np.random.default_rng(seed)
    blocks = rng.integers(10, 200, (18, 32, 3)).astype(np.uint8)
    clear = np.kron(blocks, np.ones((20, 20, 1), np.uint8))
    depth = np.linspace(60, 3, 360, dtype=np.float32)[:, None].repeat(640, 1)
    return clear, depth


@pytest.mark.parametrize("kind", ["fog", "smog"])
def test_result_is_closer_to_the_clear_scene(kind):
    clear, depth = scene()
    hazy = synthetic.add_haze(clear, depth, kind, 0.6)
    out = Dehazer().process(hazy).image
    assert metrics.psnr(out, clear) > metrics.psnr(hazy, clear) + 2
    assert metrics.ssim(out, clear) > metrics.ssim(hazy, clear)


@pytest.mark.parametrize("kind", ["fog", "smog"])
def test_detects_haze_type(kind):
    hazy = synthetic.add_haze(*scene(), kind, 0.6)
    assert Dehazer().process(hazy).haze_type == kind


def test_blue_dawn_haze_is_not_smog():
    assert classify(np.array([0.95, 0.75, 0.58], np.float32)) == "fog"


def test_chosen_haze_type_overrides_detection():
    hazy = synthetic.add_haze(*scene(), "fog", 0.6)
    assert Dehazer(Settings(haze_type="smog")).process(hazy).haze_type == "smog"


def test_smog_tint_is_removed_from_plain_haze():
    hazy = synthetic.add_haze(*scene(), "smog", 0.9)
    out = Dehazer().process(hazy).image
    warmth = lambda i: float(i[:60, :, 2].mean() - i[:60, :, 0].mean())
    assert abs(warmth(out)) < 0.35 * warmth(hazy)


def test_haze_map_is_denser_far_away():
    result = Dehazer().process(synthetic.add_haze(*scene(), "fog", 0.6))
    assert result.transmission[:80].mean() < result.transmission[-80:].mean() - 0.2


def test_smoothing_reduces_flicker():
    clear, depth = scene()
    frames = [synthetic.add_haze(clear, depth, "fog", 0.6 + 0.05 * (i % 2), seed=i) for i in range(12)]

    def flicker(smoothing):
        dehazer = Dehazer(Settings(smoothing=smoothing))
        maps = [dehazer.process(f).transmission for f in frames][4:]
        return np.mean([np.abs(a - b).mean() for a, b in zip(maps, maps[1:])])

    assert flicker(0.8) < 0.6 * flicker(0.0)


def test_scene_cut_forgets_the_old_scene():
    first = np.full((360, 640, 3), 20, np.uint8)
    second = synthetic.add_haze(*scene(), "fog", 0.6)
    dehazer = Dehazer()
    dehazer.process(first)
    np.testing.assert_array_equal(dehazer.process(second).image, Dehazer().process(second).image)


@pytest.mark.parametrize("shape", [(8, 8, 3), (9, 500, 3), (1080, 600, 3), (99, 101, 3)])
@pytest.mark.parametrize("value", [0, 128, 255])
def test_odd_sizes_and_flat_frames(shape, value):
    result = Dehazer().process(np.full(shape, value, np.uint8))
    assert result.image.shape == shape and result.image.dtype == np.uint8
    assert np.isfinite(result.transmission).all()


def test_size_change_between_frames():
    dehazer = Dehazer()
    for shape in ((360, 640, 3), (640, 360, 3)):
        assert dehazer.process(np.full(shape, 90, np.uint8)).image.shape == shape


@pytest.mark.parametrize("bad", [None, np.zeros((50, 50), np.uint8), np.zeros((50, 50, 3), np.float32), np.zeros((1, 1, 3), np.uint8)])
def test_rejects_wrong_input(bad):
    with pytest.raises(ValueError):
        Dehazer().process(bad)
