import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from clearair.app import Window


@pytest.fixture
def window(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    window = Window()
    monkeypatch.setattr(window, "output_path", lambda ext: tmp_path / f"out{ext}")
    window.show()
    yield window
    window.close()


@pytest.fixture
def clip(tmp_path):
    path = str(tmp_path / "clip.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 240))
    for i in range(30):
        frame = np.full((240, 320, 3), 180, np.uint8)
        cv2.rectangle(frame, (i * 5, 80), (i * 5 + 60, 160), (60, 90, 120), -1)
        writer.write(frame)
    writer.release()
    return path


def pause(seconds):
    """Let the window run. QTest.qWait would hold the lock the video thread needs."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.005)


def wait(condition, seconds=8):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        pause(0.02)


def test_plays_and_loops_a_video(window, clip):
    count = []
    window.start(clip)
    window.worker.ready.connect(lambda *_: count.append(1))
    wait(lambda: len(count) > 40)  # longer than the clip, so it looped
    assert "detected" in window.status.text()


def test_records_a_playable_file(window, clip, tmp_path):
    window.start(clip)
    wait(lambda: window.record.isEnabled())
    window.record.click()
    wait(lambda: window.record.text() == "Stop")
    pause(0.5)
    window.record.click()
    wait(lambda: window.record.text() == "Record")
    saved = cv2.VideoCapture(str(tmp_path / "out.mp4"))
    assert saved.get(cv2.CAP_PROP_FRAME_COUNT) > 5
    assert "Saved" in window.status.text()


def test_photo_responds_to_settings_and_saves(window, tmp_path):
    path = tmp_path / "دھند.png"
    cv2.imencode(".png", np.random.default_rng(0).integers(90, 220, (240, 320, 3), np.uint8))[1].tofile(path)
    window.start(str(path))
    wait(lambda: window.last is not None)
    first = window.last[1].image
    window.sliders["strength"].setValue(0)
    wait(lambda: not np.array_equal(window.last[1].image, first))
    window.snapshot.click()
    assert cv2.imread(str(tmp_path / "out.png")).shape == (240, 640, 3)
    assert not window.record.isEnabled()


def test_divider_can_be_dragged(window, clip):
    window.start(clip)
    wait(lambda: window.last is not None)
    r = window.viewer.picture_rect()
    QTest.mousePress(window.viewer, Qt.LeftButton, pos=QPoint(int(r.x() + r.width() / 4), 200))
    assert window.viewer.split == pytest.approx(0.25, abs=0.02)


def test_pause_holds_the_picture(window, clip):
    window.start(clip)
    wait(lambda: window.pause.isEnabled())
    window.pause.click()
    pause(0.3)
    held = window.last[0]
    pause(0.3)
    assert window.last[0] is held


@pytest.mark.parametrize("source", ["missing.mp4", "missing.png", 3])
def test_missing_source_explains_itself(window, source):
    window.start(source)
    wait(lambda: "could not be opened" in window.status.text())
    assert window.worker is None and not window.snapshot.isEnabled()


def test_every_view_draws(window, clip):
    window.start(clip)
    wait(lambda: window.last is not None)
    for button in window.views.buttons():
        button.click()
        assert not window.grab().isNull()
