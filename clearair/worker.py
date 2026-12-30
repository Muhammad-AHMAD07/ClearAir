"""Background thread: reads a camera, video, stream or photo and clears each frame."""
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import cv2
from PySide6.QtCore import QThread, Signal

from .engine import Dehazer, Settings

PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def open_capture(source):
    if isinstance(source, int):
        # DirectShow opens webcams much faster than the Windows default.
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        capture = cv2.VideoCapture(source, backend)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return capture
    return cv2.VideoCapture(str(source))


def shrink(frame, max_height):
    """Limit the shorter side, so portrait phone clips get the same treatment."""
    short = min(frame.shape[:2])
    if short <= max_height:
        return frame
    scale = max_height / short
    return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


class Worker(QThread):
    ready = Signal(object, object, float)   # original frame, Result, frames per second
    failed = Signal(str)
    recording = Signal(str)                 # path while recording, "" once stopped

    def __init__(self, source, settings: Settings, max_height=720, parent=None):
        super().__init__(parent)
        self.source = source
        self._settings = settings
        self._max_height = max_height
        self._running = True
        self._paused = False
        self._record_to = None
        self._changed = True
        self._drawn = threading.Event()
        self._drawn.set()

    # Called from the window's thread.
    def update(self, settings: Settings, max_height: int):
        self._settings, self._max_height, self._changed = replace(settings), max_height, True

    def set_paused(self, paused: bool):
        self._paused = paused

    def record(self, path):
        self._record_to = path

    def frame_drawn(self):
        self._drawn.set()

    def stop(self):
        self._running = False
        self._drawn.set()
        self.wait()

    def run(self):
        try:
            photo = isinstance(self.source, (str, Path)) and Path(self.source).suffix.lower() in PHOTO_TYPES
            self._run_photo() if photo else self._run_video()
        except Exception as error:  # a crash here would otherwise freeze the picture silently
            self.failed.emit(f"Processing stopped: {error}")

    def _run_photo(self):
        import numpy as np
        try:  # imread cannot open non-English Windows paths, this can
            frame = cv2.imdecode(np.fromfile(self.source, np.uint8), cv2.IMREAD_COLOR)
        except (OSError, cv2.error):
            frame = None
        if frame is None:
            self.failed.emit("That photo could not be opened.")
            return
        while self._running:
            if self._changed:
                self._changed = False
                small = shrink(frame, self._max_height)
                self.ready.emit(small, Dehazer(self._settings).process(small), 0.0)
            self.msleep(30)

    def _run_video(self):
        capture = open_capture(self.source)
        if not capture.isOpened():
            what = "The camera" if isinstance(self.source, int) else "That video"
            self.failed.emit(f"{what} could not be opened. Check that no other app is using it.")
            return
        is_file = isinstance(self.source, (str, Path)) and "://" not in str(self.source)
        rate = capture.get(cv2.CAP_PROP_FPS)
        rate = rate if 1 <= rate <= 120 else 30.0
        dehazer = Dehazer(self._settings)
        writer, writer_size, writer_path = None, None, None
        fps, last, due, frame = 0.0, time.perf_counter(), time.perf_counter(), None
        try:
            while self._running:
                if self._paused and frame is not None and not self._changed:
                    self.msleep(20)
                    last = due = time.perf_counter()
                    continue
                if not (self._paused and frame is not None):
                    ok, new = capture.read()
                    if not ok:
                        if is_file and frame is not None:  # loop the clip
                            capture.release()
                            capture = open_capture(self.source)
                            dehazer.reset()
                            self._record_to = None  # one pass of the clip is enough
                            frame = None
                            continue
                        self.failed.emit("The video source stopped sending pictures.")
                        return
                    frame = new
                self._changed = False
                dehazer.settings = self._settings
                small = shrink(frame, self._max_height)
                result = dehazer.process(small)

                if self._record_to != writer_path or (writer and writer_size != small.shape[:2]):
                    if writer:
                        writer.release()
                        writer = None
                        if self._record_to == writer_path:  # picture size changed mid-recording
                            self._record_to = None
                    writer_path = self._record_to
                    if writer_path:
                        writer_size = small.shape[:2]
                        writer = cv2.VideoWriter(writer_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                                 rate if is_file else max(fps, 5.0), writer_size[::-1])
                        if not writer.isOpened():
                            writer = writer_path = self._record_to = None
                            self.failed.emit("The recording could not be started in that folder.")
                    self.recording.emit(writer_path or "")
                if writer and not self._paused:
                    writer.write(result.image)

                now = time.perf_counter()
                fps = 1 / (now - last) if fps == 0 else 0.9 * fps + 0.1 / max(now - last, 1e-6)
                last = now
                if self._drawn.is_set():  # never queue frames the window has no time to draw
                    self._drawn.clear()
                    self.ready.emit(small, result, fps)

                if is_file and not self._paused:
                    due += 1 / rate
                    behind = time.perf_counter() - due
                    if behind < 0:
                        self.msleep(int(-behind * 1000))
                    elif not writer:  # too slow for this clip: skip frames, stay in real time
                        for _ in range(int(behind * rate)):
                            capture.grab()
                            due += 1 / rate
                    else:
                        due = time.perf_counter()
        finally:
            if writer:
                writer.release()
                self.recording.emit("")
            capture.release()
