"""The ClearAir window."""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout,
    QInputDialog, QLabel, QMainWindow, QPushButton, QSizePolicy, QSlider, QVBoxLayout, QWidget)

from .engine import Settings
from .worker import PHOTO_TYPES, Worker

STYLE = """
* { font-family: "Segoe UI", "Noto Sans", sans-serif; font-size: 13px; color: #e6eaed; }
QMainWindow, #panel { background: #1b2126; }
#panel { border-left: 1px solid #2e373e; }
QLabel#heading { font-size: 14px; font-weight: 600; padding-top: 10px; }
QLabel#quiet, QLabel#status { color: #a3b0b8; }
QLabel#number { font-size: 24px; font-weight: 600; }
QPushButton, QComboBox { background: #2b343b; border: 1px solid #3c4850; border-radius: 5px; padding: 7px 10px; }
QPushButton:hover, QComboBox:hover { background: #35404a; }
QPushButton:focus, QComboBox:focus, QSlider:focus, QCheckBox:focus { border: 1px solid #f2b84b; }
QPushButton:checked { background: #f2b84b; color: #1b2126; border-color: #f2b84b; }
QPushButton:disabled { color: #6d7a83; background: #222a30; }
QComboBox QAbstractItemView { background: #2b343b; selection-background-color: #46545e; }
QSlider { border: 1px solid transparent; }
QSlider::groove:horizontal { height: 4px; background: #3c4850; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #f2b84b; border-radius: 2px; }
QSlider::handle:horizontal { background: #e6eaed; width: 14px; margin: -5px 0; border-radius: 7px; }
"""


def to_qimage(bgr):
    height, width = bgr.shape[:2]
    return QImage(bgr.data, width, height, bgr.strides[0], QImage.Format_BGR888).copy()


def haze_map(transmission):
    """Haze density as colour: dark = clear air, bright = thick haze."""
    return cv2.applyColorMap(((1 - transmission) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


class Viewer(QWidget):
    """Shows the frame with a divider that can be dragged between before and after."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(480, 320)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.StrongFocus)
        self.mode, self.split = "split", 0.5
        self.before = self.after = self.haze = None
        self.message = "Start your camera or open a video or photo."
        self.painted = lambda: None

    def show_frame(self, before, result):
        self.before, self.after = to_qimage(before), to_qimage(result.image)
        self.haze = to_qimage(haze_map(result.transmission)) if self.mode == "map" else None
        self.update()

    def clear(self, message):
        self.before = self.after = self.haze = None
        self.message = message
        self.update()

    def picture_rect(self):
        size = self.before.size()
        count = 2 if self.mode == "side" else 1
        scale = min(self.width() / (size.width() * count), self.height() / size.height())
        w, h = size.width() * scale * count, size.height() * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#101417"))
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        if self.before is None:
            p.setPen(QColor("#a3b0b8"))
            p.drawText(self.rect().adjusted(30, 0, -30, 0), Qt.AlignCenter | Qt.TextWordWrap, self.message)
            return
        r = self.picture_rect()
        if self.mode == "side":
            half = r.width() / 2
            left, right = QRectF(r.x(), r.y(), half, r.height()), QRectF(r.x() + half, r.y(), half, r.height())
            p.drawImage(left, self.before)
            p.drawImage(right, self.after)
            self._tag(p, left, "Before", False)
            self._tag(p, right, "After", True)
        elif self.mode == "map":
            p.drawImage(r, self.haze or self.after)
        else:
            p.drawImage(r, self.after)
            if self.mode == "split":
                x = r.x() + r.width() * self.split
                p.save()
                p.setClipRect(QRectF(r.x(), r.y(), x - r.x(), r.height()))
                p.drawImage(r, self.before)
                p.restore()
                p.setRenderHint(QPainter.Antialiasing)
                p.setPen(QPen(QColor("#f2b84b"), 2))
                p.drawLine(QPointF(x, r.y()), QPointF(x, r.bottom()))
                p.setBrush(QColor("#f2b84b"))
                p.drawEllipse(QPointF(x, r.center().y()), 9, 9)
                self._tag(p, r, "Before", False)
                self._tag(p, r, "After", True)
        p.end()
        self.painted()

    @staticmethod
    def _tag(p, rect, text, right):
        box = QRectF(rect.right() - 70 if right else rect.x() + 10, rect.y() + 10, 60, 24)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(16, 20, 23, 190))
        p.drawRoundedRect(box, 4, 4)
        p.setPen(QColor("#e6eaed"))
        p.drawText(box, Qt.AlignCenter, text)

    def _drag(self, event):
        if self.before is not None and self.mode == "split" and event.buttons() & Qt.LeftButton:
            r = self.picture_rect()
            self.split = min(max((event.position().x() - r.x()) / r.width(), 0.0), 1.0)
            self.update()

    mousePressEvent = mouseMoveEvent = _drag

    def keyPressEvent(self, event):
        step = {Qt.Key_Left: -0.02, Qt.Key_Right: 0.02}.get(event.key())
        if step is None:
            return super().keyPressEvent(event)
        self.split = min(max(self.split + step, 0.0), 1.0)
        self.update()


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ClearAir")
        self.resize(1240, 760)
        self.setAcceptDrops(True)
        self.worker = None
        self.last = None
        self.record_path = None
        self.notice_until = 0.0
        self.viewer = Viewer()
        self.viewer.painted = lambda: self.worker and self.worker.frame_drawn()

        body = QWidget()
        layout = QHBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.viewer, 1)
        layout.addWidget(self._panel())
        self.setCentralWidget(body)
        self.setStyleSheet(STYLE)

    # Layout

    def _panel(self):
        panel = QFrame(objectName="panel")
        panel.setFixedWidth(300)
        box = QVBoxLayout(panel)
        box.setContentsMargins(16, 10, 16, 14)
        box.setSpacing(8)

        box.addWidget(QLabel("Source", objectName="heading"))
        row = QHBoxLayout()
        self.camera = QComboBox()
        self.camera.addItems([f"Camera {i}" for i in range(4)])
        self.camera.setAccessibleName("Camera")
        row.addWidget(self.camera, 1)
        row.addWidget(self._button("Start camera", lambda: self.start(self.camera.currentIndex())), 1)
        box.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(self._button("Open file", self.open_file))
        row.addWidget(self._button("Open stream", self.open_stream))
        box.addLayout(row)

        box.addWidget(QLabel("View", objectName="heading"))
        row = QHBoxLayout()
        row.setSpacing(4)
        self.views = QButtonGroup(self)
        for text, mode in (("Split", "split"), ("Side", "side"), ("After", "after"), ("Haze", "map")):
            button = self._button(text, lambda _=False, m=mode: self.set_view(m))
            button.setCheckable(True)
            button.setChecked(mode == "split")
            button.setStyleSheet("padding: 7px 4px;")
            self.views.addButton(button)
            row.addWidget(button)
        box.addLayout(row)

        box.addWidget(QLabel("Clearing", objectName="heading"))
        form = QFormLayout()
        form.setVerticalSpacing(9)
        self.haze_type = QComboBox()
        for text, value in (("Detect automatically", "auto"), ("Fog (grey-white)", "fog"), ("Smog (yellow-brown)", "smog")):
            self.haze_type.addItem(text, value)
        self.quality = QComboBox()
        for text, value in (("480p, fastest", 480), ("720p", 720), ("1080p, sharpest", 1080)):
            self.quality.addItem(text, value)
        self.quality.setCurrentIndex(1)
        form.addRow("Haze type", self.haze_type)
        form.addRow("Resolution", self.quality)
        default = Settings()
        self.sliders = {}
        for name, text in (("strength", "Strength"), ("brighten", "Brighten"), ("contrast", "Contrast"),
                           ("sharpen", "Sharpen"), ("smoothing", "Steadiness")):
            slider = QSlider(Qt.Horizontal)
            slider.setRange(0, 95 if name == "smoothing" else 100)
            slider.setValue(round(getattr(default, name) * 100))
            slider.setAccessibleName(text)
            slider.valueChanged.connect(self.apply)
            self.sliders[name] = slider
            form.addRow(text, slider)
        self.denoise = QCheckBox("Reduce noise")
        self.denoise.setChecked(True)
        self.denoise.toggled.connect(self.apply)
        form.addRow("", self.denoise)
        self.haze_type.currentIndexChanged.connect(self.apply)
        self.quality.currentIndexChanged.connect(self.apply)
        box.addLayout(form)
        box.addWidget(self._button("Reset to defaults", self.reset))

        box.addWidget(QLabel("Now", objectName="heading"))
        row = QHBoxLayout()
        self.numbers = {}
        for key, text in (("fps", "frames/s"), ("ms", "ms per frame"), ("haze", "haze")):
            column = QVBoxLayout()
            column.setSpacing(0)
            self.numbers[key] = QLabel("–", objectName="number")
            column.addWidget(self.numbers[key])
            column.addWidget(QLabel(text, objectName="quiet"))
            row.addLayout(column)
        box.addLayout(row)
        self.status = QLabel("No source open", objectName="status")
        self.status.setWordWrap(True)
        box.addWidget(self.status)

        box.addStretch(1)
        row = QHBoxLayout()
        self.pause = self._button("Pause", self.toggle_pause)
        self.pause.setCheckable(True)
        self.snapshot = self._button("Snapshot", self.save_snapshot)
        self.record = self._button("Record", self.toggle_record)
        self.record.setCheckable(True)
        for button in (self.pause, self.snapshot, self.record):
            button.setEnabled(False)
            row.addWidget(button)
        box.addLayout(row)
        return panel

    @staticmethod
    def _button(text, action):
        button = QPushButton(text)
        button.clicked.connect(action)
        return button

    # Source

    def start(self, source):
        self.stop()
        self.viewer.clear("Opening…")
        self.worker = Worker(source, self.settings(), self.quality.currentData())
        self.worker.ready.connect(self.on_frame)
        self.worker.failed.connect(self.on_failed)
        self.worker.recording.connect(self.on_recording)
        self.source_name = f"Camera {source}" if isinstance(source, int) else Path(source).name
        self.is_photo = not isinstance(source, int) and Path(source).suffix.lower() in PHOTO_TYPES
        self.status.setText(f"Opening {self.source_name}")
        self.worker.start()

    def stop(self):
        if self.worker:
            worker, self.worker = self.worker, None
            worker.ready.disconnect()
            worker.failed.disconnect()
            worker.stop()
        self.last = None
        for button in (self.pause, self.record):
            button.setChecked(False)
        self.record.setText("Record")
        self.pause.setText("Pause")
        for button in (self.pause, self.snapshot, self.record):
            button.setEnabled(False)
        for number in self.numbers.values():
            number.setText("–")

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open a video or photo", "",
            "Videos and photos (*.mp4 *.avi *.mov *.mkv *.webm *.m4v *.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff);;All files (*)")
        if path:
            self.start(path)

    def open_stream(self):
        url, ok = QInputDialog.getText(self, "Open stream", "Address of an IP camera or drone (rtsp:// or http://)")
        if ok and url.strip():
            self.start(url.strip())

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        path = event.mimeData().urls()[0].toLocalFile()
        if path:
            self.start(path)

    # Settings

    def settings(self):
        values = {name: slider.value() / 100 for name, slider in self.sliders.items()}
        return Settings(haze_type=self.haze_type.currentData(), denoise=self.denoise.isChecked(), **values)

    def apply(self, *_):
        if self.worker:
            self.worker.update(self.settings(), self.quality.currentData())

    def reset(self):
        default = Settings()
        for name, slider in self.sliders.items():
            slider.setValue(round(getattr(default, name) * 100))
        self.haze_type.setCurrentIndex(0)
        self.quality.setCurrentIndex(1)
        self.denoise.setChecked(True)

    def set_view(self, mode):
        self.viewer.mode = mode
        if self.last:
            self.viewer.show_frame(*self.last)

    # Events from the worker

    def on_frame(self, before, result, fps):
        if not self.worker:
            return
        self.last = (before, result)
        self.viewer.show_frame(before, result)
        if not self.viewer.isVisible() or self.isMinimized():
            self.worker.frame_drawn()  # nothing will be painted, so ask for the next frame here
        self.numbers["fps"].setText(f"{fps:.0f}" if fps else "–")
        self.numbers["ms"].setText(f"{result.milliseconds:.0f}")
        self.numbers["haze"].setText(f"{result.haze_level:.0%}")
        if not self.record.isChecked() and time.monotonic() > self.notice_until:
            how = "detected" if self.haze_type.currentData() == "auto" else "chosen"
            self.status.setText(f"{self.source_name}: {result.haze_type} {how}")
        self.snapshot.setEnabled(True)
        self.pause.setEnabled(not self.is_photo)
        self.record.setEnabled(not self.is_photo)

    def on_failed(self, message):
        self.stop()
        self.viewer.clear(message)
        self.status.setText(message)

    def on_recording(self, path):
        self.record.setChecked(bool(path))
        self.record.setText("Stop" if path else "Record")
        if path:
            self.record_path = path
            self.status.setText(f"Recording to {path}")
        elif self.record_path:
            self.notice(f"Saved {self.record_path}")
            self.record_path = None

    # Actions

    def output_path(self, extension):
        folder = Path.home() / "Videos" / "ClearAir"
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"clearair-{time.strftime('%Y%m%d-%H%M%S')}{extension}"

    def toggle_pause(self):
        self.worker.set_paused(self.pause.isChecked())
        self.pause.setText("Resume" if self.pause.isChecked() else "Pause")

    def toggle_record(self):
        self.worker.record(str(self.output_path(".mp4")) if self.record.isChecked() else None)

    def save_snapshot(self):
        before, result = self.last
        path = self.output_path(".png")
        ok, data = cv2.imencode(".png", np.hstack([before, result.image]))
        data.tofile(path)
        self.notice(f"Saved {path}")

    def notice(self, text):
        """Show a message long enough to read before live status returns."""
        self.status.setText(text)
        self.notice_until = time.monotonic() + 6

    def closeEvent(self, event):
        self.stop()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    window = Window()
    window.show()
    if len(sys.argv) > 1:
        source = sys.argv[1]
        window.start(int(source) if source.isdigit() else source)
    sys.exit(app.exec())
