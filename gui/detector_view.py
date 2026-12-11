"""Inspect the per-channel signal used for EOD peak detection."""

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt, QSignalBlocker, pyqtSignal
from PyQt5.QtWidgets import QWidget, QComboBox, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout

from core.signal_proc import detect_peaks_all_channels


class DetectorView(QWidget):
    threshold_picked = pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._envelope = None
        self._fs = 1.0
        self._height = 0.0
        self._distance_ms = 0.0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)
        row = QHBoxLayout()
        self.channel = QComboBox()
        self.channel.setAccessibleName("Detector channel")
        self.readout = QLabel()
        self.readout.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        row.addWidget(self.channel)
        row.addWidget(self.readout, stretch=1)
        layout.addLayout(row)
        self.hint = QLabel("Click a height to set Min peak height for the next run.")
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        self.plot = pg.PlotWidget()
        self.plot.setLabel("left", "Envelope²")
        self.plot.setLabel("bottom", "Time (s)")
        for name in ("left", "bottom"):
            self.plot.getAxis(name).enableAutoSIPrefix(False)
        self.curve = self.plot.plot(pen=pg.mkPen("#61afef"))
        self.peaks = self.plot.plot(pen=None, symbol="o", symbolSize=5,
                                    symbolBrush="#98c379", symbolPen=None)
        self.line = pg.InfiniteLine(angle=0, pen=pg.mkPen("#e5c07b", width=2))
        self.plot.addItem(self.line)
        layout.addWidget(self.plot)
        self.channel.currentIndexChanged.connect(self._show_channel)
        self.plot.scene().sigMouseClicked.connect(self._clicked)
        self.plot.scene().sigMouseMoved.connect(self._hover)
        self.set_data(1.0, None)

    def set_parameters(self, height, distance_ms):
        self._height = height
        self._distance_ms = distance_ms
        self.line.setValue(height)
        self._show_peaks()

    def set_data(self, fs, envelope):
        self._fs = fs
        self._envelope = envelope
        count = 0 if envelope is None else envelope.shape[1]
        if count != self.channel.count():
            with QSignalBlocker(self.channel):
                previous = self.channel.currentIndex()
                self.channel.clear()
                self.channel.addItems([f"CH{i + 1}" for i in range(count)])
                if count:
                    self.channel.setCurrentIndex(max(0, min(previous, count - 1)))
        self._show_channel()

    def _show_channel(self):
        self.readout.clear()
        self.line.setVisible(self._envelope is not None)
        if self._envelope is None:
            self.hint.setText("Process a WAV file to inspect the detection threshold.")
            self.curve.clear()
            self.peaks.clear()
            return
        values = self._envelope[:, self.channel.currentIndex()]
        self.curve.setData(np.arange(len(values)) / self._fs, values)
        self._show_peaks()
        self.plot.enableAutoRange()

    def _show_peaks(self):
        if self._envelope is None:
            return
        ch = self.channel.currentIndex()
        samples = detect_peaks_all_channels(self._envelope[:, ch:ch + 1], self._fs,
                                            self._height, self._distance_ms)
        self.peaks.setData(samples / self._fs, self._envelope[samples, ch])
        self.hint.setText(f"Threshold {self._height:g} · {len(samples)} preview peaks. "
                          "Click a height to use for the next run.")

    def _hover(self, position):
        view = self.plot.getViewBox()
        if self._envelope is None or not view.sceneBoundingRect().contains(position):
            self.readout.clear()
            return
        point = view.mapSceneToView(position)
        sample = round(point.x() * self._fs)
        if 0 <= sample < len(self._envelope):
            value = self._envelope[sample, self.channel.currentIndex()]
            self.readout.setText(f"Signal {value:.6g} · Cursor {point.y():.6g}")
        else:
            self.readout.clear()

    def _clicked(self, event):
        view = self.plot.getViewBox()
        if (self._envelope is not None and event.button() == Qt.LeftButton
                and view.sceneBoundingRect().contains(event.scenePos())):
            self.threshold_picked.emit(view.mapSceneToView(event.scenePos()).y())
