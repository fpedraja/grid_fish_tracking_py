"""Signed EOD waveforms on the recording timeline."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import QSignalBlocker, pyqtSignal
from PyQt5.QtGui import QIcon, QPixmap
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QGridLayout,
                              QLabel, QCheckBox, QComboBox, QDoubleSpinBox,
                              QSizePolicy, QTabWidget, QPushButton)

from core.signal_proc import eod_windows
from gui.detector_view import DetectorView
from gui.plot_widget import track_color
from gui.umap_widget import cluster_color

_CH_COLORS = [
    '#e06c75', '#98c379', '#e5c07b', '#61afef',
    '#c678dd', '#56b6c2', '#d19a66', '#abb2bf',
]

def sparse_waveform(samples, windows, recording_samples):
    """Keep recorded samples once in overlapping windows and break each gap with NaN."""
    width = windows.shape[1]
    indices = samples[:, None] + np.arange(width) - width // 2
    keep = (indices >= 0) & (indices < recording_samples)
    keep[1:] &= indices[1:] > indices[:-1, -1:]
    x = indices[keep]
    y = windows[keep]
    breaks = np.flatnonzero(np.diff(x) > 1) + 1
    return (np.insert(x, breaks, x[breaks] - 1),
            np.insert(y, breaks, np.nan, axis=0))


class SignalViewer(QWidget):
    """All channels around detections, plus a separate one-second threshold preview."""

    track_colors_changed = pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._fs: float = 20000.0
        self._windows = None
        self._samples = self._labels = np.empty(0, dtype=int)
        self._tracks = {}
        self._recording_samples = 0
        self._build_ui()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_data(self, fs: float, snippet: np.ndarray,
                 event_times_sec: np.ndarray,
                 event_labels=None, fname: str = "", *, envelope=None, windows=None,
                 samples=None, labels=None, tracks=None, recording_samples=None) -> None:
        """Load full-file event windows and the detector's representative snippet."""
        self._fs = fs
        self.detector.set_data(fs, envelope)
        previous_label = self._group.currentData()
        previous_id = self._tracks.get(previous_label)
        if windows is None:
            times = [] if event_times_sec is None else event_times_sec
            samples = np.rint(np.asarray(times) * fs).astype(int)
            windows = eod_windows(snippet, samples, fs)
            labels = event_labels
            recording_samples = len(snippet)
        self._samples = np.asarray(samples, dtype=int)
        self._windows = windows
        self._labels = (np.asarray(labels, dtype=int) if labels is not None
                        else np.full(len(samples), -1, dtype=int))
        self._tracks = tracks or {}
        self._recording_samples = int(recording_samples)
        keep_label = next((label for label, track in self._tracks.items()
                           if track == previous_id), -1 if previous_label == -1 else None)
        self._populate_groups(keep_label)
        self._file_label.setText(fname)
        self._file_label.setToolTip(fname)
        if snippet.shape[1] != len(self._plots):
            self._build_channels(snippet.shape[1])
        self._render()
        self._show_full_file()

    def clear_data(self, text: str = "No data") -> None:
        self._windows = None
        self._samples = self._labels = np.empty(0, dtype=int)
        self._tracks = {}
        self._recording_samples = 0
        self._populate_groups(None)
        self.detector.set_data(self._fs, None)
        self._file_label.setText(text)
        self._file_label.setToolTip(text)
        for curve in self._curves:
            curve.clear()
        self._clear_events()

    def _marker_color(self, label):
        if label < 0:
            return (160, 160, 160, 180)
        if self._color_by.currentIndex() == 0 and label in self._tracks:
            return track_color(self._tracks[label])
        return cluster_color(label)

    def _populate_groups(self, selected):
        with QSignalBlocker(self._group):
            self._group.clear()
            self._group.addItem("All EODs", None)
            groups = {}
            for raw_label in np.unique(self._labels):
                label = int(raw_label)
                key = (("track", self._tracks[label])
                       if self._color_by.currentIndex() == 0 and label in self._tracks
                       else ("cluster", label))
                groups.setdefault(key, []).append(label)
            for members in groups.values():
                label = members[0]
                name = f"Cluster {label}" if label >= 0 else "Unassigned"
                if label in self._tracks:
                    track = f"ID {self._tracks[label]}"
                    name = track if self._color_by.currentIndex() == 0 else f"{track} · {name}"
                swatch = QPixmap(12, 12)
                swatch.fill(pg.mkColor(*self._marker_color(label)))
                self._group.addItem(QIcon(swatch), name, label)
                if selected in members:
                    self._group.setCurrentIndex(self._group.count() - 1)

    def _change_colors(self):
        self._populate_groups(self._group.currentData())
        self._render()
        self.track_colors_changed.emit(self._color_by.currentIndex() == 0)

    def _show_full_file(self):
        if self._recording_samples:
            self._plots[0].setXRange(0, self._recording_samples / self._fs, padding=0)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 2, 4, 2)
        root.setSpacing(1)

        self._file_label = QLabel("No data")
        self._file_label.setStyleSheet("color:#abb2bf; font-style:italic;")
        self._file_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        root.addWidget(self._file_label)
        tabs = QTabWidget()
        root.addWidget(tabs, stretch=1)
        waveform = QWidget()
        tabs.addTab(waveform, "Waveform")
        self.detector = DetectorView()
        tabs.addTab(self.detector, "Detection threshold")
        root = QVBoxLayout(waveform)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(1)

        # ---- Manual Y-scale controls ----
        scale_controls = QGridLayout()
        scale_controls.setHorizontalSpacing(4)
        scale_controls.setVerticalSpacing(1)
        self._color_by = QComboBox()
        self._color_by.addItems(["Track colors", "Cluster colors"])
        self._color_by.setAccessibleName("Marker colors")
        self._group = QComboBox()
        self._group.setAccessibleName("Show EODs for track or cluster")
        self._group.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self._group.addItem("All EODs", None)
        full_file = QPushButton("Full file")
        full_file.setToolTip("Reset the waveform time axis to the full recording")
        full_file.clicked.connect(self._show_full_file)
        scale_controls.addWidget(self._color_by, 0, 0, 1, 2)
        scale_controls.addWidget(self._group, 0, 2, 1, 3)
        self._color_by.currentIndexChanged.connect(self._change_colors)
        self._group.currentIndexChanged.connect(self._render)
        self._lock_scale = QCheckBox("Lock Y scale")
        self._lock_scale.setStyleSheet("color:#abb2bf;")
        self._ymin_spin = QDoubleSpinBox()
        self._ymax_spin = QDoubleSpinBox()
        for sp in (self._ymin_spin, self._ymax_spin):
            sp.setRange(-100.0, 100.0)
            sp.setSingleStep(0.001)
            sp.setDecimals(4)
            sp.setMaximumWidth(90)
        self._ymin_spin.setValue(-0.05)
        self._ymax_spin.setValue(0.05)
        scale_controls.addWidget(self._lock_scale, 1, 0, 1, 2)
        scale_controls.addWidget(full_file, 1, 2, 1, 2)
        scale_controls.addWidget(QLabel("Min:"), 2, 0)
        scale_controls.addWidget(self._ymin_spin, 2, 1)
        scale_controls.addWidget(QLabel("Max:"), 2, 2)
        scale_controls.addWidget(self._ymax_spin, 2, 3)
        scale_controls.setColumnStretch(4, 1)
        root.addLayout(scale_controls)

        self._lock_scale.stateChanged.connect(self._apply_yscale)
        self._ymin_spin.valueChanged.connect(self._apply_yscale)
        self._ymax_spin.valueChanged.connect(self._apply_yscale)

        self._glw = pg.GraphicsLayoutWidget()
        self._glw.setBackground("#0d0d2a")
        self._glw.ci.setSpacing(1)
        self._glw.ci.setContentsMargins(4, 0, 4, 0)
        root.addWidget(self._glw, stretch=1)

        self._plots:       list[pg.PlotItem] = []
        self._curves:      list[pg.PlotDataItem] = []
        self._ev_items:    list[list] = []   # per-channel list of ScatterPlotItems
        self._build_channels(8)

    def _build_channels(self, count: int) -> None:
        self._glw.clear()
        self._plots.clear()
        self._curves.clear()
        self._ev_items.clear()
        link_to = None
        for i in range(count):
            col = _CH_COLORS[i % len(_CH_COLORS)]
            p = self._glw.addPlot(row=i, col=0)
            p.setLabel('left', f'CH{i+1}', color=col)
            p.showGrid(x=True, y=False, alpha=0.15)
            p.setMenuEnabled(False)
            p.hideButtons()
            p.getAxis('left').enableAutoSIPrefix(False)
            p.getAxis('left').setWidth(72)

            if i < count - 1:
                p.getAxis('bottom').setStyle(showValues=False)
                p.getAxis('bottom').setHeight(0)
            else:
                p.setLabel('bottom', 'Time (s)')
                p.getAxis('bottom').enableAutoSIPrefix(False)

            if link_to is not None:
                p.setXLink(link_to)
            else:
                link_to = p

            curve = p.plot(pen=pg.mkPen(color=col, width=1))
            curve.setClipToView(True)
            p.setToolTip("Click a triangle to zoom to its EOD")

            self._plots.append(p)
            self._curves.append(curve)
            self._ev_items.append([])

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _apply_yscale(self) -> None:
        """Apply or release the manual Y scale on all plots."""
        if self._lock_scale.isChecked():
            ymin = self._ymin_spin.value()
            ymax = self._ymax_spin.value()
            if ymax <= ymin:
                return
            for p in self._plots:
                p.setYRange(ymin, ymax, padding=0)
        else:
            for p in self._plots:
                p.enableAutoRange(axis='y')

    def _render(self) -> None:
        if self._windows is None:
            return
        label = self._group.currentData()
        selected = slice(None) if label is None else self._labels == label
        if self._color_by.currentIndex() == 0 and label in self._tracks:
            members = [k for k, track in self._tracks.items() if track == self._tracks[label]]
            selected = np.isin(self._labels, members)
        samples = self._samples[selected]
        labels = self._labels[selected]
        windows = self._windows[selected]
        x, y = sparse_waveform(samples, windows, self._recording_samples)
        seconds = x / self._fs
        for ch, curve in enumerate(self._curves):
            curve.setData(seconds, y[:, ch], connect="finite")
        self._apply_yscale()
        self._clear_events()

        centers = samples / self._fs
        peak_values = windows[:, windows.shape[1] // 2, :]
        for cluster in np.unique(labels):
            match = labels == cluster
            brush = pg.mkBrush(*self._marker_color(int(cluster)))
            for ch, plot in enumerate(self._plots):
                markers = pg.ScatterPlotItem(x=centers[match], y=peak_values[match, ch],
                                             symbol="t", size=7, brush=brush, pen=None)
                markers.sigClicked.connect(self._zoom_event)
                plot.addItem(markers)
                self._ev_items[ch].append(markers)

    def _zoom_event(self, scatter, points, event):
        if len(points):
            center = points[0].pos().x()
            self._plots[0].setXRange(max(0, center - 0.005),
                                     min(self._recording_samples / self._fs, center + 0.005),
                                     padding=0)
            event.accept()

    def _clear_events(self) -> None:
        for plot, items in zip(self._plots, self._ev_items):
            for item in items:
                plot.removeItem(item)
            items.clear()
