"""pyqtgraph-based 2-D fish track plot with per-file replay support.

Axis convention:
  horizontal → tank Y  (0 … 120 cm)
  vertical   → tank X  (0 at top … 80 cm at bottom)
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pyqtgraph as pg
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QComboBox

_PALETTE = [
    "#e06c75", "#98c379", "#e5c07b", "#61afef",
    "#c678dd", "#56b6c2", "#d19a66", "#abb2bf",
    "#ff6b6b", "#ffd93d", "#6bcb77", "#4d96ff",
]


def track_color(fish_id: int) -> tuple:
    c = QColor(_PALETTE[fish_id % len(_PALETTE)])
    return (c.red(), c.green(), c.blue(), 220)


class TrackPlotWidget(QWidget):
    """2-D fish track plot.

    Call ``record(file_idx, result)`` as each file finishes.
    Call ``show_up_to(file_idx)`` to replay up to that minute.
    """

    def __init__(self, xlim=(0, 80), ylim=(0, 120), parent=None):
        super().__init__(parent)
        self._xlim = xlim   # tank X range
        self._ylim = ylim   # tank Y range

        self._glw = pg.GraphicsLayoutWidget()
        self._glw.setBackground("#0d0d2a")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._scope = QComboBox()
        self._scope.addItems(["Fish tracks: selected file", "Fish tracks: through selected file"])
        self._scope.setCurrentIndex(1)
        self._scope.setAccessibleName("Trajectory time range")
        layout.addWidget(self._scope)
        layout.addWidget(self._glw)

        self._plot = self._glw.addPlot(title="\u25cb Start   \u25cf End")
        self._plot.setLabel("bottom", "Y (cm)")
        self._plot.setLabel("left",   "X (cm)")
        self._plot.setXRange(*ylim, padding=0)
        self._plot.setYRange(*xlim, padding=0)
        self._plot.setLimits(xMin=ylim[0], xMax=ylim[1],
                              yMin=xlim[0], yMax=xlim[1])
        self._plot.invertY(True)                    # 0 at top-left
        self._plot.disableAutoRange()
        self._plot.showGrid(x=True, y=True, alpha=0.2)

        self._sensor_scatter = pg.ScatterPlotItem(
            symbol="t", size=12,
            brush=pg.mkBrush(180, 180, 180, 160),
            pen=pg.mkPen(None),
        )
        self._plot.addItem(self._sensor_scatter)

        self._history = {}
        self._file_idx = 0
        self._tracks = {}
        self._legend = self._plot.addLegend(offset=(10, 10))
        self._scope.currentIndexChanged.connect(self._redraw)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_sensors(self, xy_meas: np.ndarray) -> None:
        self._sensor_scatter.setData(
            x=xy_meas[:, 1].tolist(),   # tank Y → horizontal
            y=xy_meas[:, 0].tolist(),   # tank X → vertical
        )

    def set_bounds(self, xlim: tuple, ylim: tuple) -> None:
        """Update the tank bounds (cm) — call after loading a config for a
        different tank/field-site size than the widget was constructed with."""
        self._xlim = xlim
        self._ylim = ylim
        self._plot.setLimits(xMin=None, xMax=None, yMin=None, yMax=None)
        self._plot.setXRange(*ylim, padding=0)
        self._plot.setYRange(*xlim, padding=0)
        self._plot.setLimits(xMin=ylim[0], xMax=ylim[1],
                              yMin=xlim[0], yMax=xlim[1])

    def record(self, file_idx: int, result) -> None:
        """Store this file's time-ordered paths and show its position on the slider."""
        self._history[file_idx] = result
        self.show_up_to(file_idx)

    def show_up_to(self, file_idx: int) -> None:
        self._file_idx = file_idx
        self._redraw()

    def clear_all(self) -> None:
        self._history.clear()
        self.show_up_to(0)

    @property
    def max_file_idx(self) -> int:
        return max(self._history, default=0)

    # kept for backward compat (used by old signal path)
    def update_from_result(self, result, file_idx: int = 0) -> None:
        self.record(file_idx, result)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _redraw(self) -> None:
        if self._scope.currentIndex() == 0:
            indices = [self._file_idx] if self._file_idx in self._history else []
        else:
            indices = sorted(i for i in self._history if i <= self._file_idx)

        paths = defaultdict(list)
        for idx in indices:
            result = self._history[idx]
            for fish in result.fish:
                segments = fish.get("trajectory")
                if segments is None:  # Older results contain only one position.
                    segments = [np.array([[np.nan, fish["x"], fish["y"]]])]
                for segment in segments:
                    if len(segment):
                        paths[fish["id"]].append((result.filename, segment))

        for fish_id in self._tracks.keys() - paths.keys():
            for item in self._tracks.pop(fish_id):
                self._plot.removeItem(item)

        for fish_id, segments in paths.items():
            color = track_color(fish_id)
            if fish_id not in self._tracks:
                line = self._plot.plot(pen=pg.mkPen(color, width=2), name=f"Fish {fish_id}")
                starts = pg.ScatterPlotItem(symbol="o", size=12, brush=pg.mkBrush(None),
                                            pen=pg.mkPen(color, width=2), hoverable=True)
                ends = pg.ScatterPlotItem(symbol="o", size=6, brush=pg.mkBrush(color),
                                          pen=None, hoverable=True)
                self._plot.addItem(starts)
                self._plot.addItem(ends)
                self._tracks[fish_id] = line, starts, ends
            line, starts, ends = self._tracks[fish_id]
            pieces, first_points, last_points = [], [], []
            for filename, segment in segments:
                # The horizontal map axis is tank Y and the vertical axis is tank X.
                pieces.extend((segment[:, [2, 1]], [[np.nan, np.nan]]))
                for points, row, kind in ((first_points, segment[0], "Start"),
                                          (last_points, segment[-1], "End")):
                    time, x, y = row
                    when = f" at {time:.3f} s" if np.isfinite(time) else ""
                    points.append(dict(pos=(y, x), data=f"Fish {fish_id} {kind}: {filename}{when}"))
            xy = np.concatenate(pieces)
            line.setData(xy[:, 0], xy[:, 1], connect="finite")
            starts.setData(spots=first_points, tip=self._endpoint_tip)
            ends.setData(spots=last_points, tip=self._endpoint_tip)

    @staticmethod
    def _endpoint_tip(x, y, data):
        return f"{data}\\nX {y:.1f} cm, Y {x:.1f} cm"


# ---------------------------------------------------------------------------
# Frequency vs file-index plot
# ---------------------------------------------------------------------------

class FreqPlotWidget(QWidget):
    """Fish EOD frequency vs file index, colour-coded by fish ID."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._history: dict[int, list] = defaultdict(list)  # file_idx → [(fish_id, freq)]
        self._max_file_idx: int = 0
        self._tracks: dict = {}   # fish_id → {line, scatter, xs, ys}

        self._glw = pg.GraphicsLayoutWidget()
        self._glw.setBackground("#0d0d2a")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._glw)

        self._plot = self._glw.addPlot(title="Frequency vs File")
        self._plot.setLabel("bottom", "File #")
        self._plot.setLabel("left",   "Frequency (Hz)")
        self._plot.showGrid(x=True, y=True, alpha=0.2)
        self._plot.setMenuEnabled(False)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def record(self, file_idx: int, result) -> None:
        for fish in result.fish:
            self._history[file_idx].append((fish["id"], fish["freq"]))
        self._max_file_idx = max(self._max_file_idx, file_idx)
        for fish_id, freq in self._history[file_idx]:
            self._paint(file_idx, fish_id, freq)

    def show_up_to(self, file_idx: int) -> None:
        self._clear_items()
        for idx in sorted(self._history.keys()):
            if idx > file_idx:
                break
            for fish_id, freq in self._history[idx]:
                self._paint(idx, fish_id, freq)

    def clear_all(self) -> None:
        self._clear_items()
        self._history.clear()
        self._max_file_idx = 0

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _paint(self, file_idx: int, fish_id: int, freq: float) -> None:
        col = track_color(fish_id)
        if fish_id not in self._tracks:
            pen    = pg.mkPen(color=col, width=2)
            brush  = pg.mkBrush(color=col)
            line   = pg.PlotDataItem(pen=pen, name=f"Fish {fish_id}")
            scatter = pg.ScatterPlotItem(symbol="o", size=7,
                                          brush=brush, pen=pg.mkPen(None))
            self._plot.addItem(line)
            self._plot.addItem(scatter)
            self._tracks[fish_id] = {"line": line, "scatter": scatter,
                                      "xs": [], "ys": []}
        entry = self._tracks[fish_id]
        entry["xs"].append(file_idx + 1)   # 1-based for display
        entry["ys"].append(freq)
        entry["line"].setData(x=entry["xs"], y=entry["ys"])
        entry["scatter"].setData(x=entry["xs"], y=entry["ys"])

    def _clear_items(self) -> None:
        for entry in self._tracks.values():
            self._plot.removeItem(entry["line"])
            self._plot.removeItem(entry["scatter"])
        self._tracks.clear()
