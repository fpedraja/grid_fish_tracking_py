"""Cluster scatter plot of amplitude fingerprints projected with PCA."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QLabel, QSizePolicy
from PyQt5.QtCore import Qt
from gui.plot_widget import track_color

_PALETTE = [
    "#e06c75", "#98c379", "#e5c07b", "#61afef",
    "#c678dd", "#56b6c2", "#d19a66", "#ff6b6b",
    "#ffd93d", "#6bcb77", "#4d96ff", "#abb2bf",
]


def cluster_color(label: int) -> tuple:
    from PyQt5.QtGui import QColor
    c = QColor(_PALETTE[label % len(_PALETTE)])
    return (c.red(), c.green(), c.blue(), 180)


def _normalise_snaps(snaps: np.ndarray) -> np.ndarray:
    """Per-event 4th-root + sum normalisation (same as cluster fingerprint)."""
    V = np.maximum(snaps, 0.0) ** 0.25
    row_sums = V.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = np.finfo(float).eps
    return V / row_sums


class ClusterScatterWidget(QWidget):
    """2-D scatter of per-event amplitude fingerprints coloured by cluster label."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._track_colors = True
        self._coords = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(2)

        self._title = QLabel("EOD Identity Space — awaiting data")
        self._title.setStyleSheet("color:#abb2bf;")
        self._title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self._title.setAlignment(Qt.AlignCenter)
        root.addWidget(self._title)

        self._glw = pg.GraphicsLayoutWidget()
        self._glw.setBackground("#0d0d2a")
        root.addWidget(self._glw, stretch=1)

        self._plot = self._glw.addPlot()
        self._plot.setLabel("bottom", "Dim 1")
        self._plot.setLabel("left",   "Dim 2")
        self._plot.showGrid(x=True, y=True, alpha=0.15)
        self._plot.setMenuEnabled(False)
        self._plot.hideButtons()

    def clear_data(self, text: str = "EOD Identity Space — awaiting data") -> None:
        self._coords = None
        self._plot.clear()
        self._title.setText(text)
        self._title.setToolTip(text)

    def update_data(self, snaps: np.ndarray, labels: np.ndarray,
                    fname: str = "", tracks: dict | None = None) -> None:
        """Project snaps to 2-D and scatter, coloured by cluster label.

        Args:
            snaps:  (N_events × N_ch) raw amplitude snapshots
            labels: (N_events,) DBSCAN labels (>= 0 = valid cluster, -1 = noise)
        """
        self.clear_data("EOD Identity — too few events or channels for PCA")
        if min(snaps.shape) < 2:
            return

        fp = _normalise_snaps(snaps)

        # Subsample for speed if very large
        if len(fp) > 2000:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(fp), 2000, replace=False)
            fp_fit, lbl_fit = fp[idx], labels[idx]
        else:
            fp_fit, lbl_fit = fp, labels

        # PCA only (UMAP would block the GUI thread for 30+ s on first JIT)
        try:
            from sklearn.decomposition import PCA
            self._coords = PCA(n_components=2).fit_transform(fp_fit)
        except Exception:
            return

        self._sample_labels = lbl_fit
        self._tracks = tracks
        self._clusters = np.unique(labels[labels >= 0])
        self._event_count = len(snaps)
        self._filename = fname
        self._draw_groups()

    def set_track_colors(self, enabled: bool) -> None:
        self._track_colors = enabled
        if self._coords is not None:
            self._draw_groups()

    def _draw_groups(self) -> None:
        self._plot.clear()
        by_id = self._track_colors and self._tracks is not None
        labels = self._sample_labels
        if by_id:
            labels = np.array([self._tracks.get(k, -1) for k in labels])
            count = len({self._tracks[k] for k in self._clusters if k in self._tracks})
            summary = f"{count} fish"
        else:
            count = len(self._clusters)
            summary = f"{count} spatial cluster{'s' if count != 1 else ''}"
        for lbl in np.unique(labels):
            mask = labels == lbl
            if lbl < 0:
                col = (130, 130, 130, 60)
                size = 3
            else:
                col = track_color(lbl) if by_id else cluster_color(lbl)
                size = 5
            scatter = pg.ScatterPlotItem(
                x=self._coords[mask, 0],
                y=self._coords[mask, 1],
                symbol='o', size=size,
                brush=pg.mkBrush(*col),
                pen=pg.mkPen(None),
            )
            self._plot.addItem(scatter)

        src = f"  [{self._filename}]" if self._filename else ""
        self._title.setText(f"{summary} · {self._event_count} EODs · PCA{src}")
        self._title.setToolTip(self._title.text())
