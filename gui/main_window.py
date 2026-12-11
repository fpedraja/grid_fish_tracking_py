"""Main application window."""

from __future__ import annotations

from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QPushButton, QLabel, QLineEdit, QFileDialog,
    QProgressBar, QTabWidget, QTextEdit, QSplitter,
    QMessageBox, QStatusBar, QMenuBar, QAction, QSlider, QSizePolicy, QSpinBox,
)
from PyQt5.QtCore import Qt, QSignalBlocker, QTimer

from gui import __version__
from gui.params_panel import ParamsPanel
from gui.plot_widget import TrackPlotWidget, FreqPlotWidget
from gui.results_table import ResultsTable
from gui.signal_viewer import SignalViewer
from gui.umap_widget import ClusterScatterWidget
from worker import ProcessingWorker
from pipeline import FileResult, FishTrackingConfig, list_wav_files


_DARK_TEXT  = "#e0e0e0"
_BTN_START  = "#98c379"
_BTN_STOP   = "#e06c75"
_BTN_EXPORT = "#c678dd"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Electric Fish Tracker v{__version__}")
        available = self.screen().availableGeometry()
        self.resize(min(1300, available.width() - 24),
                    min(800, available.height() - 48))

        self._worker:        ProcessingWorker | None = None
        self._results:       list[FileResult] = []
        self._df:            pd.DataFrame | None = None
        self._folder:        str = ""
        self._preview_dir: TemporaryDirectory | None = None
        self._closing = False
        self._scrub_timer = QTimer(self, interval=80, singleShot=True)
        self._scrub_timer.timeout.connect(self._show_selected_file)

        self._build_menu()
        self._build_ui()
        self._apply_stylesheet()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_menu(self) -> None:
        mb = QMenuBar(self)
        self.setMenuBar(mb)
        file_menu = mb.addMenu("File")

        self._act_open = act_open = QAction("Open Folder…", self)
        act_open.setShortcut("Ctrl+O")
        act_open.triggered.connect(self._browse_folder)
        file_menu.addAction(act_open)

        act_export = QAction("Export CSV…", self)
        act_export.setShortcut("Ctrl+S")
        act_export.triggered.connect(self._export_csv)
        file_menu.addAction(act_export)

        file_menu.addSeparator()
        act_quit = QAction("Quit", self)
        act_quit.setShortcut("Ctrl+Q")
        act_quit.triggered.connect(self.close)
        file_menu.addAction(act_quit)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # ---- Top bar: folder path + buttons ----
        top = QHBoxLayout()
        top.setSpacing(6)

        self._folder_edit = QLineEdit()
        self._folder_edit.setPlaceholderText("Select WAV folder…")
        self._folder_edit.setReadOnly(True)

        self._btn_browse = btn_browse = QPushButton("Browse…")
        btn_browse.clicked.connect(self._browse_folder)

        self._btn_start = QPushButton("▶  Start")
        self._btn_start.clicked.connect(self._start_processing)
        self._btn_start.setEnabled(False)

        self._btn_stop = QPushButton("■  Stop")
        self._btn_stop.clicked.connect(self._stop_processing)
        self._btn_stop.setEnabled(False)

        self._btn_export = QPushButton("⬇  Export CSV")
        self._btn_export.clicked.connect(self._export_csv)
        self._btn_export.setEnabled(False)

        self._btn_clear = QPushButton("✕  Clear")
        self._btn_clear.clicked.connect(self._clear_results)

        top.addWidget(QLabel("Folder:"))
        top.addWidget(self._folder_edit, stretch=1)
        top.addWidget(btn_browse)
        top.addWidget(self._btn_start)
        top.addWidget(self._btn_stop)
        top.addWidget(self._btn_export)
        top.addWidget(self._btn_clear)
        root.addLayout(top)

        # ---- Progress bar ----
        self._progress = QProgressBar()
        self._progress.setTextVisible(True)
        self._progress.setFormat("%v / %m files  (%p%)")
        self._progress.setValue(0)
        run_row = QHBoxLayout()
        self._first_file = QSpinBox()
        self._last_file = QSpinBox()
        self._first_file.setRange(1, 1)
        self._last_file.setRange(0, 0)
        self._last_file.setSpecialValueText("Last")
        for box, name in ((self._first_file, "First file"), (self._last_file, "Last file")):
            box.setAccessibleName(name)
            box.setToolTip("Inclusive file number in alphabetical WAV filename order")
            box.setEnabled(False)
        run_row.addWidget(QLabel("Files"))
        run_row.addWidget(self._first_file)
        run_row.addWidget(QLabel("to"))
        run_row.addWidget(self._last_file)
        run_row.addWidget(self._progress, stretch=1)
        self._btn_pause = QPushButton("Pause")
        self._btn_pause.setCheckable(True)
        self._btn_pause.setEnabled(False)
        self._btn_pause.clicked.connect(self._toggle_pause)
        run_row.addWidget(self._btn_pause)
        root.addLayout(run_row)

        # ---- Main splitter: params | content ----
        splitter = QSplitter(Qt.Horizontal)

        self._params = ParamsPanel()
        splitter.addWidget(self._params)

        # Right side: tabs
        self._tabs = QTabWidget()

        # Tab 0 – Log
        self._log = QTextEdit()
        self._log.setReadOnly(True)
        self._log.setStyleSheet("font-family: Consolas;")
        self._tabs.addTab(self._log, "Log")

        # Tab 1 – Results table
        self._results_table = ResultsTable()
        self._tabs.addTab(self._results_table, "Results")

        # Tab 2 – Combined: track plot (left) + signal viewer (right)
        combined = QWidget()
        combined_layout = QVBoxLayout(combined)
        combined_layout.setContentsMargins(0, 0, 0, 0)
        combined_layout.setSpacing(2)

        viz_splitter = QSplitter(Qt.Horizontal)

        # --- left pane: track plot + freq plot + file slider ---
        left_pane = QWidget()
        left_layout = QVBoxLayout(left_pane)
        left_layout.setContentsMargins(0, 0, 0, 4)
        left_layout.setSpacing(3)

        left_vsplit = QSplitter(Qt.Vertical)
        _default_cfg = FishTrackingConfig()
        self._plot = TrackPlotWidget(xlim=_default_cfg.xlim, ylim=_default_cfg.ylim)
        self._freq_plot = FreqPlotWidget()
        left_vsplit.addWidget(self._plot)
        left_vsplit.addWidget(self._freq_plot)
        left_vsplit.setSizes([320, 180])
        left_layout.addWidget(left_vsplit, stretch=1)

        # File / minute slider
        fslider_row = QHBoxLayout()
        fslider_row.addWidget(QLabel("File:"))
        self._file_pos_label = QLabel("—")
        self._file_pos_label.setFixedWidth(44)
        self._file_pos_label.setStyleSheet("color:#e5c07b; font-family:Consolas;")
        self._file_slider = QSlider(Qt.Horizontal)
        self._file_slider.setMinimum(0)
        self._file_slider.setMaximum(0)
        self._file_slider.setValue(0)
        self._file_slider.setEnabled(False)
        self._file_slider.valueChanged.connect(lambda _: self._scrub_timer.start())
        self._file_name_label = QLabel("")
        self._file_name_label.setStyleSheet("color:#abb2bf;")
        self._file_name_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        fslider_row.addWidget(self._file_pos_label)
        fslider_row.addWidget(self._file_slider, stretch=1)
        left_layout.addLayout(fslider_row)
        left_layout.addWidget(self._file_name_label)

        viz_splitter.addWidget(left_pane)

        # --- right pane: signal viewer (top) + UMAP scatter (bottom) ---
        right_pane = QSplitter(Qt.Vertical)

        self._signal_viewer = SignalViewer()
        detector = self._signal_viewer.detector
        detector.threshold_picked.connect(self._params.min_pk_height.setValue)
        self._params.min_pk_height.valueChanged.connect(self._sync_detector)
        self._params.mpd_ms.valueChanged.connect(self._sync_detector)
        self._sync_detector()
        right_pane.addWidget(self._signal_viewer)

        self._umap_widget = ClusterScatterWidget()
        self._signal_viewer.track_colors_changed.connect(self._umap_widget.set_track_colors)
        right_pane.addWidget(self._umap_widget)
        right_pane.setSizes([400, 300])

        viz_splitter.addWidget(right_pane)
        viz_splitter.setSizes([440, 760])

        combined_layout.addWidget(viz_splitter)
        self._tracks_tab = combined
        self._tabs.addTab(combined, "Tracks & Signals")

        splitter.addWidget(self._tabs)
        splitter.setSizes([280, 1020])
        root.addWidget(splitter, stretch=1)

        # ---- Status bar ----
        self._status = QStatusBar()
        self.setStatusBar(self._status)
        self._status_label = QLabel("Ready")
        self._status.addWidget(self._status_label)

    # ------------------------------------------------------------------
    # Folder selection
    # ------------------------------------------------------------------

    def _browse_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select WAV folder",
                                                  self._folder or "")
        if not folder:
            return
        try:
            count = len(list_wav_files(folder))
        except OSError as exc:
            QMessageBox.warning(self, "Cannot open folder", str(exc))
            return
        if folder != self._folder:
            self._clear_results()
            self._first_file.setValue(1)
            self._last_file.setValue(0)
        self._first_file.setMaximum(max(1, count))
        self._last_file.setMaximum(count)
        self._first_file.setEnabled(bool(count))
        self._last_file.setEnabled(bool(count))
        self._folder = folder
        self._folder_edit.setText(folder)
        self._btn_start.setEnabled(bool(count))
        self._log_msg(f"Folder: {folder}")
        self._status_label.setText(f"{count} WAV files found")

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------

    def _start_processing(self) -> None:
        if not self._folder or self._worker is not None:
            return
        try:
            files = list_wav_files(self._folder)
            count = len(files)
            if not count:
                raise ValueError("No WAV files found in the selected folder.")
            first = self._first_file.value()
            last = self._last_file.value() or count
            self._first_file.setMaximum(count)
            self._last_file.setMaximum(count)
            if not 1 <= first <= last <= count:
                raise ValueError(f"Choose a file range from 1 to {count}, with the first file at or before the last.")
            recordings = tuple(enumerate(files[first - 1:last], start=first))
            preview_dir = TemporaryDirectory(prefix="fish-tracker-")
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Cannot start processing", str(exc))
            return

        self._clear_results()
        self._preview_dir = preview_dir
        cfg = self._params.to_config()
        self._plot.set_sensors(cfg.xy_meas)
        if all(lo < hi for lo, hi in (cfg.xlim, cfg.ylim)):
            self._plot.set_bounds(cfg.xlim, cfg.ylim)
        self._progress.setMaximum(len(recordings))
        self._tabs.setCurrentWidget(self._log)

        self._worker = ProcessingWorker(self._folder, cfg, parent=self,
                                        preview_dir=Path(preview_dir.name), recordings=recordings)
        self._worker.progress.connect(self._on_progress)
        self._worker.file_done.connect(self._on_file_done)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker.paused.connect(self._on_paused)
        self._worker.finished.connect(self._on_worker_exit)

        self._set_processing(True)
        self._btn_stop.setEnabled(True)
        self._status_label.setText("Processing…")
        self._log_msg(f"Processing files {first}–{last} of {count}: {recordings[0][1]} to {recordings[-1][1]}")
        self._log_msg(f"Run settings: Min peak height {cfg.min_pk_height:.6f}, "
                      f"Eps {cfg.eps_phys:g} cm, within-file gap {cfg.within_file_gap_s:g} s, "
                      f"max speed {cfg.within_file_speed:g} cm/s, frequency gate {cfg.hard_gate_f:g} Hz.")
        self._worker.start()

    def _sync_detector(self) -> None:
        self._signal_viewer.detector.set_parameters(
            self._params.min_pk_height.value(), self._params.mpd_ms.value())

    def _set_processing(self, active: bool) -> None:
        self._act_open.setEnabled(not active)
        self._btn_browse.setEnabled(not active)
        self._btn_start.setEnabled(not active)
        self._btn_clear.setEnabled(not active)
        self._first_file.setEnabled(not active)
        self._last_file.setEnabled(not active)
        self._btn_pause.setChecked(False)
        self._btn_pause.setText("Pause")
        self._btn_pause.setEnabled(active)
        self._params.setEnabled(not active)
        self._signal_viewer.detector.setEnabled(not active)
        self._file_slider.setEnabled(not active and bool(self._results))

    def _toggle_pause(self, pause: bool) -> None:
        if self._worker is None or self._worker.stopped:
            return
        if pause:
            self._btn_pause.setEnabled(False)
            self._status_label.setText("Pausing at the next file boundary…")
        else:
            self._btn_pause.setText("Pause")
            self._file_slider.setEnabled(False)
            if (self._scrub_timer.isActive()
                    or self._file_slider.value() != self._file_slider.maximum()):
                self._file_slider.setValue(self._file_slider.maximum())
                self._scrub_timer.stop()
                self._show_selected_file()
            self._status_label.setText("Processing…")
            self._log_msg("Resumed")
        self._worker.set_paused(pause)

    def _on_paused(self) -> None:
        if self._worker is None or self._worker.stopped:
            return
        self._btn_pause.setText("Resume")
        self._btn_pause.setEnabled(True)
        self._file_slider.setEnabled(bool(self._results))
        msg = f"Paused after {len(self._results)} of {self._progress.maximum()} files."
        self._status_label.setText(msg)
        self._log_msg(msg)

    def _stop_processing(self) -> None:
        if self._worker is not None:
            self._worker.stop()
            self._log_msg("Stop requested. Finishing the current file.")
            self._status_label.setText("Stopping…")
            self._btn_stop.setEnabled(False)
            self._btn_pause.setEnabled(False)

    # ------------------------------------------------------------------
    # Worker signals and file previews
    # ------------------------------------------------------------------

    def _on_progress(self, file_idx: int, total: int,
                     fname: str, msg) -> None:
        self._progress.setMaximum(total)
        if msg:
            self._log_msg(f"  [{file_idx+1}/{total}] {fname}: {msg}", color="#e5c07b")
        else:
            self._log_msg(f"[{file_idx+1}/{total}] {fname}")

    def _on_file_done(self, result: FileResult) -> None:
        file_idx = len(self._results)
        self._results.append(result)
        self._progress.setValue(file_idx + 1)
        self._results_table.add_result(result)
        self._plot.record(result.file_number - 1, result)
        self._freq_plot.record(result.file_number - 1, result)
        with QSignalBlocker(self._file_slider):
            self._file_slider.setMaximum(file_idx)
            self._file_slider.setValue(file_idx)
        self._show_file(file_idx)
        if file_idx == 0:
            self._tabs.setCurrentWidget(self._tracks_tab)

    def _show_selected_file(self) -> None:
        file_idx = self._file_slider.value()
        if file_idx < len(self._results):
            folder_idx = self._results[file_idx].file_number - 1
            self._plot.show_up_to(folder_idx)
            self._freq_plot.show_up_to(folder_idx)
            self._show_file(file_idx)

    def _show_file(self, file_idx: int) -> None:
        result = self._results[file_idx]
        fname = result.filename
        self._file_pos_label.setText(str(result.file_number))
        self._file_name_label.setText(fname)
        self._file_name_label.setToolTip(f"{fname}\n{result.message}" if result.message else fname)
        self._umap_widget.clear_data("No accepted clusters")
        if result.fs is None:
            self._signal_viewer.clear_data(result.message or "Signal unavailable")
            return

        try:
            preview_path = Path(self._preview_dir.name) / f"{file_idx}.npz"
            with np.load(preview_path, allow_pickle=False) as preview:
                tracks = {k: f["id"] for f in result.fish
                          for k in f.get("spatial_labels", [f["cluster_label"]])}
                self._signal_viewer.set_data(preview["fs"].item(), preview["snippet"],
                                             preview["event_times"], preview["event_labels"], fname,
                                             envelope=preview.get("envelope"),
                                             windows=preview.get("eod_windows"),
                                             samples=preview.get("eod_samples"),
                                             labels=preview.get("eod_labels"),
                                             recording_samples=preview.get("recording_samples"),
                                             tracks=tracks)
                if "snaps" in preview:
                    self._umap_widget.update_data(preview["snaps"], preview["cluster_labels"], fname, tracks)
        except (OSError, ValueError, KeyError, BadZipFile) as exc:
            self._signal_viewer.clear_data("Signal preview unavailable")
            self._log_msg(f"Preview unavailable for {fname}: {exc}", color=_BTN_STOP)

    def _on_finished(self, df: pd.DataFrame) -> None:
        self._df = df
        self._btn_export.setEnabled(not df.empty)
        n_tracks = df["track_id"].nunique()
        n_processed = sum(result.fs is not None for result in self._results)
        n_skipped = len(self._results) - n_processed
        state = "Stopped" if self._worker.stopped else "Done"
        msg = f"{state} — {n_processed} files analyzed, {n_skipped} skipped, {n_tracks} tracks."
        self._log_msg(msg, color=_BTN_START)
        self._status_label.setText(msg)

    def _on_error(self, tb: str) -> None:
        self._log_msg(f"ERROR:\n{tb}", color=_BTN_STOP)
        self._status_label.setText("Processing error")
        self._tabs.setCurrentWidget(self._log)

    def _on_worker_exit(self) -> None:
        self._worker.deleteLater()
        self._worker = None
        self._set_processing(False)
        self._btn_stop.setEnabled(False)
        if self._closing:
            self.close()

    def closeEvent(self, event) -> None:
        if self._worker is not None:
            self._closing = True
            self._stop_processing()
            event.ignore()
            return
        self._scrub_timer.stop()
        if self._preview_dir is not None:
            self._preview_dir.cleanup()
            self._preview_dir = None
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def _export_csv(self) -> None:
        if self._df is None or self._df.empty:
            QMessageBox.information(self, "Nothing to export",
                                    "Run processing first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save CSV", self._folder or "",
            "CSV files (*.csv)"
        )
        if path:
            try:
                self._df.to_csv(path, index=False)
            except OSError as exc:
                QMessageBox.warning(self, "CSV export failed", str(exc))
                return
            self._log_msg(f"Exported → {path}", color=_BTN_EXPORT)

    # ------------------------------------------------------------------
    # Clear
    # ------------------------------------------------------------------

    def _clear_results(self) -> None:
        self._scrub_timer.stop()
        if self._preview_dir is not None:
            self._preview_dir.cleanup()
            self._preview_dir = None
        self._results.clear()
        self._signal_viewer.clear_data()
        self._umap_widget.clear_data()
        self._df = None
        self._results_table.clear_results()
        self._plot.clear_all()
        self._freq_plot.clear_all()
        self._log.clear()
        self._progress.setValue(0)
        self._btn_export.setEnabled(False)
        with QSignalBlocker(self._file_slider):
            self._file_slider.setMaximum(0)
        self._file_slider.setEnabled(False)
        self._file_pos_label.setText("—")
        self._file_name_label.clear()
        self._file_name_label.setToolTip("")
        self._status_label.setText("Cleared")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _log_msg(self, text: str, color: str = _DARK_TEXT) -> None:
        html = escape(text).replace("\n", "<br>")
        self._log.append(f'<span style="color:{color};">{html}</span>')

    # ------------------------------------------------------------------
    # Stylesheet (dark theme – matches existing project)
    # ------------------------------------------------------------------

    def _apply_stylesheet(self) -> None:
        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #0d0d2a;
                color: #e0e0e0;
            }
            QGroupBox {
                border: 1px solid #2a2a5a;
                border-radius: 4px;
                margin-top: 8px;
                font-weight: bold;
                color: #abb2bf;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 0 4px;
            }
            QLineEdit, QDoubleSpinBox, QSpinBox, QTextEdit {
                background-color: #1a1a3a;
                border: 1px solid #2a2a5a;
                border-radius: 3px;
                color: #e0e0e0;
                padding: 2px 4px;
            }
            QLineEdit:focus, QDoubleSpinBox:focus, QSpinBox:focus {
                border-color: #61afef;
            }
            QPushButton {
                background-color: #1e2a3a;
                border: 1px solid #2a4a6a;
                border-radius: 4px;
                color: #e0e0e0;
                padding: 4px 10px;
            }
            QPushButton:hover  { background-color: #2a3a5a; }
            QPushButton:pressed { background-color: #1a2a4a; }
            QPushButton:disabled { color: #555577; border-color: #222244; }
            QProgressBar {
                background-color: #1a1a3a;
                border: 1px solid #2a2a5a;
                border-radius: 3px;
                height: 16px;
                text-align: center;
                color: #e0e0e0;
            }
            QProgressBar::chunk {
                background-color: #61afef;
                border-radius: 2px;
            }
            QTabWidget::pane {
                border: 1px solid #2a2a5a;
                background-color: #0d0d2a;
            }
            QTabBar::tab {
                background-color: #1a1a3a;
                border: 1px solid #2a2a5a;
                border-bottom: none;
                padding: 4px 16px;
                color: #abb2bf;
            }
            QTabBar::tab:selected {
                background-color: #0d0d2a;
                color: #61afef;
                border-top: 2px solid #61afef;
            }
            QTableWidget {
                background-color: #0d0d2a;
                gridline-color: #1e1e3e;
                alternate-background-color: #111128;
                color: #e0e0e0;
            }
            QHeaderView::section {
                background-color: #1a1a3a;
                border: 1px solid #2a2a5a;
                padding: 3px 6px;
                color: #abb2bf;
                font-weight: bold;
            }
            QScrollBar:vertical {
                background: #1a1a3a;
                width: 10px;
            }
            QScrollBar::handle:vertical {
                background: #2a2a5a;
                min-height: 20px;
                border-radius: 5px;
            }
            QMenuBar {
                background-color: #111128;
                color: #e0e0e0;
            }
            QMenuBar::item:selected { background-color: #1e2a3a; }
            QMenu {
                background-color: #1a1a3a;
                border: 1px solid #2a2a5a;
                color: #e0e0e0;
            }
            QMenu::item:selected { background-color: #2a3a5a; }
            QStatusBar {
                background-color: #111128;
                color: #abb2bf;
            }
            QSplitter::handle { background-color: #2a2a5a; }
        """)
        # Colour the start/stop/export buttons distinctively
        self._btn_start.setStyleSheet(
            f"QPushButton {{ color: {_BTN_START}; border-color: {_BTN_START}; }}"
            f"QPushButton:hover {{ background-color: #1e3a2a; }}"
        )
        self._btn_stop.setStyleSheet(
            f"QPushButton {{ color: {_BTN_STOP}; border-color: {_BTN_STOP}; }}"
            f"QPushButton:hover {{ background-color: #3a1e1e; }}"
        )
        self._btn_export.setStyleSheet(
            f"QPushButton {{ color: {_BTN_EXPORT}; border-color: {_BTN_EXPORT}; }}"
            f"QPushButton:hover {{ background-color: #2a1e3a; }}"
        )
