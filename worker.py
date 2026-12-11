"""Background QThread worker that runs the processing pipeline without
blocking the GUI event loop."""

from __future__ import annotations

import traceback
from pathlib import Path
from threading import Condition

import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal

from pipeline import FishTrackingConfig, FileResult, process_folder
from core.signal_proc import eod_windows


class ProcessingWorker(QThread):
    """Runs process_folder() in a background thread.

    Signals
    -------
    progress(file_idx, total, filename, message)
    file_done(result)
    signal_ready(fs, snippet, event_times, labels, filename)
    cluster_ready(snaps, labels, filename)
        If preview_dir is supplied, these previews are saved to disk instead.
    finished_ok(df)
    error(msg)
    """

    progress      = pyqtSignal(int, int, str, object)               # idx, total, fname, msg|None
    file_done     = pyqtSignal(object)                              # FileResult
    signal_ready  = pyqtSignal(float, object, object, object, str) # fs, snippet, et_sec, labels|None, fname
    cluster_ready = pyqtSignal(object, object, str)                 # snaps, labels, fname
    finished_ok   = pyqtSignal(object)                              # pd.DataFrame
    paused        = pyqtSignal()
    error         = pyqtSignal(str)

    def __init__(self, folder: str, config: FishTrackingConfig, parent=None,
                 *, preview_dir: Path | None = None, recordings=None):
        super().__init__(parent)
        self._folder  = folder
        self._config  = config
        self._stopped = False
        self._control = Condition()
        self._pause_requested = False
        self._recordings = recordings
        self._preview_dir = preview_dir
        self._preview = {}

    def stop(self) -> None:
        with self._control:
            self._stopped = True
            self._control.notify_all()

    def set_paused(self, paused: bool) -> None:
        with self._control:
            self._pause_requested = paused
            self._control.notify_all()

    def _before_file(self) -> bool:
        with self._control:
            if self._pause_requested and not self._stopped:
                self.paused.emit()
                self._control.wait_for(lambda: self._stopped or not self._pause_requested)
            return self._stopped

    @property
    def stopped(self) -> bool:
        return self._stopped

    def run(self) -> None:
        try:
            _, df = process_folder(
                self._folder,
                self._config,
                progress_cb=self._on_progress,
                signal_cb=self._on_signal,
                cluster_cb=self._on_cluster,
                stop_flag=self._before_file,
                recordings=self._recordings,
                envelope_cb=self._on_envelope if self._preview_dir is not None else None,
                events_cb=self._on_events if self._preview_dir is not None else None,
            )
            self.finished_ok.emit(df)
        except Exception:
            self.error.emit(traceback.format_exc())

    # ------------------------------------------------------------------
    def _on_progress(self, file_idx: int, total: int,
                     fname: str, msg, result: FileResult | None) -> None:
        if msg is not None or result is None:
            self.progress.emit(file_idx, total, fname, msg)
        if result is not None:
            if self._preview_dir is not None and self._preview:
                try:
                    np.savez(self._preview_dir / f"{file_idx}.npz", **self._preview)
                except OSError as exc:
                    self.progress.emit(file_idx, total, fname, f"Preview could not be saved: {exc}")
                finally:
                    self._preview.clear()
            self.file_done.emit(result)

    def _on_signal(self, fs: float, snippet: np.ndarray,
                   event_times_sec: np.ndarray, labels, fname: str) -> None:
        if self._preview_dir is None:
            self.signal_ready.emit(fs, snippet, event_times_sec, labels, fname)
        else:
            self._preview.update(fs=fs, snippet=snippet.astype(np.float32),
                                 event_times=event_times_sec, event_labels=labels)

    def _on_envelope(self, snippet: np.ndarray) -> None:
        self._preview["envelope"] = snippet

    def _on_events(self, fs, filtered, samples, labels) -> None:
        self._preview.update(eod_windows=eod_windows(filtered, samples, fs),
                             eod_samples=samples, eod_labels=labels,
                             recording_samples=len(filtered))

    def _on_cluster(self, snaps: np.ndarray, labels: np.ndarray, fname: str) -> None:
        if self._preview_dir is None:
            self.cluster_ready.emit(snaps, labels, fname)
        else:
            self._preview.update(snaps=snaps.astype(np.float32), cluster_labels=labels)
