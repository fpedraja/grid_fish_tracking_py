"""Main processing pipeline: ties together signal processing, localization,
clustering, and tracking for a folder of 1-minute WAV recordings."""

from __future__ import annotations

import os
import re
from datetime import datetime
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd
import soundfile as sf
import scipy.io.wavfile as _wavfile

from core.signal_proc import (bandpass_filter, comb_notch_filter,
                               compute_envelope,
                               detect_peaks_all_channels, merge_event_times,
                               amplitude_snapshots)
from core.localization import (build_spatial_grid, precompute_spatial_weights, estimate_trajectory,
                                localize_events, localize_events_weighted_centroid)
from core.clustering import (amplitude_fingerprint, cluster_events_dbscan, compute_cluster_stats, link_sequential_clusters,
                              compute_amp_fingerprints, filter_valid_clusters)
from core.kalman_tracker import KalmanFishTracker, PulseEndpoint


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class FishTrackingConfig:
    """All tunable parameters for the fish-tracking pipeline."""

    # --- Sensor geometry ---
    xy_meas: np.ndarray = field(default_factory=lambda: np.array([
        [ 0,   0],   # ch1
        [ 0,  80],   # ch2
        [40,   0],   # ch3
        [40,  40],   # ch4
        [40,  80],   # ch5
        [40, 120],   # ch6
        [80,  40],   # ch7
        [80, 120],   # ch8
    ], dtype=float))

    # --- Spatial grid ---
    xlim:          tuple = (0, 80)
    ylim:          tuple = (0, 120)
    grid_step:     float = 1.0       # cm resolution
    sigma_spatial: float = 30.0      # Gaussian kernel width (cm)

    # --- Localization ---
    localization_method: str = "gaussian_grid"   # "gaussian_grid" | "weighted_centroid"
    top_n_electrodes:    int = 4                 # electrodes used per event (weighted centroid only)

    # --- Bandpass filter ---
    bp_low:  float = 300.0   # Hz
    bp_high: float = 2000.0  # Hz
    bp_order: int  = 3

    # --- Peak detection ---
    min_pk_height: float = 0.015  # envelope amplitude threshold
    mpd_ms:        float = 5.0    # minimum peak distance (ms)
    merge_ms:      float = 2.0    # cross-channel merge window (ms)

    # --- DBSCAN ---
    eps_phys: float = 20.0   # neighbourhood radius (cm)
    min_pts:  int   = 60     # minimum events per cluster

    # --- Cluster validity ---
    min_events_for_fish:    int   = 600   # per-file gate (before clustering)
    min_events_per_cluster: int   = 200   # per-cluster gate
    min_dur_per_cluster:    float = 5.0   # seconds
    min_freq_hz:            float = 5.0   # Hz
    max_freq_hz:            float = 120.0 # Hz

    # --- Tracker ---
    dt: float = 60.0   # seconds between files

    # --- Tracker noise params ---
    meas_sig_pos:  float = 6.0
    meas_sig_f:    float = 0.15
    wander_1min:   float = 40.0
    freq_drift_1m: float = 0.3

    # --- Tracker association gates ---
    hard_gate_pos: float = 60.0   # cm
    hard_gate_f:   float = 2.0    # Hz  ← most common reason same fish gets split
    sig_gate:      float = 0.35   # cosine distance (0=identical, 1=orthogonal)
    max_miss:      int   = 10     # files a track can coast without a detection

    # --- Notch filter ---
    notch_enabled: bool  = False
    notch_hz:      float = 50.0   # powerline fundamental (Hz) — Uruguay: 50 Hz
    notch_Q:       float = 30.0   # quality factor (higher = narrower notch)
    within_file_gap_s: float = 0.0  # 0 disables temporal linking
    within_file_speed: float = 60.0  # apparent endpoint speed allowance, cm/s
    link_file_boundaries: bool = True


# ---------------------------------------------------------------------------
# Per-file result
# ---------------------------------------------------------------------------

@dataclass
class FileResult:
    filename:   str
    fs:         float | None
    n_events:   int
    n_clusters: int
    fish: list     # list[dict]: keys id, x, y, freq
    message: str | None = None
    file_number: int = 1            # 1-based position in the sorted folder


# ---------------------------------------------------------------------------
# Progress callback signature
# ---------------------------------------------------------------------------
# progress_cb(file_idx, total_files, filename, message_or_None, result_or_None)

ProgressCB = Optional[Callable]


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def _pick_snippet(event_times: np.ndarray, fs: float, n_samples: int) -> tuple:
    """Return (i0, i1) of the 1-second window containing the most events."""
    if len(event_times) == 0:
        return 0, min(n_samples, int(fs))
    counts = np.bincount((event_times // int(fs)).astype(np.intp))
    best = int(np.argmax(counts))
    i0 = int(best * fs)
    i1 = min(n_samples, int((best + 1) * fs))
    return i0, i1


def list_wav_files(folder_path: str) -> list[str]:
    with os.scandir(folder_path) as entries:
        return sorted(e.name for e in entries
                      if e.name.lower().endswith(".wav") and e.is_file())


def read_wav(path: str) -> tuple[np.ndarray, int]:
    """Read WAV samples as floats, including scipy's integer PCM fallback."""
    try:
        return sf.read(path, always_2d=True)
    except (OSError, RuntimeError):
        fs, samples = _wavfile.read(path)
        data = samples.astype(np.float64)
        if samples.dtype.kind in "iu":
            info = np.iinfo(samples.dtype)
            midpoint = (int(info.max) - int(info.min) + 1) // 2
            if samples.dtype.kind == "u":
                data -= midpoint
            data /= midpoint
        if data.ndim == 1:
            data = data[:, None]
        return data, fs


def _read_recording(path: str, config: FishTrackingConfig) -> tuple[np.ndarray, int]:
    if os.path.getsize(path) == 0:
        raise ValueError("Empty WAV file")
    data, fs = read_wav(path)
    if len(data) < 2:
        raise ValueError("WAV contains fewer than two samples")
    if data.shape[1] != len(config.xy_meas):
        raise ValueError(f"Channel mismatch: got {data.shape[1]}, expected {len(config.xy_meas)}")
    if config.bp_high >= fs / 2:
        raise ValueError(f"Sample rate {fs} Hz is too low for a {config.bp_high:g} Hz cutoff")
    if not np.isfinite(data).all():
        raise ValueError("WAV contains non-finite samples")
    return data, fs


def _recording_separation(previous, current, nominal_dt):
    if previous is None or current[0] != previous[0] + 1:
        return None
    # Logger filenames contain the actual start time, including acquisition gaps.
    pattern = r"(.*?)(\d{8}T\d{6})\.wav"
    left, right = [re.fullmatch(pattern, name, re.I) for name in (previous[1], current[1])]
    if left is None and right is None:
        return nominal_dt
    if left is None or right is None or left[1] != right[1]:
        return None
    try:
        return (datetime.strptime(right[2], "%Y%m%dT%H%M%S")
                - datetime.strptime(left[2], "%Y%m%dT%H%M%S")).total_seconds()
    except ValueError:
        return None


def _pulse_endpoint(indices, boundary_index, samples, x, y, snaps, fs):
    """Summarize a short, locally regular run of pulses at a cluster edge."""
    if len(indices) < 8:
        return None
    intervals = np.diff(samples[indices]) / fs
    period = np.median(intervals)
    if (period <= 0 or np.any(intervals > 3.5 * period)
            or np.mean(np.abs(intervals - period) <= 0.2 * period) < 0.8):
        return None
    return PulseEndpoint(samples[indices[boundary_index]] / fs, np.median(x[indices]),
                         np.median(y[indices]), 1 / period, amplitude_fingerprint(snaps[indices]))


def process_folder(folder_path: str,
                   config: FishTrackingConfig,
                   progress_cb: ProgressCB = None,
                   signal_cb:   ProgressCB = None,
                   cluster_cb:  ProgressCB = None,
                   stop_flag:   Optional[Callable] = None,
                   envelope_cb: ProgressCB = None,
                   events_cb: ProgressCB = None,
                   recordings: tuple[tuple[int, str], ...] | None = None
                   ) -> tuple[list[FileResult], pd.DataFrame]:
    """Process all WAV files in *folder_path*.

    Args:
        folder_path:  path to directory containing 1-minute WAV files
        config:       FishTrackingConfig instance
        progress_cb:  optional callback(file_idx, total, fname, msg, result)
        signal_cb:    optional callback(fs, snippet, event_times, labels, fname)
        envelope_cb:  optional callback(envelope_snippet) for the same preview window
        events_cb:    optional callback(fs, filtered, event_samples, cluster_labels)
                      to extract short event windows across the recording
        cluster_cb:   optional callback(snaps, labels, fname) for accepted clusters
        stop_flag:    optional callable returning True to abort early
        recordings:   selected (one-based folder index, WAV filename) pairs in order

    Returns:
        (results, df), with a FileResult per visited WAV and one DataFrame row
        per matched detection. Skipped files have no sample rate.
    """
    if recordings is None:
        recordings = tuple(enumerate(list_wav_files(folder_path), start=1))
    if not recordings:
        raise ValueError(f"No WAV files found in: {folder_path}")
    if not 0 < config.bp_low < config.bp_high:
        raise ValueError("Bandpass low cutoff must be positive and below the high cutoff")
    if any(lo >= hi for lo, hi in (config.xlim, config.ylim)):
        raise ValueError("Tank bounds must increase on both axes")
    if not len(config.xy_meas):
        raise ValueError("Add at least one sensor position")
    if config.dt <= 0:
        raise ValueError("Seconds between files must be positive")

    if config.localization_method != "weighted_centroid":
        xy_grid = build_spatial_grid(config.xlim, config.ylim, config.grid_step)
        W_proto = precompute_spatial_weights(config.xy_meas, xy_grid, config.sigma_spatial)

    tracker = KalmanFishTracker(
        meas_sig_pos  = config.meas_sig_pos,
        meas_sig_f    = config.meas_sig_f,
        wander_1min   = config.wander_1min,
        freq_drift_1m = config.freq_drift_1m,
        xlim          = config.xlim,
        ylim          = config.ylim,
        hard_gate_pos = config.hard_gate_pos,
        hard_gate_f   = config.hard_gate_f,
        sig_gate      = config.sig_gate,
        max_miss      = config.max_miss,
    )

    results:    list[FileResult] = []
    track_rows: list[dict]       = []

    total = len(recordings)
    for file_idx, (file_number, fname) in enumerate(recordings):
        if stop_flag and stop_flag():
            break

        _cb(progress_cb, file_idx, total, fname, None, None)
        fs = None
        n_events = 0
        valid_stats, valid_fps = [], []
        message = None

        try:
            data, fs = _read_recording(os.path.join(folder_path, fname), config)
        except (OSError, RuntimeError, ValueError, EOFError) as exc:
            message = f"Skipped: {exc}"
        else:
            if config.notch_enabled:
                data = comb_notch_filter(data, fs, config.notch_hz, config.notch_Q,
                                         max_hz=config.bp_high + config.notch_hz)
            filtered = bandpass_filter(data, fs, config.bp_low,
                                       config.bp_high, config.bp_order)
            env = compute_envelope(filtered)
            raw_times = detect_peaks_all_channels(env, fs, config.min_pk_height,
                                                  config.mpd_ms)
            event_times = merge_event_times(raw_times, fs, config.merge_ms)
            n_events = len(event_times)
            labels = np.full(n_events, -1, dtype=int)

            if 0 < n_events and n_events >= config.min_events_for_fish:
                snaps = amplitude_snapshots(env, event_times)
                if config.localization_method == "weighted_centroid":
                    X, Y = localize_events_weighted_centroid(
                        snaps, config.xy_meas, config.top_n_electrodes)
                else:
                    X, Y = localize_events(snaps, W_proto, xy_grid)

                labels = cluster_events_dbscan(X, Y, config.eps_phys, config.min_pts)
                groups = labels
                if config.within_file_gap_s > 0:
                    groups = link_sequential_clusters(
                        event_times, X, Y, labels, fs, config.within_file_gap_s,
                        config.within_file_speed, config.eps_phys, config.hard_gate_f)
                stats = compute_cluster_stats(event_times, X, Y, groups, fs)
                for stat in stats:
                    members = np.unique(labels[groups == stat["label"]])
                    stat["spatial_labels"] = members.tolist()
                    if len(members) > 1:
                        # Silent gaps between linked groups do not count as observed duration.
                        stat["duration"] = sum(np.ptp(event_times[labels == k]) / fs for k in members)
                        _cb(progress_cb, file_idx, total, fname,
                            f"Temporal link: spatial clusters {members.tolist()}", None)
                fingerprints = compute_amp_fingerprints(snaps, groups)
                valid_stats, valid_fps = filter_valid_clusters(
                    stats, fingerprints, config.min_events_per_cluster,
                    config.min_dur_per_cluster, config.min_freq_hz, config.max_freq_hz,
                )
                if not valid_stats:
                    message = "No valid clusters" if stats else "No clusters found"
                valid = np.isin(groups, [s["label"] for s in valid_stats])
                labels[~valid] = -1
                if valid_stats and cluster_cb is not None:
                    _cb(cluster_cb, snaps[valid], labels[valid], fname)
            else:
                message = f"Too few events: {n_events}"

            if events_cb is not None:
                events_cb(fs, filtered, event_times, labels)
            if signal_cb is not None or envelope_cb is not None:
                i0, i1 = _pick_snippet(event_times, fs, len(filtered))
                if envelope_cb is not None:
                    envelope_cb(env[i0:i1].copy())
            if signal_cb is not None:
                window = (event_times >= i0) & (event_times < i1)
                _cb(signal_cb, float(fs), filtered[i0:i1].copy(),
                    (event_times[window] - i0) / fs, labels[window], fname)

        # Advance by one file slot even when the recording has no usable detections.
        order = sorted(range(len(valid_stats)), key=lambda i: -valid_stats[i]["freq"])
        valid_stats = [valid_stats[i] for i in order]
        valid_fps = [valid_fps[i] for i in order]
        centroids = np.array([[s["centroid_x"], s["centroid_y"]]
                              for s in valid_stats]).reshape(-1, 2)
        freqs = np.array([s["freq"] for s in valid_stats])
        endpoints = []
        separation = None
        if config.link_file_boundaries:
            previous = recordings[file_idx - 1] if file_idx else None
            separation = _recording_separation(previous, (file_number, fname), config.dt)
            for stat in valid_stats:
                indices = np.flatnonzero(groups == stat["label"])
                head = _pulse_endpoint(indices[:20], 0, event_times, X, Y, snaps, fs)
                tail = _pulse_endpoint(indices[-20:], -1, event_times, X, Y, snaps, fs)
                endpoints.append((head, tail))
        tracker.update(centroids, freqs, valid_fps, config.dt,
                       endpoints=endpoints or None, start_separation=separation)

        for line in tracker.last_log:
            _cb(progress_cb, file_idx, total, fname, line, None)

        fish_list = []
        for t in tracker.matched_tracks:
            detection = valid_stats[t.detection_index]
            assigned = groups == detection["label"]
            fish_list.append({
                "id":    t.id,
                "cluster_label": int(detection["label"]),
                "spatial_labels": detection["spatial_labels"],
                "x":     float(t.x[0]),
                "y":     float(t.x[1]),
                "freq":  float(t.x[4]),
                "std_x": detection["std_x"],
                "std_y": detection["std_y"],
                "trajectory": estimate_trajectory(event_times[assigned], X[assigned],
                                                  Y[assigned], fs),
            })
            track_rows.append({
                "file_idx":  file_number,
                "filename":  fname,
                "track_id":  t.id,
                "x_cm":      float(t.x[0]),
                "y_cm":      float(t.x[1]),
                "freq_hz":   float(t.x[4]),
                "std_x_cm":  detection["std_x"],
                "std_y_cm":  detection["std_y"],
            })

        result = FileResult(
            filename=fname, fs=fs,
            n_events=n_events,
            n_clusters=sum(len(s["spatial_labels"]) for s in valid_stats),
            fish=fish_list, message=message, file_number=file_number,
        )
        results.append(result)
        _cb(progress_cb, file_idx, total, fname, message, result)

    cols = ["file_idx", "filename", "track_id", "x_cm", "y_cm", "freq_hz", "std_x_cm", "std_y_cm"]
    df   = pd.DataFrame(track_rows) if track_rows else pd.DataFrame(columns=cols)

    return results, df


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _cb(fn, *args):
    if fn is not None:
        fn(*args)
