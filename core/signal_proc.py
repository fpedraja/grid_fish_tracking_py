"""Signal processing: filtering, envelope extraction, peak detection, event merging."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, lfilter, hilbert, find_peaks, iircomb, iirnotch, sosfilt


def comb_notch_filter(data: np.ndarray, fs: float,
                      freq: float = 60.0, Q: float = 30.0,
                      max_hz: float | None = None) -> np.ndarray:
    """Remove powerline fundamental and all harmonics with an IIR comb notch filter.

    Args:
        data: (N x C) raw audio samples
        fs:   sample rate (Hz)
        freq: powerline fundamental frequency (Hz) — typically 50 or 60
        Q:    quality factor; higher = narrower notch per harmonic
        max_hz: highest relevant harmonic when a comb cannot use the sample rate

    Returns:
        Filtered data (N x C).
    """
    if np.isclose(round(fs / freq) * freq, fs, rtol=0, atol=1e-9):
        b, a = iircomb(freq, Q, ftype='notch', fs=fs)
        return lfilter(b, a, data, axis=0)

    limit = fs / 2 if max_hz is None else min(fs / 2, max_hz)
    sections = []
    for harmonic in np.arange(freq, limit, freq):
        # Use the same absolute bandwidth at each harmonic as the comb.
        b, a = iirnotch(harmonic, Q * harmonic / freq, fs=fs)
        sections.append(np.concatenate((b, a)))
    return sosfilt(sections, data, axis=0) if sections else data


def bandpass_filter(data: np.ndarray, fs: float,
                    low_hz: float = 300.0, high_hz: float = 2000.0,
                    order: int = 3) -> np.ndarray:
    """Causal Butterworth bandpass filter.

    Args:
        data:   (N x C) raw audio samples
        fs:     sample rate (Hz)
        low_hz: lower cutoff (Hz)
        high_hz: upper cutoff (Hz)
        order:  filter order

    Returns:
        Filtered data (N x C).
    """
    nyq = fs / 2.0
    Wn = [low_hz / nyq, high_hz / nyq]
    sos = butter(order, Wn, btype="bandpass", output="sos")
    return sosfilt(sos, data, axis=0)


def compute_envelope(filtered: np.ndarray) -> np.ndarray:
    """Hilbert envelope, squared, baseline-subtracted, non-negative.

    Squaring pushes signal energy well above noise and compresses the
    dynamic range for the downstream localization step.

    Args:
        filtered: (N x C) bandpass-filtered data

    Returns:
        Envelope (N x C), non-negative.
    """
    env = np.abs(hilbert(filtered, axis=0))            # (N x C)
    env -= np.median(env, axis=0, keepdims=True)       # per-channel baseline
    np.maximum(env, 0.0, out=env)
    env **= 2                                          # square to separate signal from noise
    return env


def detect_peaks_all_channels(env: np.ndarray, fs: float,
                               min_peak_height: float,
                               mpd_ms: float) -> np.ndarray:
    """Detect peaks on every channel and pool sample indices.

    Args:
        env:              (N x C) envelope
        fs:               sample rate (Hz)
        min_peak_height:  minimum envelope value to count as a peak
        mpd_ms:           minimum peak distance in milliseconds

    Returns:
        Sorted array of sample indices (int64).
    """
    mpd = max(1, int(round(mpd_ms / 1000.0 * fs)))
    all_locs = []
    for c in range(env.shape[1]):
        locs, _ = find_peaks(env[:, c], height=min_peak_height, distance=mpd)
        all_locs.append(locs)
    if not all_locs:
        return np.array([], dtype=np.int64)
    return np.sort(np.concatenate(all_locs).astype(np.int64))


def merge_event_times(all_times: np.ndarray, fs: float,
                      merge_ms: float) -> np.ndarray:
    """Remove near-simultaneous duplicate detections across channels.

    Args:
        all_times: sorted sample indices from all channels
        fs:        sample rate (Hz)
        merge_ms:  merge window in milliseconds

    Returns:
        De-duplicated sorted array of sample indices.
    """
    if len(all_times) == 0:
        return all_times
    merge_samp = max(1, int(round(merge_ms / 1000.0 * fs)))
    diffs = np.diff(all_times)
    keep = np.concatenate([[True], diffs >= merge_samp])
    return all_times[keep]


def eod_windows(filtered: np.ndarray, samples: np.ndarray, fs: float) -> np.ndarray:
    """Signed waveforms within 1.5 ms of each detection, NaN outside the file."""
    radius = max(1, round(0.0015 * fs))
    windows = np.full((len(samples), 2 * radius + 1, filtered.shape[1]),
                      np.nan, dtype=np.float32)
    for column, offset in enumerate(range(-radius, radius + 1)):
        indices = samples + offset
        valid = (indices >= 0) & (indices < len(filtered))
        windows[valid, column] = filtered[indices[valid]]
    return windows


def amplitude_snapshots(env: np.ndarray, event_times: np.ndarray) -> np.ndarray:
    """Extract multi-channel envelope amplitude at each event.

    Args:
        env:         (N x C) envelope
        event_times: (E,) sample indices

    Returns:
        (E x C) amplitude matrix.
    """
    return env[event_times, :]
