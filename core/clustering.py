"""DBSCAN clustering, per-cluster statistics, and amplitude fingerprints."""

import numpy as np
from sklearn.cluster import DBSCAN


def cluster_events_dbscan(X: np.ndarray, Y: np.ndarray,
                           eps_phys: float = 20.0,
                           min_pts: int = 60) -> np.ndarray:
    """Cluster localized EOD events with DBSCAN.

    Args:
        X, Y:      (E,) event positions in cm
        eps_phys:  neighbourhood radius in cm
        min_pts:   minimum cluster size

    Returns:
        labels: (E,) integer labels (-1 = noise).
    """
    coords = np.column_stack([Y, X])          # match MATLAB [Y X] convention
    # Many events land on the same grid point. Keep their density contribution
    # without giving DBSCAN an identical neighborhood for every event.
    points, first, inverse, counts = np.unique(
        coords, axis=0, return_index=True, return_inverse=True, return_counts=True)
    order = np.argsort(first)
    model = DBSCAN(eps=eps_phys, min_samples=min_pts).fit(
        points[order], sample_weight=counts[order])
    point_labels = np.empty(len(points), dtype=int)
    point_labels[order] = model.labels_
    return point_labels[inverse.ravel()]


def compute_cluster_stats(event_times: np.ndarray,
                           X: np.ndarray, Y: np.ndarray,
                           labels: np.ndarray,
                           fs: float) -> list:
    """Compute per-cluster centroid, frequency, duration, and event count.

    Frequency is estimated as 1 / median(ISI) for robustness against
    outlier inter-spike intervals.

    Args:
        event_times: (E,) sample indices of merged events
        X, Y:        (E,) localized positions in cm
        labels:      (E,) DBSCAN labels
        fs:          sample rate (Hz)

    Returns:
        List of dicts with keys:
        label, count, duration, centroid_x, centroid_y, freq.
    """
    t_sec = event_times / fs
    unique_labels = np.unique(labels[labels >= 0])
    stats = []
    for k in unique_labels:
        mask = labels == k
        ev_t = np.sort(t_sec[mask])
        freq = np.nan
        if len(ev_t) >= 2:
            isis = np.diff(ev_t)
            med_isi = np.median(isis)
            if med_isi > 0:
                freq = 1.0 / med_isi
        stats.append({
            "label":      int(k),
            "count":      int(mask.sum()),
            "duration":   float(ev_t[-1] - ev_t[0]) if len(ev_t) >= 2 else 0.0,
            "centroid_x": float(np.median(X[mask])),
            "centroid_y": float(np.median(Y[mask])),
            "std_x":      float(np.std(X[mask])),
            "std_y":      float(np.std(Y[mask])),
            "freq":       float(freq),
        })
    return stats


def _one_continuous_train(samples, x, y, labels, fs, max_gap, max_speed,
                          position_tolerance, max_rate_difference):
    """Test a single-train explanation when spatial labels change mid-train."""
    assigned = np.flatnonzero(labels >= 0)
    times = samples / fs
    intervals = np.diff(times[assigned])
    if not len(intervals) or intervals.max() > max_gap:
        return False

    # Learn the pulse period from stretches of consecutive events with the same
    # spatial label. Isolated label changes cannot establish a pulse rate.
    transitions = np.flatnonzero(np.diff(labels[assigned]) != 0) + 1
    runs = [run for run in np.split(assigned, transitions) if len(run) >= 8]
    if {labels[run[0]] for run in runs} != set(labels[assigned]):
        return False
    periods = np.array([np.median(np.diff(times[run])) for run in runs])
    period = np.median(periods)
    if np.any(np.abs(1 / periods - 1 / period) > max_rate_difference):
        return False
    # Require most pooled intervals to fit one clock. Also veto a brief burst
    # of interleaving that would disappear in whole-file percentiles.
    if np.mean(np.abs(intervals - period) <= 0.2 * period) < 0.90:
        return False
    short = np.r_[0, np.cumsum(intervals < 0.65 * period)]
    width = min(20, len(intervals))
    if np.any(short[width:] - short[:-width] >= 3):
        return False

    for previous, following in zip(runs, runs[1:]):
        if labels[previous[-1]] == labels[following[0]]:
            continue
        tail, head = previous[-20:], following[:20]
        if times[head[0]] - times[tail[-1]] > max_gap:
            return False
        if abs(1 / np.median(np.diff(times[tail])) -
               1 / np.median(np.diff(times[head]))) > max_rate_difference:
            return False
        # Each median position represents a window; measure elapsed time
        # between those windows' median timestamps.
        dt = np.median(times[head]) - np.median(times[tail])
        distance = np.hypot(np.median(x[tail]) - np.median(x[head]),
                            np.median(y[tail]) - np.median(y[head]))
        if distance > position_tolerance + max_speed * dt:
            return False
    return True


def link_sequential_clusters(samples, x, y, labels, fs, max_gap, max_speed,
                             position_tolerance, max_rate_difference):
    """Link successive, non-overlapping spatial groups within one recording.

    Use the median positions and pulse intervals of the last/first 20 events.
    Groups with overlapping spans can share an ID if the pooled events support
    a continuous pulse train. Preserve the input spatial labels for review.
    """
    groups = [np.flatnonzero(labels == k) for k in np.unique(labels[labels >= 0])]
    groups.sort(key=lambda idx: samples[idx[0]])
    linked = labels.copy()
    if len(groups) < 2:
        return linked
    starts = np.array([samples[idx[0]] for idx in groups])
    ends = np.array([samples[idx[-1]] for idx in groups])
    if (np.any(starts[1:] <= np.maximum.accumulate(ends[:-1]))
            and _one_continuous_train(samples, x, y, labels, fs, max_gap, max_speed,
                                      position_tolerance, max_rate_difference)):
        linked[labels >= 0] = labels[groups[0][0]]
        return linked
    isolated = np.ones(len(groups), dtype=bool)
    isolated[1:] &= starts[1:] > np.maximum.accumulate(ends[:-1])
    isolated[:-1] &= ends[:-1] < starts[1:]
    for i in range(1, len(groups)):
        left, right = groups[i - 1], groups[i]
        gap = (starts[i] - ends[i - 1]) / fs
        if not (isolated[i - 1] and isolated[i] and 0 < gap <= max_gap):
            continue
        if min(len(left), len(right)) < 8:
            continue
        tail, head = left[-20:], right[:20]
        rate_left = fs / np.median(np.diff(samples[tail]))
        rate_right = fs / np.median(np.diff(samples[head]))
        distance = np.hypot(np.median(x[tail]) - np.median(x[head]),
                            np.median(y[tail]) - np.median(y[head]))
        if (abs(rate_right - rate_left) <= max_rate_difference
                and distance <= position_tolerance + max_speed * gap):
            linked[right] = linked[left[-1]]
    return linked


def amplitude_fingerprint(snaps):
    """Median relative channel amplitudes across a nonempty group of EODs."""
    values = np.maximum(snaps, 0.0) ** 0.25
    sums = values.sum(axis=1, keepdims=True)
    values /= np.where(sums > 0, sums, 1)
    fp = np.median(values, axis=0)
    if not np.any(fp):
        fp[0] = 1.0
    return fp / np.linalg.norm(fp)


def compute_amp_fingerprints(snaps: np.ndarray,
                              labels: np.ndarray,
                              min_events: int = 20) -> dict:
    """Build an L2-normalised amplitude fingerprint per cluster.

    Fourth-root compression (softer than cube-root) is used here so that
    the fingerprint captures relative channel activations faithfully.

    Args:
        snaps:      (E x C) amplitude snapshots
        labels:     (E,) DBSCAN labels
        min_events: minimum events required to form a fingerprint

    Returns:
        Dict mapping label (int) -> fingerprint (C,) array.
    """
    fingerprints = {}
    for k in np.unique(labels[labels >= 0]):
        mask = labels == k
        if mask.sum() < min_events:
            continue
        fingerprints[int(k)] = amplitude_fingerprint(snaps[mask])
    return fingerprints


def filter_valid_clusters(stats: list, fingerprints: dict,
                           min_events: int = 200,
                           min_dur: float = 5.0,
                           min_freq: float = 5.0,
                           max_freq: float = 120.0) -> tuple:
    """Keep clusters that pass all quality thresholds.

    Args:
        stats:         output of compute_cluster_stats()
        fingerprints:  output of compute_amp_fingerprints()
        min_events:    minimum number of events in the cluster
        min_dur:       minimum duration spanned by the cluster (s)
        min_freq:      minimum discharge frequency (Hz)
        max_freq:      maximum discharge frequency (Hz)

    Returns:
        (valid_stats, valid_fps) – parallel lists of passing clusters.
    """
    valid_stats, valid_fps = [], []
    for s in stats:
        if (s["count"] >= min_events and
                s["duration"] >= min_dur and
                np.isfinite(s["freq"]) and
                min_freq <= s["freq"] <= max_freq):
            valid_stats.append(s)
            valid_fps.append(fingerprints.get(s["label"]))
    return valid_stats, valid_fps
