import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from scipy.io import wavfile

from core.kalman_tracker import KalmanFishTracker, PulseEndpoint
from core.clustering import link_sequential_clusters
from core.localization import estimate_trajectory
from core.signal_proc import comb_notch_filter
from pipeline import FishTrackingConfig, _recording_separation, process_folder, read_wav


class TrackingRegressions(unittest.TestCase):
    def test_file_boundary_continuity_preserves_two_ids_when_medians_cross(self):
        tracker = KalmanFishTracker()
        sig = np.array([1., 0.])
        x = np.array([[20., 10.], [50., 30.]])
        def edges(sec, positions):
            return [PulseEndpoint(sec, *xy, 50., sig) for xy in positions]
        tails = edges(59.99, x)
        heads = edges(0.01, x[::-1])
        tracker.update(x, [40., 55.], [sig, sig], endpoints=[(None, t) for t in tails])
        tracker.update(x, [40., 55.], [sig, sig], endpoints=[(h, None) for h in heads],
                       start_separation=60)
        self.assertEqual([(t.id, t.detection_index) for t in tracker.matched_tracks],
                         [(1, 1), (2, 0)])

    def test_boundary_override_requires_unique_evidence_and_short_recording_gap(self):
        sig = np.array([1.])
        tail = PulseEndpoint(59.99, 20, 10, 50, sig)
        head = PulseEndpoint(0.01, 20, 10, 50, sig)
        for n, separation in [(2, 60), (1, 61), (1, None)]:
            with self.subTest(n=n, separation=separation):
                tracker = KalmanFishTracker()
                tracker.update(np.array([[20., 10.]]), [40.], [sig], endpoints=[(None, tail)])
                tracker.update(np.tile([[20., 10.]], (n, 1)), [55.]*n, [sig]*n,
                               endpoints=[(head, None)]*n, start_separation=separation)
                self.assertTrue(all(t.id != 1 for t in tracker.matched_tracks))
        prev = (1, "logger4-20260129T235900.wav")
        self.assertEqual(_recording_separation(prev, (2, "logger4-20260130T000100.wav"), 60), 120)
        self.assertIsNone(_recording_separation(prev, (3, "logger4-20260130T000100.wav"), 60))

    def test_single_pulse_train_revisits_a_spatial_group(self):
        samples = np.arange(150) * 20
        labels = np.repeat([0, 1, 0, 1, 2], 30)
        x = np.linspace(0, 20, len(samples))
        def link(times, groups, xx):
            return link_sequential_clusters(times, xx, np.zeros_like(xx), groups,
                                            1000, 20, 60, 5, 6)
        np.testing.assert_array_equal(link(samples, labels, x), np.zeros_like(labels))
        # A spatially implausible jump blocks the pooled-train interpretation.
        jumped = link(samples, labels, x + (labels == 1) * 150)
        self.assertNotEqual(jumped[0], jumped[30])
        # A second train briefly fires between the first train's pulses.
        extra = samples[15:23] + 8
        times = np.r_[samples, extra]
        order = np.argsort(times)
        mixed = link(times[order], np.r_[labels, np.ones(len(extra), int)][order],
                     np.r_[x, x[15:23]][order])
        self.assertGreater(len(np.unique(mixed)), 1)

    def test_temporal_links_require_isolation_rate_and_reachable_position(self):
        labels = np.repeat([0, 1, 2], 12)
        samples = np.tile(np.arange(12) * 20, 3) + np.repeat([0, 700, 1400], 12)
        x = np.repeat([0., 10., 20.], 12)
        def link(times, positions, gap=1):
            order = np.argsort(times)
            return link_sequential_clusters(times[order], positions[order], x[order]*0,
                                            labels[order], 1000, gap, 50, 5, 2)
        np.testing.assert_array_equal(link(samples, x), np.zeros_like(labels))
        np.testing.assert_array_equal(link(samples, x, gap=.1), labels)
        np.testing.assert_array_equal(link(samples, x*10), labels)
        slower = samples.copy()
        slower[labels == 1] += np.arange(12) * 10
        np.testing.assert_array_equal(link(slower, x), labels)
        overlap = samples.copy()
        overlap[labels == 1] -= 690
        np.testing.assert_array_equal(link(overlap, x), labels[np.argsort(overlap)])

    def test_trajectory_preserves_turns_and_separates_detection_gaps(self):
        samples = np.array([10, 20, 30, 55, 65, 75, 105, 115, 125, 189])
        x = np.array([1, 2, 90, 11, 12, 13, 4, 3, 2, 25])
        y = 2 * x
        outward_and_back, isolated = estimate_trajectory(samples, x, y, fs=100)
        np.testing.assert_allclose(outward_and_back,
                                   [[0.2, 2, 4], [0.65, 12, 24], [1.15, 3, 6]])
        np.testing.assert_allclose(isolated, [[1.89, 25, 50]])
        self.assertEqual(estimate_trajectory(samples[:0], x[:0], y[:0], 100), [])

    def test_unusable_and_quiet_files_age_tracks_and_keep_file_indices(self):
        fs = 20_000
        period = fs // 40
        t = np.arange(period)
        pulse = 0.8 * np.sin(2 * np.pi * 900 * t / fs) * np.exp(-((t - 150) / 32) ** 2)
        gains = np.array([0.02, 0.03, 0.10, 1, 0.08, 0.02, 0.08, 0.02])
        audio = np.tile(pulse[:, None] * gains, (4 * 40, 1))
        config = FishTrackingConfig(min_events_for_fish=30, min_pts=10,
                                    min_events_per_cluster=30, min_dur_per_cluster=1,
                                    max_miss=1)
        previews = {}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            sf.write(folder / "01.wav", audio, fs)
            (folder / "02.wav").write_bytes(b"invalid WAV")
            sf.write(folder / "03.wav", np.zeros((fs, 8)), fs)
            sf.write(folder / "04.WAV", audio, fs)

            def record_preview(rate, snippet, times, labels, filename):
                self.assertEqual(rate, fs)
                self.assertEqual(snippet.shape, (fs, 8))
                self.assertEqual(len(times), len(labels))
                previews[filename] = labels

            results, rows = process_folder(tmp, config, signal_cb=record_preview)

        self.assertEqual([r.n_clusters for r in results], [1, 0, 0, 1])
        self.assertIsNone(results[1].fs)
        self.assertEqual(results[2].fs, fs)
        self.assertEqual(rows.file_idx.tolist(), [1, 4])
        self.assertEqual(rows.track_id.tolist(), [1, 2])
        np.testing.assert_allclose(rows.freq_hz, 40, atol=0.1)
        self.assertTrue(np.all(previews["01.wav"] == 0))
        self.assertTrue(np.all(previews["04.WAV"] == 0))
        self.assertEqual(previews["03.wav"].size, 0)
        self.assertNotIn("02.wav", previews)

    def test_tracker_noise_follows_position_velocity_axis_pairs(self):
        tracker = KalmanFishTracker()
        q = tracker._Q(60)
        self.assertEqual(q[0, 0], q[1, 1])
        self.assertEqual(q[0, 2], q[1, 3])
        self.assertGreater(q[0, 2], 0)
        self.assertEqual(q[0, 1], 0)
        self.assertEqual(q[2, 3], 0)
        np.testing.assert_allclose(tracker._Q(30)[4, 4], q[4, 4] / 2)

    def test_scipy_pcm_fallback_matches_soundfile(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "format.wav"
            for source in (np.array([0, 128, 255], dtype=np.uint8),
                           np.array([-2**31, 0, 2**31 - 1], dtype=np.int32),
                           np.array([-2.0, 0.25, 2.0], dtype=np.float32)):
                with self.subTest(dtype=source.dtype):
                    wavfile.write(path, 20_000, source)
                    expected, _ = read_wav(path)
                    with patch("pipeline.sf.read", side_effect=RuntimeError("use SciPy")):
                        actual, fs = read_wav(path)
                    self.assertEqual(fs, 20_000)
                    np.testing.assert_allclose(actual, expected)

    def test_notches_when_sample_rate_is_not_divisible_by_mains_frequency(self):
        fs = 20_000
        t = np.arange(2 * fs) / fs
        interference = np.sin(2 * np.pi * 600 * t)
        other_signal = np.sin(2 * np.pi * 925 * t)
        filtered = comb_notch_filter((interference + other_signal)[:, None],
                                     fs, 60, 30, max_hz=2000)[fs:, 0]
        self.assertLess(abs(np.mean(filtered * interference[fs:])), 0.02)
        self.assertGreater(np.mean(filtered * other_signal[fs:]), 0.45)
