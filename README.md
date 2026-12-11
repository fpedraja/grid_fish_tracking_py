# Grid Fish Tracking — Python Port

Python + PyQt5 port of the MATLAB electric fish tracking system ([AUD_teensy9.m](https://github.com/fpedraja/Grid_fish_tracking)).

Detects and tracks weakly electric fish (EOD signals) from multi-channel WAV recordings produced by the TeeGrid R40 logger (8 channels, 20 kHz).

## Features

- Optional 50/60 Hz comb notch filter to remove powerline interference before bandpass
- Bandpass filter (300–2000 Hz) + Hilbert envelope peak detection
- Two localization methods: Gaussian spatial grid (argmax) or weighted centroid (Henninger et al. 2020 JEB)
- DBSCAN spatial clustering of EOD events per file
- Kalman filter tracker with Hungarian assignment across files
- PyQt5 GUI with:
  - 2-D tank track map (fish trajectories) with exact grid bounds
  - EOD frequency vs file index plot, colour-coded per fish — below the track map
  - Full-file waveform view with 3 ms of signed, filtered signal around each EOD on all channels
  - PCA scatter plot of amplitude fingerprints, coloured by per-file cluster
  - Live log and results table
  - CSV export

---

## Installation

### 1. Install Miniconda (if not already installed)

Download from https://docs.conda.io/en/latest/miniconda.html

### 2. Create the environment

```bash
conda create -n fish_tracker python=3.11 -y
conda activate fish_tracker
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the GUI

On Windows, double-click **Launch Fish Tracker.cmd** if the project has a
local `.venv` environment. With the named Conda environment above, run:

```bash
conda activate fish_tracker
python main.py
```

---

## Usage

1. Click **Browse…** and select a folder containing 1-minute WAV files from the TeeGrid R40 recorder (8 channels, 20 kHz).
2. Adjust parameters in the left panel if needed (see below).
3. Set **Files** to the first and last WAV numbers you want to analyze, then click
   **Start**. Both endpoints are included. The default **1 to Last** runs the
   whole folder in alphabetical filename order. Folder file numbers are kept in
   the plots and CSV. A new run starts tracking at the first selected file.
   **Pause** finishes the current file and lets you review completed files.
   **Resume** continues the same run with its fish IDs and previews intact.
   Keep the viewer open while paused. **Stop** ends the run and lets you export
   the results collected so far.
4. Switch to the **Tracks & Signals** tab to see:
   - Fish track map — top left. Each line joins median EOD positions in successive
     half-second windows for one assigned ID. An open circle marks the first
     estimated position and a filled dot marks the last. Hover over an endpoint
     for its file, time and coordinates. Gaps longer than half a second and
     recording boundaries break the line. By default the map includes all paths
     up to the selected WAV. Choose **Fish tracks: selected file** to view one recording.
   - EOD frequency vs file index — bottom left, same fish colours as the track map
   - EOD waveforms at their original times — top right. Choose **Track colors**
     to color the waveform and PCA plot by fish ID, or **Cluster colors**
     to inspect both by spatial cluster. Use
     **All EODs** to filter by ID or cluster. Unassigned events appear grey.
     Click a triangle to zoom in and **Full file** to return to the overview.
     The **Detection threshold** tab shows the separate one-second envelope preview.
   - PCA scatter of the selected file's amplitude fingerprints — bottom right
5. Use the **File** slider while paused or after processing to review each file's original filtered
   preview and its cluster markers. The table and log show files with no tracks
   and files skipped because their audio could not be analyzed.
6. Click **⬇ Export CSV** to save track data.

---

## Key Parameters

| Parameter | Viewer default | Description |
|-----------|---------|-------------|
| `notch_enabled` | off | Enable 50/60 Hz comb notch filter (removes powerline harmonics) |
| `notch_hz` | 50 Hz | Powerline fundamental frequency (50 Hz in Uruguay/Europe, 60 Hz in Americas) |
| `notch_Q` | 30 | Notch quality factor — higher = narrower notch per harmonic |
| `localization_method` | gaussian_grid | `gaussian_grid` or `weighted_centroid` (Henninger et al. 2020) |
| `top_n_electrodes` | 4 | Electrodes used per event in weighted centroid mode |
| `bp_low / bp_high` | 300 / 2000 Hz | Bandpass filter range |
| `min_pk_height` | 0.000500 | Envelope amplitude threshold for EOD detection |
| `min_events_for_fish` | 600 | Minimum EOD events per file before clustering |
| `eps_phys` | 5 cm | DBSCAN neighbourhood radius |
| `min_pts` | 60 | DBSCAN minimum cluster size |
| Within-file ID linking: Max gap | 20 s | Maximum seconds between spatial clusters considered for one fish ID |
| Within-file ID linking: Max speed | 60 cm/s | Allowed apparent displacement between cluster endpoints is Eps plus speed times elapsed seconds |
| `min_events_per_cluster` | 200 | Minimum events per valid cluster |
| `hard_gate_pos` | 60 cm | Kalman tracker max position jump between files |
| Tracker Gates → Link EODs across files | On | Gives priority to a unique match between the last pulse train of one file and the first of the next. Compares pulse spacing, position and relative channel amplitudes over up to 20 pulses at each end. |
| `hard_gate_f` | 6 Hz | Maximum frequency difference for linking and tracking |
| `freq_drift_1m` | 0.8 Hz | Expected frequency drift over one minute |
| `max_miss` | 10 | Files a track can coast without a detection |

### Notch filter

If you see 50/60 Hz powerline interference in the signal viewer, enable the **Notch Filter** in the Parameters panel.
Set `notch_hz` to the frequency of the interference. The app uses a comb when
the sample rate is an integer multiple of that frequency and individual harmonic
notches near the passband otherwise. Increase `notch_Q` for narrower notches.

### Localization method

Two methods are available in the **Localization** section of the Parameters panel:

- **Gaussian grid (argmax)** — precomputes a Gaussian spatial kernel over a dense 1 cm grid and picks the grid point with the highest weighted score. Resolution is limited to the grid step. Controlled by `sigma_spatial`.
- **Weighted centroid (Henninger 2020)** — implements the method from [Henninger et al. (2020) JEB](https://journals.biologists.com/jeb/article/223/3/jeb206342/223694): `r̂ = Σ(√Aᵢ · rᵢ) / Σ(√Aᵢ)` using only the `top_n_electrodes` with the largest amplitude per event. Gives sub-electrode-spacing precision and is simpler to interpret. Recommended starting point: `top_n_electrodes = 4`.

### Tuning tips

- For a moving fish split across several spatial clusters in one WAV, set
  **Within-file ID linking → Max gap (s)** to the longest interruption you
  are willing to bridge. Linking considers consecutive groups. When their
  spans overlap, it also checks whether the pooled detections maintain a
  single regular pulse train as the spatial labels change. It estimates the
  period from stable stretches within each group and checks for bursts of
  short intervals that suggest interleaved pulse trains. It compares positions and pulse intervals
  near the transition and uses **Hard gate freq** for the allowed rate change.
  The Results table counts assigned fish. Track colors show the shared ID
  in the waveform and PCA plot. Cluster colors show the original spatial
  groups. Longer gaps can also link two different fish that
  appear successively.
- If you see many **"No clusters found"** with fish clearly visible in the signal viewer, increase `eps_phys` (try 40–60 cm) or reduce `min_pts` (try 20).
- If spurious low-frequency tracks appear, set `min_freq_hz` above their frequency
  only if expected fish discharge rates are higher.
- `min_events_for_fish` can be lowered if recordings are shorter than 60 s.

---

## Sensor geometry

Default layout matches the TeeGrid R40 with 8 hydrophones in a 80 × 120 cm tank:

```
ch1 (0,0)    ch2 (0,80)
ch3 (40,0)   ch4 (40,40)   ch5 (40,80)   ch6 (40,120)
ch7 (80,40)  ch8 (80,120)
```

Edit the **Sensor geometry** section in the Parameters panel to match your setup.

---

## File format

The default sensor geometry expects eight channels in the order shown above.
The default TeeGrid sample rate is 20 kHz. Other sample rates are accepted when
the configured upper bandpass cutoff is below Nyquist. The app tries SciPy if
the primary WAV reader cannot open a file.

Files are processed in filename order. Name files so alphabetical order
matches recording order and set **Seconds between files** to the recording
cadence. Each WAV file counts as one tracker step, including unreadable files
and files without accepted clusters.

---

## Output CSV columns

| Column | Description |
|--------|-------------|
| `file_idx` | File index (1-based) |
| `filename` | WAV filename |
| `track_id` | Inferred track ID within the run |
| `x_cm` | Estimated X position (cm) |
| `y_cm` | Estimated Y position (cm) |
| `freq_hz` | Estimated EOD frequency (Hz) |
| `std_x_cm` | Standard deviation of localized events along X within the assigned cluster (cm) |
| `std_y_cm` | Standard deviation of localized events along Y within the assigned cluster (cm) |

Track IDs and positions are estimates. Fish close together can share a spatial
cluster, and a fish may receive a new ID after a gap. To measure localization
and identity accuracy, compare the output with recordings that have known or
independently annotated fish positions and identities.
