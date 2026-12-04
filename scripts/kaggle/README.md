# scripts/kaggle - P3.2 track-cache build

This folder prepares the **P3.2 track cache**: YOLO11n + ByteTrack over every real
and synthetic ACCIDENT video, one compressed track file per video, built on Kaggle
GPU with the frozen **v1** perception config.

| File | Purpose |
|---|---|
| `build_track_cache.ipynb` | The Kaggle notebook the user runs on GPU. Self-contained, resumable **within and across sessions**; asserts a GPU and the 4,238-video count before the loop; prints its config; writes a failure list and a completed manifest. Contains the numbered upload/run/resume/download steps. |
| `track_cache_lib.py` | The single source of truth for the pure, GPU-free helper logic (config load + hash, detector-hash verification, video enumeration with real-videos nesting tolerance, output-key/resume logic, decoded-stream indexing, box normalisation, record serialisation, and the cross-session checkpoint helpers `should_checkpoint`/`dataset_metadata`/`restore_checkpoint_dir`). The notebook embeds this file **verbatim** in one cell. |

## Preparation vs. the user's action

- **Preparation (this folder, done by the DATA_DEV agent):** the notebook, the
  helper module and `tests/test_track_cache_lib.py`. Running the full GPU pass is
  not part of preparation; this machine is CPU-only.
- **The user's action (the P3.2 acceptance):** upload the data and the frozen
  config to Kaggle, run the notebook on GPU, and download the result to
  `data/cache/tracks/v1/`. The acceptance is met when there are **4,238** per-video
  files (or every missing file is listed with its error) and a 5-video CPU re-run
  matches the cache within tolerance. That check is done after the cache exists.

## Run it as a batch commit (NOT an interactive overnight session)

Use **Save Version -> "Save & Run All (Commit)"**. A committed batch run is not
subject to the interactive idle-timeout that cancelled the earlier overnight run,
and it checkpoints its progress to a Kaggle Dataset as it goes.

**Cross-session resume.** Kaggle only persists `/kaggle/working` when a run fully
completes; a cancelled or timed-out run discards it. To survive that, the notebook:

- every ~250 completed videos, and once at the end, **publishes the whole output
  dir** (per-video `.json.gz` + `_completed.jsonl` + `_failures.jsonl` +
  `cache_manifest.json`) to a private Kaggle Dataset (slug
  `rads-track-cache-v1-partial`), **creating it on the first push** and adding a
  new version each time (idempotent; a push failure only logs a warning and never
  kills the loop). The upload uses **`kagglehub.dataset_upload`** (the current,
  supported path), falling back to the classic `KaggleApi` only if kagglehub is
  unavailable — some kernels ship an old `kaggle` client whose
  `dataset_create_*` fails with `KaggleObject.from_dict() ... 'token'`, which the
  kagglehub path avoids;
- at startup, **before** the resume scan, restores that dataset into
  `/kaggle/working/tracks_v1` when it is attached (a safe no-op on the first run,
  and it never overwrites a newer local file with an older checkpoint copy), then
  prints a **RESUME BANNER** of done / remaining.

**If the run is cancelled or times out, just re-commit** (Save & Run All again)
with `rads-track-cache-v1-partial` attached as an input dataset. It restores the
last checkpoint and continues. **Repeat until `remaining == 0`.** The Paths cell
**auto-detects** where that partial dataset is mounted (whether Kaggle mounts it
at `/kaggle/input/<slug>/` or at `/kaggle/input/datasets/<owner>/<slug>/`), so you
do not need to hard-code `PARTIAL_INPUT_DIR`; the printed `partial mount (detected)`
and `[restore] from auto-detected ...` lines show the path it found.

The cross-session checkpoint needs Kaggle API credentials. On Kaggle your account
token is injected automatically when you run your own notebook, so both
`kagglehub` and `api.authenticate()` work with no extra setup; set `KAGGLE_OWNER`
in the Paths cell to your Kaggle username.

## What the notebook guarantees

- Loads all detector/tracker settings from `data/cache/tracks/v1/cache_config.yaml`
  (not hard-coded); pins `ultralytics==8.4.160` and also writes the frozen ByteTrack
  params to a local `bytetrack.yaml` it passes to the tracker.
- **Asserts a CUDA GPU is available** near the top and fails loudly on CPU, so a run
  never silently proceeds without a GPU. A single documented switch, `ALLOW_CPU`
  (default `False`), is the only override and is intended solely for the DATA_DEV
  5-video CPU re-run acceptance check.
- **Probes the mounted raw layout**, auto-detecting whether the real videos are flat
  (`real_videos/*.mp4`) or extra-nested (`real_videos/real_videos/*.mp4`, as Kaggle
  produces when a folder named `real_videos` is uploaded), and **asserts the
  discovered count == 4238** (2027 real + 2211 synthetic) before the loop. The
  canonical cache key (`rel_path`) is always `real_videos/<name>.mp4` regardless of
  the physical nesting, so a later re-run keys identically; only the on-disk open
  path (`disk_rel`) reflects the deeper location.
- Verifies the detector SHA-256 against the frozen hash and **fails loudly** on any
  mismatch before running.
- Indexes frames against the **decoded** stream (cv2 frame-by-frame, mirroring
  `rads/perception.py`), respecting the P2.1 off-by-one and the four short-decode
  clips; never fabricates frames past the decoded end.
- Stores boxes in **pixel xyxy** with the frame `width`/`height`, so the P2.4 caller
  normalises them to the metadata crash box's [0,1] space (LABELS.md section 6). The
  `as_label_frames` helper is the documented adapter to `rads.labels.generate_windows`.
- Records the detector hash, ultralytics version and the **config hash** with the
  cache (`cache_manifest.json` plus a `provenance` block in every per-video file), so
  a config change forces a new cache version (DATA_DEV rule 4).

## Tests

```
.venv/Scripts/python.exe -m pytest tests/test_track_cache_lib.py -q
```

The tests cover only logic that needs no GPU or ultralytics, plus a check that the
notebook's embedded library is byte-identical to `track_cache_lib.py`.

## Per-video cache file format

Each output is gzip-compressed JSON (`.json.gz`), keyed by a flattened source path
(e.g. `synthetic_videos__videos__single__Town03_single_clear_00.mp4.json.gz`):

```json
{
  "schema": "rads-track-cache/v1",
  "video": "real_videos/-2UPLUV7JLg_00.mp4",
  "is_synthetic": false,
  "coordinate_space": "pixel_xyxy",
  "width": 960, "height": 720, "fps": 9.9667,
  "decoded_frame_count": 299,
  "provenance": {"detector_sha256": "...", "ultralytics_version": "8.4.160",
                 "config_sha256": "...", "torch_version": "...", "device": "0"},
  "frames": [
    {"frame_index": 0, "timestamp": 0.0,
     "objects": [{"track_id": 3, "class_id": 2, "class_name": "car",
                  "confidence": 0.81, "bbox": [x1, y1, x2, y2]}]}
  ]
}
```
