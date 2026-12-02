# scripts/kaggle - P3.2 track-cache build

This folder prepares the **P3.2 track cache**: YOLO11n + ByteTrack over every real
and synthetic ACCIDENT video, one compressed track file per video, built on Kaggle
GPU with the frozen **v1** perception config.

| File | Purpose |
|---|---|
| `build_track_cache.ipynb` | The Kaggle notebook the user runs on GPU. Self-contained, resumable; prints its config; writes a failure list and a completed manifest. Contains the numbered upload/run/resume/download steps. |
| `track_cache_lib.py` | The single source of truth for the pure, GPU-free helper logic (config load + hash, detector-hash verification, video enumeration, output-key/resume logic, decoded-stream indexing, box normalisation, record serialisation). The notebook embeds this file **verbatim** in one cell. |

## Preparation vs. the user's action

- **Preparation (this folder, done by the DATA_DEV agent):** the notebook, the
  helper module and `tests/test_track_cache_lib.py`. Running the full GPU pass is
  not part of preparation; this machine is CPU-only.
- **The user's action (the P3.2 acceptance):** upload the data and the frozen
  config to Kaggle, run the notebook on GPU, and download the result to
  `data/cache/tracks/v1/`. The acceptance is met when there are **4,238** per-video
  files (or every missing file is listed with its error) and a 5-video CPU re-run
  matches the cache within tolerance. That check is done after the cache exists.

## What the notebook guarantees

- Loads all detector/tracker settings from `data/cache/tracks/v1/cache_config.yaml`
  (not hard-coded); pins `ultralytics==8.4.160` and also writes the frozen ByteTrack
  params to a local `bytetrack.yaml` it passes to the tracker.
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
