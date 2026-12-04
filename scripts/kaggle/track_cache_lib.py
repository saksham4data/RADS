"""Pure helper logic for the P3.2 track-cache job.

This module holds every part of the track-cache pipeline that does NOT need a
GPU, ultralytics or OpenCV: config loading and hashing, detector-hash
verification, video enumeration, the per-video output key and resume-skip logic,
decoded-stream frame/timestamp indexing, box normalisation, and the per-video
track-record serialisation (gzip-JSON) with its round trip, plus the failure and
completed-manifest helpers that make the job resumable.

It is the single source of truth for that logic (COMMON rule 8, one
implementation per concept). The Kaggle notebook
``scripts/kaggle/build_track_cache.ipynb`` embeds this file verbatim in one cell
(so the notebook is self-contained on Kaggle, DATA_DEV rule 5) and a test pins
that the embedded copy is byte-identical to this file. The GPU/ultralytics
detection+tracking loop lives only in the notebook; nothing here imports
ultralytics, torch or cv2, so this module is importable and testable on the
CPU-only dev machine.

Specification it serves:
  - data/cache/tracks/v1/cache_config.yaml / CONFIG.md (frozen v1 perception
    config; the single source of settings the job loads, P3.1);
  - docs/eda_v2/LABELS.md section 4 and 6 (decoded-stream indexing; the track
    boxes and crash box must share a coordinate system; pixel space is recorded
    with the width/height so the P2.4 caller can normalise);
  - rads/perception.py (per-frame cv2 decode -> model.track parity).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Schema tag stored in every per-video record so a reader can check the format.
SCHEMA = "rads-track-cache/v1"

# Boxes are stored in the detector's native PIXEL space (xyxy). The crash box in
# the metadata is normalised to [0, 1]; the P2.4 caller normalises the cache
# boxes with ``normalize_box`` using the stored width/height (LABELS.md 6).
COORDINATE_SPACE_PIXEL_XYXY = "pixel_xyxy"

# Layout of data/raw/picekl relative to the raw root (forward slashes; the real
# videos sit directly under real_videos/, the synthetic ones under
# synthetic_videos/videos/<type>/). See agents/DATA_DEV.md "Data facts".
#
# The mounted Kaggle raw dataset nests the real videos one level deeper, at
# real_videos/real_videos/*.mp4. ``enumerate_videos`` auto-detects that extra
# level, but the canonical ``rel_path`` it returns is ALWAYS real_videos/<name>
# (the flat form) so the output_key and the metadata ``path`` column key
# identically regardless of the physical layout; the deeper on-disk location is
# carried separately as ``disk_rel`` for opening the file.
REAL_SUBDIR = "real_videos"
REAL_SUBDIR_NESTED = "real_videos/real_videos"
SYNTH_SUBDIR = "synthetic_videos/videos"

# Expected discovered counts for the full ACCIDENT dataset (PLAN.md P3.2 / P2.1).
# The path-probe cell asserts the total so a wrong mount or an unresolved nesting
# fails loudly before the GPU loop rather than silently caching a partial set.
REAL_VIDEO_COUNT = 2027
SYNTH_VIDEO_COUNT = 2211
EXPECTED_VIDEO_COUNT = REAL_VIDEO_COUNT + SYNTH_VIDEO_COUNT  # 4238

# Rounding applied when a frame record is built. Sub-pixel/zero-tolerance for the
# purpose of the P3.2 "boxes within tolerance" re-run check, but it shrinks the
# cache files substantially.
BOX_DECIMALS = 3
CONF_DECIMALS = 4
TIME_DECIMALS = 6


class DetectorHashMismatch(RuntimeError):
    """Raised when a file's SHA-256 does not match the frozen config."""


# ---------------------------------------------------------------------------
# Hashing and config
# ---------------------------------------------------------------------------

def file_sha256(path: str, chunk_size: int = 1 << 20) -> str:
    """SHA-256 hex digest of a file's bytes, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def load_cache_config(path: str) -> Dict[str, Any]:
    """Load the frozen v1 cache config (YAML) as a dict.

    The job loads its settings from this file rather than hard-coding them
    (P3.1). ``yaml`` is imported lazily so importing this module never requires
    PyYAML until a config is actually loaded.
    """
    import yaml  # local import: keeps the module importable without PyYAML

    with open(path, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if not isinstance(config, dict):
        raise ValueError(f"cache config at {path} did not parse to a mapping")
    return config


def config_sha256(path: str) -> str:
    """SHA-256 of the cache-config file bytes.

    Recorded alongside the cache so that a change to any setting forces a new
    cache version (DATA_DEV rule 4): a different config file -> a different hash.
    """
    return file_sha256(path)


def verify_file_sha256(path: str, expected_sha256: str, label: str = "file") -> str:
    """Return a file's SHA-256, raising :class:`DetectorHashMismatch` if it
    differs from ``expected_sha256``.

    Used to verify the detector weights on Kaggle before running and to fail
    loudly if they differ from the frozen v1 hash (brief: "verify the detector
    SHA-256 on Kaggle before running and fail loudly if it differs").
    """
    actual = file_sha256(path)
    if actual.lower() != str(expected_sha256).lower():
        raise DetectorHashMismatch(
            f"{label} SHA-256 mismatch for {path}: "
            f"expected {expected_sha256}, got {actual}. "
            f"Refusing to run: the cache must be built with the frozen v1 detector."
        )
    return actual


def detector_settings(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Pull the detector settings the predict call needs out of the config."""
    det = config["detector"]
    return {
        "model": det["model"],
        "sha256": det["sha256"],
        "imgsz": det["imgsz"],
        "conf": det["confidence"],
        "iou": det["iou"],
        "classes": list(det["classes"]),
    }


def bytetrack_yaml_mapping(config: Mapping[str, Any]) -> Dict[str, Any]:
    """The ByteTrack parameters as a mapping ready to dump to a tracker YAML.

    Writing these explicit values to a local tracker file and passing that file
    makes the run independent of whatever defaults a future ultralytics ships
    (cache_config.yaml says the job may EITHER pin ultralytics==8.4.160 OR write
    these values to a local tracker yaml; doing both is belt-and-braces).
    """
    params = config["tracker"]["params"]
    return {
        "tracker_type": params["tracker_type"],
        "track_high_thresh": params["track_high_thresh"],
        "track_low_thresh": params["track_low_thresh"],
        "new_track_thresh": params["new_track_thresh"],
        "track_buffer": params["track_buffer"],
        "match_thresh": params["match_thresh"],
        "fuse_score": params["fuse_score"],
    }


def write_bytetrack_yaml(config: Mapping[str, Any], out_path: str) -> str:
    """Write the frozen ByteTrack params to ``out_path`` and return the path."""
    import yaml  # local import

    mapping = bytetrack_yaml_mapping(config)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(mapping, fh, sort_keys=False)
    return out_path


# ---------------------------------------------------------------------------
# Video enumeration
# ---------------------------------------------------------------------------

def _list_mp4(directory: str) -> List[str]:
    if not os.path.isdir(directory):
        return []
    return sorted(
        name for name in os.listdir(directory)
        if name.lower().endswith(".mp4") and os.path.isfile(os.path.join(directory, name))
    )


def find_real_videos(raw_root: str) -> Tuple[str, List[str]]:
    """Locate the real-videos directory, tolerant of the extra Kaggle nesting.

    Returns ``(disk_prefix, names)`` where ``disk_prefix`` is the directory,
    relative to ``raw_root`` (forward slashes), that actually holds the real
    ``.mp4`` files, and ``names`` is the sorted list of those filenames.

    The mounted raw dataset may store the real videos either flat at
    ``<root>/real_videos/*.mp4`` or one level deeper at
    ``<root>/real_videos/real_videos/*.mp4``. The nested directory wins only when
    it directly contains ``.mp4`` files; otherwise the flat directory is used.
    (If both levels held ``.mp4`` files the layout would be ambiguous; the
    path-probe count assertion in the notebook would then fail loudly. In the
    real dataset only one level holds the videos.) The canonical ``rel_path`` the
    caller stores is unaffected: it is always ``real_videos/<name>``.
    """
    nested_names = _list_mp4(os.path.join(raw_root, "real_videos", "real_videos"))
    if nested_names:
        return REAL_SUBDIR_NESTED, nested_names
    return REAL_SUBDIR, _list_mp4(os.path.join(raw_root, REAL_SUBDIR))


def enumerate_videos(raw_root: str) -> List[Dict[str, Any]]:
    """Enumerate every real and synthetic video under ``raw_root``.

    Returns a deterministic, sorted list of records
    ``{"rel_path": <canonical forward-slash key>, "disk_rel": <on-disk path>,
    "is_synthetic": bool}``. Real videos come from ``real_videos/*.mp4`` (or the
    nested ``real_videos/real_videos/*.mp4`` on Kaggle, auto-detected by
    :func:`find_real_videos`); synthetic from
    ``synthetic_videos/videos/<type>/*.mp4``.

    ``rel_path`` is the canonical key used for the output filename and to match
    the metadata CSV ``path`` / ``rgb_path`` columns; for real videos it is always
    ``real_videos/<name>`` regardless of the physical nesting, so a later re-run
    keys identically. ``disk_rel`` is the path relative to ``raw_root`` used to
    actually open the file (it differs from ``rel_path`` only when the real videos
    are nested). Both always use forward slashes.
    """
    videos: List[Dict[str, Any]] = []

    real_prefix, real_names = find_real_videos(raw_root)
    for name in real_names:
        videos.append(
            {
                "rel_path": f"{REAL_SUBDIR}/{name}",
                "disk_rel": f"{real_prefix}/{name}",
                "is_synthetic": False,
            }
        )

    synth_root = os.path.join(raw_root, *SYNTH_SUBDIR.split("/"))
    if os.path.isdir(synth_root):
        for sub in sorted(
            name for name in os.listdir(synth_root)
            if os.path.isdir(os.path.join(synth_root, name))
        ):
            for name in _list_mp4(os.path.join(synth_root, sub)):
                rel = f"{SYNTH_SUBDIR}/{sub}/{name}"
                videos.append(
                    {"rel_path": rel, "disk_rel": rel, "is_synthetic": True}
                )

    videos.sort(key=lambda v: v["rel_path"])
    return videos


# ---------------------------------------------------------------------------
# Output key and resume logic
# ---------------------------------------------------------------------------

def output_key(rel_path: str) -> str:
    """Map a video's relative path to a flat, unique cache filename.

    The path separators are replaced with ``__`` so the whole tree flattens into
    one output directory while staying one-to-one with the source path (e.g.
    ``synthetic_videos/videos/single/Town03_single_clear_00.mp4`` ->
    ``synthetic_videos__videos__single__Town03_single_clear_00.mp4.json.gz``).
    The source youtube-id dashes/underscores are preserved, so names such as
    ``YQxqeP2Q_-M_00.mp4`` round-trip unambiguously.
    """
    flat = rel_path.replace("\\", "/").replace("/", "__")
    return f"{flat}.json.gz"


def output_path(out_dir: str, rel_path: str) -> str:
    """Absolute/relative path of the cache file for ``rel_path`` under ``out_dir``."""
    return os.path.join(out_dir, output_key(rel_path))


def load_completed(manifest_path: str) -> Set[str]:
    """Set of video rel_paths recorded complete in the completed-manifest JSONL.

    A missing manifest means nothing is done yet (fresh run).
    """
    done: Set[str] = set()
    if not os.path.exists(manifest_path):
        return done
    with open(manifest_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            done.add(rec["video"])
    return done


def is_completed(rel_path: str, completed: Set[str], out_dir: str) -> bool:
    """A video is skipped on resume only if it is BOTH recorded in the completed
    manifest AND its output file is present on disk.

    Requiring both guards against a manifest entry whose file was lost, and
    against a stray half-written file that never reached the manifest (records are
    written atomically then the manifest is appended, so a manifest entry implies
    a finished file)."""
    return rel_path in completed and os.path.exists(output_path(out_dir, rel_path))


def _append_jsonl(path: str, obj: Mapping[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")


def mark_completed(manifest_path: str, rel_path: str, n_frames: int) -> None:
    """Append a video to the completed-manifest JSONL after its file is written."""
    _append_jsonl(manifest_path, {"video": rel_path, "frames": int(n_frames)})


def record_failure(failures_path: str, rel_path: str, error: Any) -> None:
    """Append a failed video and its error string to the failure-list JSONL."""
    _append_jsonl(failures_path, {"video": rel_path, "error": str(error)})


def load_failures(failures_path: str) -> List[Dict[str, Any]]:
    """Read the failure-list JSONL back as a list of records (empty if absent)."""
    out: List[Dict[str, Any]] = []
    if not os.path.exists(failures_path):
        return out
    with open(failures_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# ---------------------------------------------------------------------------
# Cross-session checkpointing (Kaggle Dataset)
# ---------------------------------------------------------------------------
#
# Kaggle only persists /kaggle/working when a run FULLY COMPLETES; a cancelled or
# timed-out run discards it. So the notebook periodically publishes OUT_DIR to a
# private Kaggle Dataset (the "partial checkpoint") and, at startup, restores that
# dataset back into OUT_DIR before the resume scan. The Kaggle API calls live in
# the notebook (so this module stays importable without the ``kaggle`` package);
# the pure, GPU-free, network-free pieces mirrored here are: deciding when to
# checkpoint, the dataset-metadata document the API needs, and the safe restore
# copy that never clobbers a newer local file with an older checkpoint copy.

def should_checkpoint(n_completed_this_run: int, interval: int = 250) -> bool:
    """True when a periodic checkpoint is due after completing a video.

    Checkpoint every ``interval`` videos completed in the current run (the final
    checkpoint at the end of the loop is published unconditionally by the
    notebook, so this only governs the periodic in-loop pushes). ``interval <= 0``
    disables periodic checkpoints.
    """
    return interval > 0 and n_completed_this_run > 0 and n_completed_this_run % interval == 0


def dataset_metadata(dataset_id: str, title: Optional[str] = None) -> Dict[str, Any]:
    """The ``dataset-metadata.json`` content for the partial checkpoint dataset.

    ``dataset_id`` is ``"<owner>/<slug>"`` (the Kaggle dataset ref). The Kaggle
    API reads this file from the folder it uploads. Pure: the notebook writes the
    returned dict next to OUT_DIR before calling ``dataset_create_new`` /
    ``dataset_create_version``.
    """
    if "/" not in dataset_id:
        raise ValueError(f"dataset_id must be '<owner>/<slug>', got {dataset_id!r}")
    slug = dataset_id.split("/")[-1]
    return {
        "title": title or slug,
        "id": dataset_id,
        "licenses": [{"name": "CC0-1.0"}],
    }


def restore_checkpoint_dir(src_dir: Optional[str], dst_dir: str) -> Tuple[int, int]:
    """Copy a restored checkpoint from ``src_dir`` into ``dst_dir`` for resume.

    Walks ``src_dir`` recursively and brings each file into the matching place
    under ``dst_dir``, but only when the destination is missing or the source is
    strictly newer (by mtime). This makes the restore:
      - safe when ``src_dir`` is absent/None (a fresh run): a no-op, returning
        ``(0, 0)``;
      - non-destructive: a file written locally THIS session (hence newer) is
        never overwritten by an older checkpoint copy.

    Kaggle AUTO-DECOMPRESSES the uploaded per-video ``*.mp4.json.gz`` files into
    plain ``*.mp4.json`` on the published dataset, so a fresh session's restore
    sees the decompressed form. ``output_key``/``is_completed``/``read_record``
    all expect the canonical gzipped ``*.mp4.json.gz``; copying the plain
    ``*.mp4.json`` verbatim would leave a file the resume scan cannot recognise,
    so every completed video would be re-processed. Therefore a decompressed
    ``*.mp4.json`` source is RE-GZIPPED into ``dst/<name>.gz`` (the canonical
    :func:`output_key`) rather than copied as-is, and no stray plain ``.json`` is
    left behind. The plain bytes are exactly the compact JSON
    :func:`serialize_record` compressed, so ``gzip.compress`` of them round-trips
    through :func:`read_record`. Files already named ``*.json.gz`` (an upload that
    preserved gzip) and every bookkeeping file (``_completed.jsonl``,
    ``_failures.jsonl``, ``cache_manifest.json``, ``dataset-metadata.json``, ...)
    are copied verbatim.

    The newer-than guard and mtime semantics hold in BOTH paths: the destination
    ``.json.gz`` mtime is set from the source file's mtime (``os.utime`` for the
    re-gzipped case, ``shutil.copy2`` for the verbatim case), so an
    equally-new/newer local ``.json.gz`` is never overwritten by an older
    checkpoint copy on this or a later restore, and each per-video file counts
    once as copied or skipped. Returns ``(copied, skipped)``.
    """
    import shutil  # local import: stdlib, keeps the import list minimal

    copied = skipped = 0
    if not src_dir or not os.path.isdir(src_dir):
        return (0, 0)
    for root, _dirs, names in os.walk(src_dir):
        rel = os.path.relpath(root, src_dir)
        dst_root = dst_dir if rel == "." else os.path.join(dst_dir, rel)
        for name in names:
            s = os.path.join(root, name)
            src_mtime = os.path.getmtime(s)
            if name.endswith(".mp4.json"):
                # A Kaggle-decompressed per-video record: re-gzip it to the
                # canonical output_key (``<name>.gz``) so the resume scan and
                # read_record recognise it; never leave the plain .json in dst.
                d = os.path.join(dst_root, name + ".gz")
                if os.path.exists(d) and src_mtime <= os.path.getmtime(d):
                    skipped += 1
                    continue
                os.makedirs(os.path.dirname(os.path.abspath(d)) or ".", exist_ok=True)
                with open(s, "rb") as fh:
                    gzipped = gzip.compress(fh.read())
                with open(d, "wb") as fh:
                    fh.write(gzipped)
                os.utime(d, (src_mtime, src_mtime))  # keep the newer-than guard honest
                copied += 1
                continue
            # Already-gzipped per-video files and all bookkeeping files: verbatim.
            d = os.path.join(dst_root, name)
            if os.path.exists(d) and src_mtime <= os.path.getmtime(d):
                skipped += 1
                continue
            os.makedirs(os.path.dirname(os.path.abspath(d)) or ".", exist_ok=True)
            shutil.copy2(s, d)
            copied += 1
    return (copied, skipped)


# ---------------------------------------------------------------------------
# Cache manifest (written BEFORE every checkpoint push)
# ---------------------------------------------------------------------------
#
# cache_manifest.json is a small, derived summary of the whole cache: the config
# and detector hashes, the library versions, and the current completed/present/
# remaining/failure counts. It must sit in OUT_DIR at the time of every checkpoint
# push so the partial Kaggle Dataset contains it alongside the per-video .json.gz
# files, _completed.jsonl and _failures.jsonl (PLAN.md P3.2 checkpoint criterion).
# These two functions are pure (no GPU/network): the notebook calls them
# immediately before each publish_checkpoint and again in the summary cell. The
# version strings and device are passed in so this stays importable without
# ultralytics/torch.

def build_cache_manifest(
    *,
    videos: Sequence[Mapping[str, Any]],
    out_dir: str,
    completed_manifest_path: str,
    failures_path: str,
    config_path: str,
    config_sha256: str,
    detector_sha256: str,
    ultralytics_version: str,
    torch_version: Optional[str] = None,
    device: Optional[str] = None,
    schema: str = SCHEMA,
    cache_version: str = "v1",
) -> Dict[str, Any]:
    """Assemble the cache_manifest.json content from the current cache state.

    Reads the completed manifest, the present ``.json.gz`` files and the failure
    list under ``out_dir`` and returns the manifest dict. The remaining count uses
    the same :func:`is_completed` rule as the resume scan (manifest entry AND file
    present), so the summary agrees with what the loop actually did. Pure and
    deterministic: re-running it on the same state yields the same dict, which is
    what makes writing it before every push idempotent.
    """
    completed = load_completed(completed_manifest_path)
    present = [f for f in os.listdir(out_dir) if f.endswith(".json.gz")] \
        if os.path.isdir(out_dir) else []
    remaining = [
        v for v in videos if not is_completed(v["rel_path"], completed, out_dir)
    ]
    failures = load_failures(failures_path)
    return {
        "schema": schema,
        "cache_version": cache_version,
        "config_path": os.path.basename(config_path),
        "config_sha256": config_sha256,
        "detector_sha256": detector_sha256,
        "ultralytics_version": ultralytics_version,
        "torch_version": torch_version,
        "device": str(device),
        "total_videos_discovered": len(videos),
        "completed": len(completed),
        "files_present": len(present),
        "remaining": len(remaining),
        "failures": len(failures),
    }


def write_cache_manifest(path: str, manifest: Mapping[str, Any]) -> str:
    """Write ``manifest`` to ``path`` as indented JSON, atomically.

    Atomic (temp file then ``os.replace``) so a reader or a checkpoint push never
    sees a half-written manifest. The JSON content is identical to a plain
    ``json.dump(manifest, fh, indent=2)``; only the write is made atomic.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(dict(manifest), fh, indent=2)
    os.replace(tmp, path)
    return path


# ---------------------------------------------------------------------------
# Decoded-stream indexing and coordinates
# ---------------------------------------------------------------------------

def frame_timestamp(frame_index: int, fps: float) -> float:
    """Timestamp (seconds) of a decoded frame, mirroring rads/perception.py.

    ``timestamp = frame_index / fps`` for ``fps > 0`` and 0.0 otherwise. The
    frame index is the 0-based position in the DECODED stream, never metadata
    ``no_frames`` (LABELS.md 4; P2.1 off-by-one)."""
    if fps and fps > 0:
        return frame_index / fps
    return 0.0


def normalize_box(
    bbox: Sequence[float], width: float, height: float, clamp: bool = True
) -> List[float]:
    """Normalise a pixel [x1, y1, x2, y2] box to [0, 1] with the frame size.

    Lets the P2.4 caller put the cache boxes in the same coordinate system as the
    normalised crash box (LABELS.md 6). ``clamp`` keeps the result inside [0, 1].
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"width and height must be positive, got {width}x{height}")
    xs = (bbox[0] / width, bbox[2] / width)
    ys = (bbox[1] / height, bbox[3] / height)
    out = [xs[0], ys[0], xs[1], ys[1]]
    if clamp:
        out = [min(1.0, max(0.0, v)) for v in out]
    return out


# ---------------------------------------------------------------------------
# Per-video track record (gzip-JSON) and round trip
# ---------------------------------------------------------------------------

def make_object(
    track_id: int,
    class_id: int,
    class_name: str,
    confidence: float,
    bbox_xyxy: Sequence[float],
) -> Dict[str, Any]:
    """One tracked object in one frame, in pixel xyxy space (rounded)."""
    return {
        "track_id": int(track_id),
        "class_id": int(class_id),
        "class_name": str(class_name),
        "confidence": round(float(confidence), CONF_DECIMALS),
        "bbox": [round(float(v), BOX_DECIMALS) for v in bbox_xyxy],
    }


def make_frame(
    frame_index: int, timestamp: float, objects: Sequence[Mapping[str, Any]]
) -> Dict[str, Any]:
    """One decoded frame's record: its decoded index, timestamp and objects."""
    return {
        "frame_index": int(frame_index),
        "timestamp": round(float(timestamp), TIME_DECIMALS),
        "objects": [dict(obj) for obj in objects],
    }


def build_video_record(
    rel_path: str,
    is_synthetic: bool,
    width: int,
    height: int,
    fps: float,
    decoded_frame_count: int,
    frames: Sequence[Mapping[str, Any]],
    *,
    detector_sha256: str,
    ultralytics_version: str,
    config_sha256: str,
    torch_version: Optional[str] = None,
    device: Optional[str] = None,
    coordinate_space: str = COORDINATE_SPACE_PIXEL_XYXY,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the full per-video cache record.

    The header carries everything the P2.4/P3.x consumers need: the coordinate
    space and the width/height to normalise with, the decoded frame count, and
    the provenance that ties the cache to the frozen v1 config (detector hash,
    ultralytics version, config hash). ``frames`` is the per-frame list built with
    :func:`make_frame`.
    """
    record: Dict[str, Any] = {
        "schema": SCHEMA,
        "video": rel_path,
        "is_synthetic": bool(is_synthetic),
        "coordinate_space": coordinate_space,
        "width": int(width),
        "height": int(height),
        "fps": float(fps),
        "decoded_frame_count": int(decoded_frame_count),
        "provenance": {
            "detector_sha256": detector_sha256,
            "ultralytics_version": ultralytics_version,
            "config_sha256": config_sha256,
            "torch_version": torch_version,
            "device": device,
        },
        "frames": [dict(f) for f in frames],
    }
    if extra:
        record["extra"] = dict(extra)
    return record


def serialize_record(record: Mapping[str, Any]) -> bytes:
    """Serialise a per-video record to gzip-compressed JSON bytes."""
    payload = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return gzip.compress(payload)


def deserialize_record(data: bytes) -> Dict[str, Any]:
    """Inverse of :func:`serialize_record`."""
    return json.loads(gzip.decompress(data).decode("utf-8"))


def write_record(path: str, record: Mapping[str, Any]) -> str:
    """Write a per-video record to ``path`` atomically (temp file then replace).

    Atomic write means a resume never sees a half-written cache file; the
    completed manifest is appended only after this returns."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as fh:
        fh.write(serialize_record(record))
    os.replace(tmp, path)
    return path


def read_record(path: str) -> Dict[str, Any]:
    """Read a per-video cache file written by :func:`write_record`."""
    with open(path, "rb") as fh:
        return deserialize_record(fh.read())


def as_label_frames(record: Mapping[str, Any], normalise: bool = True) -> List[Dict[str, Any]]:
    """Adapt a cache record to the ``frames`` structure rads/labels.py expects.

    ``rads.labels.generate_windows`` takes per-frame dicts with ``frame_index``,
    ``timestamp`` and ``objects`` where each object has ``track_id`` and ``bbox``
    in the SAME coordinate system as the crash box. The cache stores pixel boxes,
    so with ``normalise=True`` the boxes are converted to [0, 1] with the stored
    width/height to match the normalised metadata crash box (LABELS.md 6). This
    adapter is the documented bridge; it is pure and needs no GPU.
    """
    width = record["width"]
    height = record["height"]
    out: List[Dict[str, Any]] = []
    for frame in record["frames"]:
        objects = []
        for obj in frame["objects"]:
            bbox = obj["bbox"]
            if normalise:
                bbox = normalize_box(bbox, width, height)
            objects.append(
                {
                    "track_id": obj["track_id"],
                    "bbox": list(bbox),
                    "class_name": obj.get("class_name", "unknown"),
                    "confidence": obj.get("confidence", 0.0),
                }
            )
        out.append(
            {
                "frame_index": frame["frame_index"],
                "timestamp": frame["timestamp"],
                "objects": objects,
            }
        )
    return out
