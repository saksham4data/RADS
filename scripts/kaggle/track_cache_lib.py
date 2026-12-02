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
REAL_SUBDIR = "real_videos"
SYNTH_SUBDIR = "synthetic_videos/videos"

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


def enumerate_videos(raw_root: str) -> List[Dict[str, Any]]:
    """Enumerate every real and synthetic video under ``raw_root``.

    Returns a deterministic, sorted list of records
    ``{"rel_path": <forward-slash path relative to raw_root>, "is_synthetic": bool}``.
    Real videos come from ``real_videos/*.mp4``; synthetic from
    ``synthetic_videos/videos/<type>/*.mp4``. ``rel_path`` always uses forward
    slashes so it matches the metadata CSV ``path`` / ``rgb_path`` columns and is
    stable across operating systems.
    """
    videos: List[Dict[str, Any]] = []

    real_dir = os.path.join(raw_root, REAL_SUBDIR)
    for name in _list_mp4(real_dir):
        videos.append({"rel_path": f"{REAL_SUBDIR}/{name}", "is_synthetic": False})

    synth_root = os.path.join(raw_root, *SYNTH_SUBDIR.split("/"))
    if os.path.isdir(synth_root):
        for sub in sorted(
            name for name in os.listdir(synth_root)
            if os.path.isdir(os.path.join(synth_root, name))
        ):
            for name in _list_mp4(os.path.join(synth_root, sub)):
                videos.append(
                    {"rel_path": f"{SYNTH_SUBDIR}/{sub}/{name}", "is_synthetic": True}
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
