"""Window-label generator for the ACCIDENT benchmark (sub-phase P2.4).

This module turns a single video's cached tracks and its crash label into a list
of fixed-length analysis windows, each tagged ``normal``, ``accident`` or
``ignore``. The specification it implements is ``docs/eda_v2/LABELS.md``; keep the
two in step. Labels are generated here in code, never by hand (DATA_DEV rule 7).

The function is pure and cache-agnostic: it operates on an in-memory track
structure (documented below) and returns plain dataclasses. The same function
later runs on the P3.2 track cache and, through a thin adapter, on the live
runtime's track history.

In-memory input structure
--------------------------
``frames`` is an iterable of per-frame records, one per decoded frame that has
tracks. Each record is either a :class:`Frame` or a mapping with the keys:

    {
        "frame_index": int,      # index into the DECODED stream, 0-based
        "timestamp": float,      # seconds from the clip start
        "objects": [
            {"track_id": int, "bbox": [x1, y1, x2, y2], ...},
            ...
        ],
    }

``frame_index`` counts decoded frames, never metadata ``no_frames`` (which is off
by one versus the decoded stream for ~2,021 real clips; P2.1). Box coordinates in
``objects[*]["bbox"]`` must be in the SAME coordinate system as ``crash_box``
(both normalised to [0, 1], or both in pixels). This function performs no
coordinate conversion; the caller is responsible for consistency.

Crash label
-----------
``crash_time`` is the crash time T in seconds (metadata ``accident_time`` for real
clips). ``crash_box`` is [x1, y1, x2, y2] (metadata ``x1,y1,x2,y2``). For
synthetic clips the exact colliding track IDs are known and are passed as
``colliding_ids``; for real clips the involved pair is derived as the tracks whose
boxes overlap the crash box at T.
"""

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

# Label values.
LABEL_NORMAL = "normal"
LABEL_ACCIDENT = "accident"
LABEL_IGNORE = "ignore"

# Default windowing parameters (docs/eda_v2/LABELS.md).
DEFAULT_WINDOW_SECONDS = 2.0
DEFAULT_STEP_SECONDS = 0.5
DEFAULT_RESAMPLE_HZ = 10.0

# Default label-zone margins, in seconds, relative to the crash time T.
DEFAULT_PRE_NORMAL_MARGIN = 1.0      # t < T - 1.0  -> normal
DEFAULT_ACCIDENT_START_MARGIN = 0.5  # t >= T - 0.5 -> accident (lower edge)
DEFAULT_ACCIDENT_END_MARGIN = 2.0    # t <= T + 2.0 -> accident (upper edge)

# Tolerance for floating-point boundary comparisons on the 0.5 s window grid.
_EPS = 1e-9


@dataclass(frozen=True)
class FrameObject:
    """One tracked object in one frame."""

    track_id: int
    bbox: Tuple[float, float, float, float]
    class_name: str = "unknown"
    confidence: float = 0.0


@dataclass(frozen=True)
class Frame:
    """One decoded frame's tracks."""

    frame_index: int
    timestamp: float
    objects: Tuple[FrameObject, ...] = ()


@dataclass(frozen=True)
class Window:
    """One analysis window and its label.

    ``start_time`` and ``end_time`` are the window span in seconds; the label is
    decided from ``end_time`` (the window-end time t). ``start_sample`` and
    ``end_sample`` are the window's index range on the 10 Hz resampled grid,
    ``[start_sample, end_sample)``, so ``end_sample - start_sample`` samples fall
    in the window. ``involved`` holds the accident pair's track IDs for accident
    windows and is empty otherwise.
    """

    index: int
    start_time: float
    end_time: float
    start_sample: int
    end_sample: int
    label: str
    involved: Tuple[int, ...] = ()


def _box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Intersection-over-union of two [x1, y1, x2, y2] boxes."""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])

    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def _as_frame(record: Union[Frame, Mapping[str, Any]]) -> Frame:
    """Normalise a frame record (dict or Frame) into a Frame."""
    if isinstance(record, Frame):
        return record
    objects: List[FrameObject] = []
    for obj in record.get("objects", ()):
        if isinstance(obj, FrameObject):
            objects.append(obj)
            continue
        bbox = obj["bbox"]
        objects.append(
            FrameObject(
                track_id=int(obj["track_id"]),
                bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                class_name=obj.get("class_name", "unknown"),
                confidence=float(obj.get("confidence", 0.0)),
            )
        )
    return Frame(
        frame_index=int(record["frame_index"]),
        timestamp=float(record["timestamp"]),
        objects=tuple(objects),
    )


def _frame_nearest_time(frames: Sequence[Frame], target: float) -> Optional[Frame]:
    """The frame whose timestamp is closest to ``target``; ties go to the earlier
    frame. Returns None if there are no frames."""
    best: Optional[Frame] = None
    best_gap = float("inf")
    for frame in frames:
        gap = abs(frame.timestamp - target)
        if gap < best_gap - _EPS:
            best = frame
            best_gap = gap
    return best


def _involved_pair(
    frames: Sequence[Frame],
    crash_time: float,
    crash_box: Optional[Sequence[float]],
    colliding_ids: Optional[Sequence[int]],
    overlap_iou_thresh: float,
) -> Tuple[int, ...]:
    """Track IDs of the accident pair.

    Synthetic clips pass exact ``colliding_ids`` and those are used directly. For
    real clips the pair is the set of tracks whose box at the frame nearest T
    overlaps the crash box (IoU strictly greater than ``overlap_iou_thresh``;
    the default 0.0 means any positive intersection).
    """
    if colliding_ids is not None:
        return tuple(sorted({int(i) for i in colliding_ids}))

    if crash_box is None:
        return ()

    frame = _frame_nearest_time(frames, crash_time)
    if frame is None:
        return ()

    involved = [
        obj.track_id
        for obj in frame.objects
        if _box_iou(obj.bbox, crash_box) > overlap_iou_thresh
    ]
    return tuple(sorted(set(involved)))


def _label_for_end_time(
    t: float,
    crash_time: Optional[float],
    pre_normal_margin: float,
    accident_start_margin: float,
    accident_end_margin: float,
) -> str:
    """Label a window from its end time t relative to the crash time T.

    Rule (docs/eda_v2/LABELS.md):
      - t < T - pre_normal_margin                         -> normal
      - T - accident_start_margin <= t <= T + accident_end_margin -> accident
      - otherwise                                          -> ignore

    With no crash time, every window is normal.
    """
    if crash_time is None:
        return LABEL_NORMAL

    if t < crash_time - pre_normal_margin - _EPS:
        return LABEL_NORMAL
    if (crash_time - accident_start_margin - _EPS) <= t <= (crash_time + accident_end_margin + _EPS):
        return LABEL_ACCIDENT
    return LABEL_IGNORE


def generate_windows(
    frames: Iterable[Union[Frame, Mapping[str, Any]]],
    crash_time: Optional[float],
    crash_box: Optional[Sequence[float]] = None,
    *,
    colliding_ids: Optional[Sequence[int]] = None,
    stream_end_time: Optional[float] = None,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    step_seconds: float = DEFAULT_STEP_SECONDS,
    resample_hz: float = DEFAULT_RESAMPLE_HZ,
    pre_normal_margin: float = DEFAULT_PRE_NORMAL_MARGIN,
    accident_start_margin: float = DEFAULT_ACCIDENT_START_MARGIN,
    accident_end_margin: float = DEFAULT_ACCIDENT_END_MARGIN,
    overlap_iou_thresh: float = 0.0,
) -> List[Window]:
    """Generate labelled windows for one video.

    Parameters
    ----------
    frames:
        Per-frame track records (dicts or :class:`Frame`), as documented in the
        module docstring. Need not be sorted.
    crash_time:
        Crash time T in seconds, or None for a video with no crash (all complete
        windows become ``normal``).
    crash_box:
        Crash box [x1, y1, x2, y2] in the same coordinate system as the track
        boxes. Used to derive the involved pair for real clips.
    colliding_ids:
        Exact colliding track IDs (synthetic clips). When given, the involved
        pair is taken from these and ``crash_box`` is not needed for the pair.
    stream_end_time:
        End of the DECODED stream in seconds. Windows whose end time exceeds it
        are not produced, so the generator never fabricates windows past the last
        decoded frame (robustness to the short-decode videos LZY4HepPGu0_00,
        YQxqeP2Q_-M_00, 5TdEe3ikbEM_01, lgU3T6kySLw_00). When None it falls back
        to the largest frame timestamp; pass the manifest's decoded length
        explicitly when the final frames may carry no detections.

    Returns
    -------
    A list of :class:`Window`, ordered by window index. Window k spans
    ``[k * step_seconds, k * step_seconds + window_seconds]`` and is included only
    while its end time is within the decoded stream.
    """
    frame_list = sorted(
        (_as_frame(r) for r in frames),
        key=lambda f: (f.timestamp, f.frame_index),
    )

    if stream_end_time is None:
        stream_end = frame_list[-1].timestamp if frame_list else 0.0
    else:
        stream_end = float(stream_end_time)

    involved = _involved_pair(
        frame_list, crash_time, crash_box, colliding_ids, overlap_iou_thresh
    ) if crash_time is not None else ()

    samples_per_window = int(round(window_seconds * resample_hz))
    samples_per_step = int(round(step_seconds * resample_hz))

    windows: List[Window] = []
    k = 0
    while True:
        start_time = k * step_seconds
        end_time = start_time + window_seconds
        # Only keep windows whose end lies within the decoded stream.
        if end_time > stream_end + _EPS:
            break

        label = _label_for_end_time(
            end_time,
            crash_time,
            pre_normal_margin,
            accident_start_margin,
            accident_end_margin,
        )
        start_sample = k * samples_per_step
        windows.append(
            Window(
                index=k,
                start_time=start_time,
                end_time=end_time,
                start_sample=start_sample,
                end_sample=start_sample + samples_per_window,
                label=label,
                involved=involved if label == LABEL_ACCIDENT else (),
            )
        )
        k += 1

    return windows


def summarize_labels(windows: Sequence[Window]) -> Dict[str, int]:
    """Count windows by label. Used for the per-video label counts produced after
    the P3.2 track cache exists."""
    counts = {LABEL_NORMAL: 0, LABEL_ACCIDENT: 0, LABEL_IGNORE: 0}
    for window in windows:
        counts[window.label] = counts.get(window.label, 0) + 1
    return counts
