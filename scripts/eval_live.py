"""Live-detection evaluator (PLAN.md P1.2, strategy section 4.5 B).

Scores per-video alert lists against the ground-truth crash time and crash box.

Definitions used here (strategy 4.5 B, EVAL_DEV.md rule 3):
  - A video either contains one crash (ground truth = crash time T and crash
    box) or is normal footage (no crash).
  - An alert is a TRUE DETECTION when its time falls in [T - 1 s, T + 3 s] AND
    at least one of its involved boxes overlaps the crash box. At most one true
    detection is counted per crash: when several alerts qualify, the earliest by
    time is the true detection and every other qualifying alert is a false alarm.
  - A FALSE ALARM is any alert that is not the one true detection. Every alert on
    a normal video is a false alarm.

Box-overlap rule: two boxes overlap when their intersection AREA is strictly
positive (equivalently IoU > 0). Boxes that only touch at an edge or corner
(zero-area intersection) do not overlap. This rule is stated in the report.

Reported metrics:
  - event recall, overall and broken down by per-video attributes
    (collision type, day/night, weather, quality, scene layout);
  - false alarms per camera-hour, with the hours used and the rule-of-three 95%
    upper bound (3 / hours) when the false-alarm count is zero;
  - median and 90th-percentile detection delay (alert time - T);
  - 95% confidence intervals from a bootstrap over whole videos (at least 1,000
    resamples, fixed recorded seed; whole videos are resampled, never individual
    alerts or windows).

Input schema. evaluate_live() takes a list of per-video dicts:

    {
        "video_id": str,
        "duration_s": float,          # seconds of footage this video contributes
        "crash": {                    # None / absent for normal footage
            "time": float,            # crash time T, seconds
            "box": [x1, y1, x2, y2],  # crash box
        },
        "attributes": {               # optional, used only for breakdowns
            "collision_type": str, "day_night": str, "weather": str,
            "quality": str, "scene_layout": str, ...
        },
        "alerts": [
            {"time": float, "boxes": [[x1, y1, x2, y2], ...]},
            ...
        ],
    }

The same schema is produced from a JSON file by the command-line entry point.
"""

import argparse
import json
import math

import numpy as np

# Detection window around the crash time T, in seconds (strategy 4.5 B).
WINDOW_PRE = 1.0
WINDOW_POST = 3.0

# Attributes broken out in the recall report, in report order.
BREAKDOWN_ATTRS = ("collision_type", "day_night", "weather", "quality", "scene_layout")

# Default bootstrap settings.
DEFAULT_N_BOOT = 1000
DEFAULT_SEED = 20261128


def boxes_overlap(box_a, box_b):
    """True when two [x1, y1, x2, y2] boxes have a strictly positive intersection area."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    # Normalise so x1 <= x2 and y1 <= y2 regardless of input ordering.
    ax1, ax2 = min(ax1, ax2), max(ax1, ax2)
    ay1, ay2 = min(ay1, ay2), max(ay1, ay2)
    bx1, bx2 = min(bx1, bx2), max(bx1, bx2)
    by1, by2 = min(by1, by2), max(by1, by2)

    inter_w = min(ax2, bx2) - max(ax1, bx1)
    inter_h = min(ay2, by2) - max(ay1, by1)
    return inter_w > 0.0 and inter_h > 0.0


def _alert_overlaps_crash(alert, crash_box):
    """True when any of an alert's involved boxes overlaps the crash box."""
    for box in alert.get("boxes", []):
        if boxes_overlap(box, crash_box):
            return True
    return False


def score_video(video, window_pre=WINDOW_PRE, window_post=WINDOW_POST):
    """Reduce one video to a per-video summary used by every aggregate.

    Returns a dict with:
      video_id, has_crash, detected (bool or None for normal videos),
      delay (float or None), false_alarms (int), hours (float), attributes (dict).
    """
    alerts = video.get("alerts", []) or []
    duration_s = float(video.get("duration_s", 0.0))
    hours = duration_s / 3600.0
    attributes = video.get("attributes", {}) or {}
    crash = video.get("crash", None)

    if crash is None:
        # Normal footage: no crash, so every alert is a false alarm.
        return {
            "video_id": video.get("video_id"),
            "has_crash": False,
            "detected": None,
            "delay": None,
            "false_alarms": len(alerts),
            "hours": hours,
            "attributes": attributes,
        }

    crash_time = float(crash["time"])
    crash_box = crash["box"]
    lo = crash_time - window_pre
    hi = crash_time + window_post

    # Qualifying alerts: inside the time window AND overlapping the crash box.
    qualifying = [
        a for a in alerts
        if lo <= float(a["time"]) <= hi and _alert_overlaps_crash(a, crash_box)
    ]

    if qualifying:
        # Earliest qualifying alert is the single true detection.
        true_detection = min(qualifying, key=lambda a: float(a["time"]))
        delay = float(true_detection["time"]) - crash_time
        detected = True
        # Every alert except that one true detection is a false alarm.
        false_alarms = len(alerts) - 1
    else:
        true_detection = None
        delay = None
        detected = False
        false_alarms = len(alerts)

    return {
        "video_id": video.get("video_id"),
        "has_crash": True,
        "detected": detected,
        "delay": delay,
        "false_alarms": false_alarms,
        "hours": hours,
        "attributes": attributes,
    }


def _recall(summaries):
    """Event recall over crash videos: detected crashes / total crashes. None if no crashes."""
    crash = [s for s in summaries if s["has_crash"]]
    if not crash:
        return None, 0, 0
    detected = sum(1 for s in crash if s["detected"])
    return detected / len(crash), detected, len(crash)


def _false_alarm_rate(summaries):
    """Return (fa_count, hours, fa_per_cam_hour or None when hours == 0)."""
    fa_count = sum(s["false_alarms"] for s in summaries)
    hours = sum(s["hours"] for s in summaries)
    rate = fa_count / hours if hours > 0 else None
    return fa_count, hours, rate


def _delay_stats(summaries):
    """Median and 90th-percentile delay over true detections. None when there are none."""
    delays = [s["delay"] for s in summaries if s["has_crash"] and s["detected"]]
    if not delays:
        return None, None, 0
    delays = np.asarray(delays, dtype=float)
    median = float(np.median(delays))
    p90 = float(np.percentile(delays, 90))
    return median, p90, len(delays)


def _breakdowns(summaries, attrs=BREAKDOWN_ATTRS):
    """Event recall grouped by each per-video attribute.

    Returns {attr: {"groups": {value: {recall, detected, n}}}} for attributes that
    appear on at least one crash video, and a list of attribute names that were
    absent everywhere (reported as skipped).
    """
    crash = [s for s in summaries if s["has_crash"]]
    result = {}
    skipped = []
    for attr in attrs:
        present = [s for s in crash if attr in s["attributes"] and s["attributes"][attr] is not None]
        if not present:
            skipped.append(attr)
            continue
        groups = {}
        values = sorted({str(s["attributes"][attr]) for s in present})
        for value in values:
            members = [s for s in present if str(s["attributes"][attr]) == value]
            detected = sum(1 for s in members if s["detected"])
            groups[value] = {
                "recall": detected / len(members),
                "detected": detected,
                "n": len(members),
            }
        result[attr] = {"groups": groups}
    return result, skipped


def _bootstrap(summaries, n_boot, seed):
    """Bootstrap 95% CIs by resampling whole videos with replacement.

    Resamples the per-video summaries (never individual alerts or windows) and
    recomputes each overall metric on every resample. Returns a dict of
    {metric: {"ci95": [lo, hi], "n_valid": int}}. Resamples where a metric is
    undefined (for example recall with no crash video in the draw) are skipped
    for that metric and counted in n_valid.
    """
    rng = np.random.default_rng(seed)
    n = len(summaries)
    recalls, rates, medians, p90s = [], [], [], []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        draw = [summaries[i] for i in idx]

        recall, _, n_crash = _recall(draw)
        if recall is not None:
            recalls.append(recall)

        fa_count, hours, rate = _false_alarm_rate(draw)
        if rate is not None:
            rates.append(rate)

        median, p90, n_det = _delay_stats(draw)
        if median is not None:
            medians.append(median)
            p90s.append(p90)

    def ci(values):
        if not values:
            return {"ci95": [None, None], "n_valid": 0}
        arr = np.asarray(values, dtype=float)
        lo = float(np.percentile(arr, 2.5))
        hi = float(np.percentile(arr, 97.5))
        return {"ci95": [lo, hi], "n_valid": int(arr.size)}

    return {
        "recall": ci(recalls),
        "fa_per_cam_hour": ci(rates),
        "delay_median": ci(medians),
        "delay_p90": ci(p90s),
    }


def evaluate_live(videos, n_boot=DEFAULT_N_BOOT, seed=DEFAULT_SEED,
                  window_pre=WINDOW_PRE, window_post=WINDOW_POST):
    """Score a list of per-video dicts and return the full live-detection report.

    The report is a plain dict so callers and tests can read every number.
    """
    summaries = [score_video(v, window_pre, window_post) for v in videos]

    recall, detected, n_crash = _recall(summaries)
    fa_count, hours, fa_rate = _false_alarm_rate(summaries)
    median_delay, p90_delay, n_det = _delay_stats(summaries)
    breakdowns, skipped = _breakdowns(summaries)

    # Rule-of-three: with zero false alarms the true rate is not zero; report the
    # 95% upper bound 3 / hours (per camera-hour). Defined only when hours > 0.
    rule_of_three_upper = None
    if fa_count == 0 and hours > 0:
        rule_of_three_upper = 3.0 / hours

    boot = _bootstrap(summaries, n_boot, seed) if n_boot and len(summaries) > 0 else None

    return {
        "overlap_rule": "intersection_area_positive",
        "window": {"pre_s": window_pre, "post_s": window_post},
        "n_videos": len(summaries),
        "recall": {
            "overall": recall,
            "detected": detected,
            "n_crash_videos": n_crash,
            "by": breakdowns,
            "skipped_attributes": skipped,
        },
        "false_alarms": {
            "count": fa_count,
            "hours": hours,
            "per_cam_hour": fa_rate,
            "rule_of_three_upper_95": rule_of_three_upper,
        },
        "delay": {
            "median_s": median_delay,
            "p90_s": p90_delay,
            "n_true_detections": n_det,
        },
        "bootstrap": {
            "n_resamples": n_boot,
            "seed": seed,
            "ci95": boot,
        },
        "per_video": summaries,
    }


def _fmt(value, places=4):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.{places}f}"
    return str(value)


def format_report(report):
    """Render a report dict as plain text for a run log."""
    lines = []
    lines.append("Live-detection evaluation")
    lines.append(f"  overlap rule: {report['overlap_rule']} "
                 f"(window [T-{report['window']['pre_s']}s, T+{report['window']['post_s']}s])")
    lines.append(f"  videos: {report['n_videos']}")

    rec = report["recall"]
    boot = (report["bootstrap"]["ci95"] or {}).get("recall", {}).get("ci95", [None, None])
    lines.append(f"  event recall: {_fmt(rec['overall'])} "
                 f"({rec['detected']}/{rec['n_crash_videos']} crashes) "
                 f"95% CI [{_fmt(boot[0])}, {_fmt(boot[1])}]")
    for attr, body in rec["by"].items():
        lines.append(f"    by {attr}:")
        for value, g in body["groups"].items():
            lines.append(f"      {value}: {_fmt(g['recall'])} ({g['detected']}/{g['n']})")
    if rec["skipped_attributes"]:
        lines.append(f"    skipped (attribute absent): {', '.join(rec['skipped_attributes'])}")

    fa = report["false_alarms"]
    fa_boot = (report["bootstrap"]["ci95"] or {}).get("fa_per_cam_hour", {}).get("ci95", [None, None])
    if fa["count"] == 0 and fa["hours"] > 0:
        lines.append(f"  false alarms: 0 over {_fmt(fa['hours'])} camera-hours; "
                     f"rule-of-three 95% upper bound {_fmt(fa['rule_of_three_upper_95'])} per camera-hour")
    else:
        lines.append(f"  false alarms per camera-hour: {_fmt(fa['per_cam_hour'])} "
                     f"({fa['count']} over {_fmt(fa['hours'])} camera-hours) "
                     f"95% CI [{_fmt(fa_boot[0])}, {_fmt(fa_boot[1])}]")

    d = report["delay"]
    dm_boot = (report["bootstrap"]["ci95"] or {}).get("delay_median", {}).get("ci95", [None, None])
    dp_boot = (report["bootstrap"]["ci95"] or {}).get("delay_p90", {}).get("ci95", [None, None])
    lines.append(f"  detection delay: median {_fmt(d['median_s'])} s "
                 f"95% CI [{_fmt(dm_boot[0])}, {_fmt(dm_boot[1])}]; "
                 f"p90 {_fmt(d['p90_s'])} s 95% CI [{_fmt(dp_boot[0])}, {_fmt(dp_boot[1])}] "
                 f"(n={d['n_true_detections']})")
    lines.append(f"  bootstrap: {report['bootstrap']['n_resamples']} resamples, "
                 f"seed {report['bootstrap']['seed']}")
    return "\n".join(lines)


def _load_videos(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Accept either a bare list or {"videos": [...]}.
    if isinstance(data, dict) and "videos" in data:
        return data["videos"]
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description="RADS live-detection evaluator (P1.2)")
    parser.add_argument("--videos", required=True,
                        help="Path to a JSON file: a list of per-video dicts (see module docstring)")
    parser.add_argument("--out", default=None,
                        help="Optional path to write the full report JSON")
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT,
                        help="Number of whole-video bootstrap resamples (>= 1000 recommended)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="Bootstrap seed (recorded in the report)")
    args = parser.parse_args(argv)

    videos = _load_videos(args.videos)
    report = evaluate_live(videos, n_boot=args.n_boot, seed=args.seed)
    print(format_report(report))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nFull report written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
