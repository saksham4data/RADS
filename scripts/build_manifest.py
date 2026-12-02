"""Build the ACCIDENT data manifest (RADS sub-phase P2.1).

For every real and synthetic video under ``data/raw/picekl/`` this script records:
  - repo-relative path and absolute path, file size and SHA-256 of the file bytes;
  - whether the file opens (ffprobe and OpenCV, independently);
  - the decoded frame count, fps, width, height and duration;
  - the metadata values (no_frames, duration, width, height) joined on path;
  - a per-check match flag and the numeric difference for each check.

Decoded frame count tool: ffprobe (FFmpeg) with ``-count_frames``. The reported
count is ``nb_read_frames``, the number of frames actually decoded from the
video stream. OpenCV's ``CAP_PROP_FRAME_COUNT`` is derived from duration x fps
metadata and is unreliable for variable-frame-rate or truncated files, whereas
``nb_read_frames`` is produced by decoding every packet, so it is authoritative.

The job is resumable: completed rows are appended to a JSONL partial file and
reloaded on restart, so a re-run only processes videos not yet done. When all
videos are processed the final CSV and the mismatch report are written.

data/raw/ is opened read-only; no raw file is modified, moved or re-encoded.

Usage:
    .venv/Scripts/python.exe scripts/build_manifest.py [--workers N] [--limit N]

Outputs:
    data/manifest/accident_manifest.csv
    data/manifest/mismatch_report.md
    data/manifest/_partial_manifest.jsonl   (resume state)
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from fractions import Fraction

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_ROOT = os.path.join(REPO_ROOT, "data", "raw", "picekl")
REAL_META = os.path.join(RAW_ROOT, "metadata-real.csv")
SYNTH_META = os.path.join(RAW_ROOT, "metadata-synthetic.csv")
MANIFEST_DIR = os.path.join(REPO_ROOT, "data", "manifest")
PARTIAL_PATH = os.path.join(MANIFEST_DIR, "_partial_manifest.jsonl")
MANIFEST_CSV = os.path.join(MANIFEST_DIR, "accident_manifest.csv")
MISMATCH_MD = os.path.join(MANIFEST_DIR, "mismatch_report.md")

# Tolerances for the boolean match flags. The CSV also carries the raw numeric
# differences so nothing is hidden behind a tolerance.
DURATION_TOL_S = 0.05  # seconds

CSV_COLUMNS = [
    "path", "is_synthetic", "abs_path", "exists", "size_bytes", "sha256",
    "ffprobe_opens", "cv2_opens",
    "decoded_frame_count", "fps", "r_frame_rate", "width", "height", "duration_s",
    "meta_no_frames", "meta_duration", "meta_width", "meta_height",
    "frames_match", "frames_diff",
    "duration_match", "duration_diff",
    "width_match", "height_match",
    "error",
]


def sha256_of(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _frac_to_float(value):
    if value in (None, "", "0/0", "N/A"):
        return None
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None


def ffprobe_probe(path: str):
    """Return (opens, info_dict, error). info has frames, fps, dims, duration.

    One ffprobe call with -count_frames gives the decoded frame count
    (nb_read_frames) and the stream geometry in a single decode pass.
    """
    cmd = [
        "ffprobe", "-v", "error", "-count_frames",
        "-select_streams", "v:0",
        "-show_entries",
        "stream=nb_read_frames,width,height,avg_frame_rate,r_frame_rate,duration",
        "-show_entries", "format=duration",
        "-of", "json", path,
    ]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=1800
        )
    except subprocess.TimeoutExpired:
        return False, {}, "ffprobe timeout (1800s)"
    except FileNotFoundError:
        return False, {}, "ffprobe not found on PATH"
    if proc.returncode != 0:
        msg = proc.stderr.strip().replace("\n", " ")[:300]
        return False, {}, f"ffprobe rc={proc.returncode}: {msg}"
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return False, {}, "ffprobe produced no parseable JSON"
    streams = data.get("streams", [])
    if not streams:
        return False, {}, "ffprobe found no video stream"
    s = streams[0]
    fmt = data.get("format", {})

    nb = s.get("nb_read_frames")
    try:
        frames = int(nb) if nb not in (None, "N/A") else None
    except ValueError:
        frames = None

    duration = fmt.get("duration") or s.get("duration")
    try:
        duration = float(duration) if duration not in (None, "N/A") else None
    except ValueError:
        duration = None

    info = {
        "decoded_frame_count": frames,
        "fps": _frac_to_float(s.get("avg_frame_rate")),
        "r_frame_rate": _frac_to_float(s.get("r_frame_rate")),
        "width": s.get("width"),
        "height": s.get("height"),
        "duration_s": duration,
    }
    opens = frames is not None and info["width"] is not None
    err = "" if opens else "ffprobe opened but returned no frame count/geometry"
    return opens, info, err


def cv2_opens(path: str) -> bool:
    try:
        import cv2
    except ImportError:
        return False
    cap = cv2.VideoCapture(path)
    ok = cap.isOpened()
    cap.release()
    return bool(ok)


def process_video(task: dict) -> dict:
    """Worker: hash + probe one video. task has path, abs_path, is_synthetic,
    and the metadata fields. Returns a full manifest row dict."""
    abs_path = task["abs_path"]
    row = {c: None for c in CSV_COLUMNS}
    row.update({
        "path": task["path"],
        "is_synthetic": task["is_synthetic"],
        "abs_path": abs_path,
        "meta_no_frames": task.get("meta_no_frames"),
        "meta_duration": task.get("meta_duration"),
        "meta_width": task.get("meta_width"),
        "meta_height": task.get("meta_height"),
        "error": "",
    })

    if not os.path.isfile(abs_path):
        row["exists"] = False
        row["error"] = "file not found on disk"
        return row
    row["exists"] = True
    row["size_bytes"] = os.path.getsize(abs_path)

    try:
        row["sha256"] = sha256_of(abs_path)
    except OSError as exc:
        row["error"] = f"hash failed: {exc}"

    opens, info, ferr = ffprobe_probe(abs_path)
    row["ffprobe_opens"] = opens
    if ferr:
        row["error"] = (row["error"] + "; " + ferr).strip("; ")
    row["decoded_frame_count"] = info.get("decoded_frame_count")
    row["fps"] = info.get("fps")
    row["r_frame_rate"] = info.get("r_frame_rate")
    row["width"] = info.get("width")
    row["height"] = info.get("height")
    row["duration_s"] = info.get("duration_s")

    try:
        row["cv2_opens"] = cv2_opens(abs_path)
    except Exception as exc:  # noqa: BLE001 - record any cv2 failure, never raise
        row["cv2_opens"] = False
        row["error"] = (row["error"] + f"; cv2: {exc}").strip("; ")

    _compute_match_flags(row)
    return row


def _compute_match_flags(row: dict) -> None:
    dfc, mnf = row["decoded_frame_count"], row["meta_no_frames"]
    if dfc is not None and mnf is not None:
        row["frames_diff"] = dfc - mnf
        row["frames_match"] = dfc == mnf
    dur, mdur = row["duration_s"], row["meta_duration"]
    if dur is not None and mdur is not None:
        row["duration_diff"] = round(dur - mdur, 6)
        row["duration_match"] = abs(dur - mdur) <= DURATION_TOL_S
    w, mw = row["width"], row["meta_width"]
    if w is not None and mw is not None:
        row["width_match"] = int(w) == int(mw)
    h, mh = row["height"], row["meta_height"]
    if h is not None and mh is not None:
        row["height_match"] = int(h) == int(mh)


def build_tasks() -> list:
    tasks = []
    real = pd.read_csv(REAL_META)
    for _, r in real.iterrows():
        rel = str(r["path"]).replace("\\", "/")
        tasks.append({
            "path": rel,
            "is_synthetic": False,
            "abs_path": os.path.join(RAW_ROOT, *rel.split("/")),
            "meta_no_frames": int(r["no_frames"]),
            "meta_duration": float(r["duration"]),
            "meta_width": int(r["width"]),
            "meta_height": int(r["height"]),
        })
    synth = pd.read_csv(SYNTH_META)
    for _, r in synth.iterrows():
        rel = str(r["rgb_path"]).replace("\\", "/")
        tasks.append({
            "path": rel,
            "is_synthetic": True,
            "abs_path": os.path.join(RAW_ROOT, *rel.split("/")),
            "meta_no_frames": int(r["no_frames"]),
            "meta_duration": float(r["duration"]),
            "meta_width": int(r["width"]),
            "meta_height": int(r["height"]),
        })
    return tasks


def load_done() -> dict:
    done = {}
    if not os.path.isfile(PARTIAL_PATH):
        return done
    with open(PARTIAL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[rec["path"]] = rec
    return done


def log(msg: str) -> None:
    print(f"{datetime.now().isoformat(timespec='seconds')} {msg}", flush=True)


def finalize(all_rows: list) -> None:
    df = pd.DataFrame(all_rows, columns=CSV_COLUMNS)
    df = df.sort_values(["is_synthetic", "path"]).reset_index(drop=True)
    df.to_csv(MANIFEST_CSV, index=False)
    log(f"wrote {MANIFEST_CSV} ({len(df)} rows)")
    write_mismatch_report(df)


def write_mismatch_report(df: pd.DataFrame) -> None:
    n_real = int((~df["is_synthetic"]).sum())
    n_synth = int(df["is_synthetic"].sum())

    def flagged(col):
        # rows where the flag is explicitly False (None = not comparable)
        return df[df[col] == False]  # noqa: E712

    unreadable = df[(df["exists"] == False) | (df["ffprobe_opens"] == False)]  # noqa: E712
    frame_mm = flagged("frames_match")
    dur_mm = flagged("duration_match")
    w_mm = flagged("width_match")
    h_mm = flagged("height_match")
    errored = df[df["error"].astype(str).str.len() > 0]

    lines = []
    lines.append("# ACCIDENT data manifest mismatch report (P2.1)")
    lines.append("")
    lines.append(f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    lines.append("")
    lines.append("## Coverage")
    lines.append("")
    lines.append(f"- Total videos accounted for: {len(df)}")
    lines.append(f"- Real: {n_real} (expected 2027)")
    lines.append(f"- Synthetic: {n_synth} (expected 2211)")
    lines.append("")
    lines.append("## Summary of checks")
    lines.append("")
    lines.append("| Check | Mismatched / failing rows |")
    lines.append("|---|---|")
    lines.append(f"| Unreadable or missing file | {len(unreadable)} |")
    lines.append(f"| decoded_frame_count != meta no_frames | {len(frame_mm)} |")
    lines.append(f"| duration differs > {DURATION_TOL_S}s | {len(dur_mm)} |")
    lines.append(f"| width != meta width | {len(w_mm)} |")
    lines.append(f"| height != meta height | {len(h_mm)} |")
    lines.append(f"| rows with any recorded error | {len(errored)} |")
    lines.append("")

    def dump(title, sub, cols, note=""):
        lines.append(f"## {title} ({len(sub)})")
        lines.append("")
        if note:
            lines.append(note)
            lines.append("")
        if len(sub) == 0:
            lines.append("None.")
            lines.append("")
            return
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "|".join(["---"] * len(cols)) + "|")
        for _, r in sub.iterrows():
            lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
        lines.append("")

    dump("Unreadable or missing files", unreadable,
         ["path", "exists", "ffprobe_opens", "cv2_opens", "error"])
    dump("Frame-count mismatches", frame_mm,
         ["path", "decoded_frame_count", "meta_no_frames", "frames_diff"],
         note="decoded_frame_count is ffprobe nb_read_frames (authoritative decode count).")
    dump("Duration mismatches", dur_mm,
         ["path", "duration_s", "meta_duration", "duration_diff"],
         note=f"duration_s is the ffprobe container duration; tolerance {DURATION_TOL_S}s.")
    dump("Width mismatches", w_mm, ["path", "width", "meta_width"])
    dump("Height mismatches", h_mm, ["path", "height", "meta_height"])
    dump("Rows with a recorded error", errored, ["path", "error"])

    with open(MISMATCH_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log(f"wrote {MISMATCH_MD}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0,
                    help="process at most N not-yet-done videos (0 = all)")
    ap.add_argument("--finalize-only", action="store_true",
                    help="skip processing; rebuild CSV and report from partial")
    args = ap.parse_args()

    os.makedirs(MANIFEST_DIR, exist_ok=True)
    tasks = build_tasks()
    log(f"enumerated {len(tasks)} videos "
        f"({sum(1 for t in tasks if not t['is_synthetic'])} real, "
        f"{sum(1 for t in tasks if t['is_synthetic'])} synthetic)")

    done = load_done()
    log(f"already done (resume): {len(done)}")

    if args.finalize_only:
        finalize(list(done.values()))
        return 0

    todo = [t for t in tasks if t["path"] not in done]
    if args.limit > 0:
        todo = todo[:args.limit]
    log(f"to process this run: {len(todo)} (workers={args.workers})")

    processed = 0
    if todo:
        with open(PARTIAL_PATH, "a", encoding="utf-8") as pf:
            with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(process_video, t): t for t in todo}
                for fut in cf.as_completed(futs):
                    rec = fut.result()
                    done[rec["path"]] = rec
                    pf.write(json.dumps(rec) + "\n")
                    pf.flush()
                    processed += 1
                    if processed % 100 == 0 or processed == len(todo):
                        log(f"processed {processed}/{len(todo)} "
                            f"(total done {len(done)})")

    # Finalize only when every enumerated video has a record.
    all_paths = {t["path"] for t in tasks}
    if all_paths.issubset(set(done.keys())):
        log("all videos processed; finalizing")
        finalize([done[t["path"]] for t in tasks])
    else:
        missing = len(all_paths - set(done.keys()))
        log(f"not finalizing: {missing} videos still pending "
            f"(re-run to resume, or --finalize-only to force)")
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
