"""Official ACCIDENT benchmark scorer wrapper (RADS sub-phase P1.1).

Scores a RADS prediction CSV against the ACCIDENT ground truth and returns the
benchmark metrics: time score T (at sigma_t = 0.5, 1, 2 s), location score S,
collision-type accuracy C, and the combined ACCS = 3 / (1/T + 1/S + 1/C).

The temporal and spatial metrics are computed by the authors' *own* released
scoring code, not a re-implementation (decision DX-01 in
docs/data/external_assets.md). That code lives at::

    data/external/ACCIDENT/baselines/heuristic/metrics.py

and is loaded directly from that path (it is pure numpy/pandas). ``metrics.py``
exposes only ``temporal_accuracy_metric`` and ``spatial_accuracy_metric``; it has
no classification function, so C is computed here as top-1 accuracy of the
predicted collision type, which is exactly the paper's definition of C and is the
same quantity the official ``naive.py`` prints as
``sum(true_df["type"] == "single") / len(true_df)`` (top-1 accuracy of a constant
"single" predictor).

Spatial sigma: following ``print_spatial_accuracy`` in the official code, sigma_x
and sigma_y are the mean normalised ground-truth crash-box width (``x2 - x1``) and
height (``y2 - y1``) of the clips being scored, and S is evaluated at that sigma
(scale factor 1). ACCS uses T at sigma_t = 1 s, as reported in the paper.

Protocol note: the ground-truth table passed in must already be restricted to the
clips of the protocol being scored (e.g. the OOD/IID test split, or all real
clips). The scorer merges predictions to that table on ``path`` (inner join) and
computes every metric, including the spatial sigma, over the merged rows. When the
predictions cover exactly the ground-truth table (as in the naive-baseline
reproduction), this matches the official ``naive.py`` behaviour exactly.

Prediction CSV columns (leaderboard format):
    path, accident_time, center_x, center_y, type

Usage:
    python scripts/score_accident.py --pred PRED.csv [--truth metadata-real.csv]
                                     [--run-id R-YYYYMMDD-nn] [--agent EVAL_DEV]

Paths are derived from this file's location, so the script runs from any working
directory.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

# The authors' released scorer (decision DX-01). Overridable with --metrics-path
# for environments where data/external/ lives elsewhere.
DEFAULT_METRICS_PATH = (
    REPO_ROOT / "data" / "external" / "ACCIDENT" / "baselines" / "heuristic" / "metrics.py"
)
DEFAULT_TRUTH_PATH = REPO_ROOT / "data" / "raw" / "picekl" / "metadata-real.csv"

# Columns a prediction CSV must provide.
PRED_COLUMNS = ("path", "accident_time", "center_x", "center_y", "type")

# Sigma values for the time score, as the paper reports them.
TEMPORAL_SIGMAS = (0.5, 1.0, 2.0)


def load_official_metrics(metrics_path: Path = DEFAULT_METRICS_PATH) -> ModuleType:
    """Import the official ACCIDENT ``metrics.py`` from ``metrics_path``.

    Loaded by file location (not by adding its directory to sys.path) so no other
    module from the untrusted external tree can be imported as a side effect. The
    file is pure numpy/pandas; we control the exact path we load.
    """
    metrics_path = Path(metrics_path).resolve()
    if not metrics_path.is_file():
        raise FileNotFoundError(
            f"Official ACCIDENT scorer not found at {metrics_path}. "
            f"Clone github.com/accidentbench/ACCIDENT into data/external/ACCIDENT "
            f"or pass --metrics-path."
        )
    spec = importlib.util.spec_from_file_location("accident_metrics", str(metrics_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load a module spec from {metrics_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("temporal_accuracy_metric", "spatial_accuracy_metric"):
        if not hasattr(module, name):
            raise ImportError(f"{metrics_path} does not define {name}")
    return module


def _check_columns(df: pd.DataFrame, required, label: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{label} is missing required column(s): {missing}")


def score(
    pred_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    metrics_module: Optional[ModuleType] = None,
) -> Dict[str, Any]:
    """Score ``pred_df`` against ``truth_df`` with the official metrics.

    Returns a dict with ``T`` (per-sigma and the sigma_t=1 value used for ACCS),
    ``S``, ``C``, ``ACCS``, the spatial sigmas, and the number of clips scored.
    """
    if metrics_module is None:
        metrics_module = load_official_metrics()

    _check_columns(pred_df, PRED_COLUMNS, "prediction CSV")
    truth_required = ("path", "accident_time", "center_x", "center_y", "type",
                      "x1", "y1", "x2", "y2")
    _check_columns(truth_df, truth_required, "ground-truth CSV")

    merged = truth_df.merge(
        pred_df, on="path", how="inner", suffixes=("_true", "_pred")
    )
    n = len(merged)
    if n == 0:
        raise ValueError(
            "No rows after merging predictions to ground truth on 'path'. "
            "Check that prediction paths match the ground-truth 'path' column."
        )
    if n < len(pred_df):
        # Predictions that did not match any ground-truth row are dropped by the
        # inner join; surface that rather than scoring silently on a subset.
        unmatched = len(pred_df) - n
        print(
            f"warning: {unmatched} prediction row(s) did not match any "
            f"ground-truth 'path' and were ignored."
        )

    # Spatial sigma from the merged ground-truth boxes (official definition).
    sigma_x = float(np.array(merged["x2"] - merged["x1"]).mean())
    sigma_y = float(np.array(merged["y2"] - merged["y1"]).mean())

    # Temporal score T at each sigma.
    t_scores = {}
    for sigma in TEMPORAL_SIGMAS:
        t_scores[sigma] = float(
            metrics_module.temporal_accuracy_metric(
                predictions=merged["accident_time_pred"],
                truth=merged["accident_time_true"],
                sigma=sigma,
            )
        )
    t_for_accs = t_scores[1.0]

    # Spatial score S at sigma = (mean width, mean height), scale factor 1.
    s_score = float(
        metrics_module.spatial_accuracy_metric(
            predictions=list(zip(merged["center_x_pred"], merged["center_y_pred"])),
            truth=list(zip(merged["center_x_true"], merged["center_y_true"])),
            sigma=(sigma_x, sigma_y),
        )
    )

    # Collision-type top-1 accuracy (paper's C).
    c_score = float((merged["type_pred"] == merged["type_true"]).mean())

    accs = accs_score(t_for_accs, s_score, c_score)

    return {
        "n_clips": n,
        "T": {f"{s}": t_scores[s] for s in TEMPORAL_SIGMAS},
        "T_sigma_1": t_for_accs,
        "S": s_score,
        "C": c_score,
        "ACCS": accs,
        "sigma_x": sigma_x,
        "sigma_y": sigma_y,
    }


def accs_score(t: float, s: float, c: float) -> float:
    """ACCS = 3 / (1/T + 1/S + 1/C), the harmonic mean of T, S, C.

    Returns 0.0 if any component is 0 (a zero component makes ACCS 0, matching the
    harmonic mean's behaviour; avoids a divide-by-zero).
    """
    if t <= 0 or s <= 0 or c <= 0:
        return 0.0
    return float(3.0 / (1.0 / t + 1.0 / s + 1.0 / c))


def _format_report(result: Dict[str, Any]) -> str:
    lines = [
        f"Clips scored: {result['n_clips']}",
        "Temporal task (T):",
    ]
    for sigma in TEMPORAL_SIGMAS:
        lines.append(f"  sigma_t = {sigma:<3} : T = {result['T'][str(sigma)]:.4f}")
    lines.append(
        f"Spatial task (S): sigma_x={result['sigma_x']:.4f} "
        f"sigma_y={result['sigma_y']:.4f} : S = {result['S']:.4f}"
    )
    lines.append(f"Collision type (C, top-1 accuracy): {result['C']:.4f}")
    lines.append(f"ACCS (T at sigma_t=1 s): {result['ACCS']:.4f}")
    return "\n".join(lines)


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score a RADS prediction CSV with the official ACCIDENT scorer."
    )
    parser.add_argument(
        "--pred", type=Path, required=True,
        help="prediction CSV with columns: path, accident_time, center_x, center_y, type",
    )
    parser.add_argument(
        "--truth", type=Path, default=DEFAULT_TRUTH_PATH,
        help=f"ground-truth metadata CSV (default: {DEFAULT_TRUTH_PATH})",
    )
    parser.add_argument(
        "--metrics-path", type=Path, default=DEFAULT_METRICS_PATH,
        help="path to the official ACCIDENT metrics.py",
    )
    parser.add_argument(
        "--protocol", default="unspecified",
        help="protocol label recorded in the run record (e.g. 'all real clips', 'OOD test')",
    )
    parser.add_argument(
        "--run-id", default=None,
        help="if given, write results/<run-id>/run.json via scripts/registry.py",
    )
    parser.add_argument("--agent", default="EVAL_DEV", help="agent name for the run record")
    parser.add_argument("--notes", default="", help="notes for the run record")
    parser.add_argument(
        "--json", action="store_true", help="print the full result dict as JSON",
    )
    args = parser.parse_args(argv)

    metrics_module = load_official_metrics(args.metrics_path)
    pred_df = pd.read_csv(args.pred)
    truth_df = pd.read_csv(args.truth)
    result = score(pred_df, truth_df, metrics_module=metrics_module)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(_format_report(result))

    if args.run_id:
        # Use the P1.4 registry helper when present; it is the single writer of
        # run records. Imported lazily so scoring works without it.
        from registry import build_record, write_record  # type: ignore

        import sys as _sys
        record = build_record(
            run_id=args.run_id,
            agent=args.agent,
            command=" ".join(["python"] + _sys.argv),
            protocol=args.protocol,
            metrics={
                "T_sigma_0.5": result["T"]["0.5"],
                "T_sigma_1": result["T"]["1.0"],
                "T_sigma_2": result["T"]["2.0"],
                "S": result["S"],
                "C": result["C"],
                "ACCS": result["ACCS"],
                "n_clips": result["n_clips"],
                "sigma_x": result["sigma_x"],
                "sigma_y": result["sigma_y"],
            },
            config={
                "scorer": "official ACCIDENT metrics.py (decision DX-01)",
                "metrics_path": str(args.metrics_path),
                "pred_csv": str(args.pred),
                "truth_csv": str(args.truth),
            },
            notes=args.notes,
        )
        path = write_record(record)
        print(f"wrote run record {path}")

    return 0


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))  # for registry import
    raise SystemExit(main())
