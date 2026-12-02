"""RADS results registry helper.

Every metric RADS produces is saved as a run record at
``results/<run_id>/run.json`` (docs/PLAN.md P1.4, agents/COMMON.md section 4).
This module defines that schema and provides create / write / load helpers so
every run record has the same shape and round-trips without loss.

Run IDs have the form ``R-<YYYYMMDD>-<nn>`` (two-digit sequence within a day).

Paths are derived from this file's location, so the helper is portable across
checkouts. The schema is documented in docs/results/REGISTRY_SCHEMA.md.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from datetime import date as date_cls
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
RECORD_FILENAME = "run.json"

# Bumped only when the set of fields below changes.
SCHEMA_VERSION = 1

RUN_ID_RE = re.compile(r"^R-\d{8}-\d{2}$")

# Every field a run record must carry. ``schema_version`` is added by the
# helper and is not part of this user-supplied set.
REQUIRED_FIELDS: Tuple[str, ...] = (
    "run_id",
    "date",
    "agent",
    "git_commit",
    "git_dirty",
    "command",
    "config",
    "data_version",
    "cache_version",
    "protocol",
    "metrics",
    "notes",
)

# The written field order. ``schema_version`` is written first so a reader can
# dispatch on it before anything else.
FIELD_ORDER: Tuple[str, ...] = ("schema_version",) + REQUIRED_FIELDS


class RegistryError(Exception):
    """Raised when a run record is malformed or a run id is invalid."""


def validate_run_id(run_id: str) -> str:
    """Return ``run_id`` unchanged if it matches ``R-<YYYYMMDD>-<nn>``."""
    if not isinstance(run_id, str) or not RUN_ID_RE.match(run_id):
        raise RegistryError(
            f"run_id {run_id!r} is not of the form R-YYYYMMDD-nn (e.g. R-20261128-14)"
        )
    return run_id


def git_state(repo_root: Path = REPO_ROOT) -> Tuple[Optional[str], Optional[bool]]:
    """Return ``(commit, dirty)`` for ``repo_root``.

    ``commit`` is the full SHA from ``git rev-parse HEAD``; ``dirty`` is True
    when ``git status --porcelain`` reports any tracked change. Both are
    ``None`` when the directory is not a git repository or git is unavailable,
    so a record can still be written (the caller should note the reason).
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return commit, bool(status.strip())


def build_record(
    run_id: str,
    agent: str,
    command: str,
    protocol: str,
    metrics: Dict[str, Any],
    *,
    config: Optional[Dict[str, Any]] = None,
    data_version: str = "n/a",
    cache_version: str = "n/a",
    notes: str = "",
    date: Optional[str] = None,
    git_commit: Optional[str] = None,
    git_dirty: Optional[bool] = None,
    repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    """Build a run record dict.

    The git commit and dirty flag are captured from ``repo_root`` unless both
    are passed explicitly. ``date`` defaults to today (YYYY-MM-DD).
    """
    validate_run_id(run_id)
    if git_commit is None and git_dirty is None:
        git_commit, git_dirty = git_state(repo_root)

    record: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "date": date or date_cls.today().isoformat(),
        "agent": agent,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "command": command,
        "config": dict(config) if config else {},
        "data_version": data_version,
        "cache_version": cache_version,
        "protocol": protocol,
        "metrics": dict(metrics) if metrics else {},
        "notes": notes,
    }
    validate_record(record)
    return record


def validate_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Raise :class:`RegistryError` unless ``record`` has every required field."""
    if not isinstance(record, dict):
        raise RegistryError("record must be a dict")
    missing = [f for f in REQUIRED_FIELDS if f not in record]
    if missing:
        raise RegistryError(f"record is missing required field(s): {missing}")
    validate_run_id(record["run_id"])
    if not isinstance(record["config"], dict):
        raise RegistryError("config must be an object (dict)")
    if not isinstance(record["metrics"], dict):
        raise RegistryError("metrics must be an object (dict)")
    if record["git_dirty"] is not None and not isinstance(record["git_dirty"], bool):
        raise RegistryError("git_dirty must be a bool or null")
    return record


def record_path(run_id: str, results_root: Path = RESULTS_DIR) -> Path:
    """Return the ``results/<run_id>/run.json`` path for ``run_id``."""
    validate_run_id(run_id)
    return Path(results_root) / run_id / RECORD_FILENAME


def _ordered(record: Dict[str, Any]) -> Dict[str, Any]:
    """Return ``record`` with keys in FIELD_ORDER, trailing extras after."""
    ordered = {k: record[k] for k in FIELD_ORDER if k in record}
    for k, v in record.items():
        if k not in ordered:
            ordered[k] = v
    return ordered


def write_record(
    record: Dict[str, Any],
    results_root: Path = RESULTS_DIR,
    *,
    overwrite: bool = False,
) -> Path:
    """Validate and write ``record`` to ``results/<run_id>/run.json``.

    Refuses to clobber an existing record unless ``overwrite`` is True, so a
    logged run is never silently replaced (agents/COMMON.md section 5).
    """
    validate_record(record)
    path = record_path(record["run_id"], results_root)
    if path.exists() and not overwrite:
        raise RegistryError(
            f"{path} already exists; pass overwrite=True to replace it"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(_ordered(record), fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    return path


def load_record(
    run_id_or_path: str, results_root: Path = RESULTS_DIR
) -> Dict[str, Any]:
    """Load a run record by run id or by direct path to a ``run.json``."""
    candidate = Path(run_id_or_path)
    if candidate.suffix == ".json" or candidate.name == RECORD_FILENAME:
        path = candidate
    else:
        path = record_path(run_id_or_path, results_root)
    if not path.is_file():
        raise RegistryError(f"no run record at {path}")
    with path.open("r", encoding="utf-8") as fh:
        record = json.load(fh)
    return validate_record(record)


def _dry_run(results_root: Path = RESULTS_DIR) -> Path:
    """Write a sample record under R-20261128-14 and confirm it round-trips."""
    run_id = "R-20261128-14"
    record = build_record(
        run_id=run_id,
        agent="EVAL_DEV",
        command="python scripts/registry.py --dry-run",
        protocol="n/a (registry dry run, no benchmark protocol)",
        metrics={
            "note": "sample metrics; replace with real values on a scoring run",
            "ACCS": None,
        },
        config={"purpose": "P1.4 registry dry run", "schema_version": SCHEMA_VERSION},
        data_version="n/a",
        cache_version="n/a",
        notes=(
            "Dry-run sample record for P1.4. Demonstrates the run.json schema "
            "and the create/write/load round trip; carries no real metrics."
        ),
    )
    path = write_record(record, results_root, overwrite=True)
    reloaded = load_record(run_id, results_root)
    if reloaded != record:
        raise RegistryError("round trip failed: loaded record != written record")
    return path


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="RADS results registry helper.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="write a sample record under results/R-20261128-14/ and verify round trip",
    )
    parser.add_argument(
        "--show",
        metavar="RUN_ID",
        help="load and print the record for RUN_ID",
    )
    args = parser.parse_args(argv)

    if args.dry_run:
        path = _dry_run()
        reloaded = load_record("R-20261128-14")
        print(f"wrote and verified {path}")
        print(json.dumps(reloaded, indent=2, ensure_ascii=False))
        return 0
    if args.show:
        print(json.dumps(load_record(args.show), indent=2, ensure_ascii=False))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
